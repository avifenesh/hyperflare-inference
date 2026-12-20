// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Replace replicated BF16 owners in a local development core without a GPU.

use super::*;
use ring::{rand::SecureRandom, signature::KeyPair};

pub struct Bf16Update {
    pub name: String,
    pub shape: Vec<u64>,
    pub expected: Vec<u8>,
    pub replacement: Vec<u8>,
}

pub struct RefitRequest<'a> {
    pub source: &'a Path,
    pub output: &'a Path,
    pub publishers: &'a [crate::runtime_core::Publisher],
    pub key: &'a ring::signature::Ed25519KeyPair,
    pub source_checkpoint: &'a Path,
    pub checkpoint: &'a Path,
    pub updates: &'a [Bf16Update],
}

fn validate_view(view: &wire::PreparedWeightView, update: &Bf16Update) -> Result<()> {
    let mut stride = 1u64;
    for (&dim, &step) in view.shape.iter().zip(&view.stride).rev() {
        if dim == 0 || step != stride {
            return Err(invalid("refit requires contiguous weight rows"));
        }
        stride = stride
            .checked_mul(dim)
            .ok_or_else(|| invalid("refit shape overflow"))?;
    }
    if view.dtype != "bfloat16"
        || view.element_bytes != 2
        || view.shape != update.shape
        || view.shape.len() != view.stride.len()
        || stride.checked_mul(2) != Some(view.nbytes)
        || view.nbytes != update.expected.len() as u64
        || update.expected.len() != update.replacement.len()
        || !view.padding.is_empty()
        || view.packing.as_ref().is_none_or(|p| p.format != "bfloat16")
        || update
            .replacement
            .chunks_exact(2)
            .any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80)
    {
        return Err(invalid(format!(
            "invalid BF16 replacement for {}",
            view.name
        )));
    }
    Ok(())
}

struct Patch<'a> {
    start: u64,
    end: u64,
    update: &'a Bf16Update,
}

fn plan<'a>(
    body: &wire::RankBody,
    rank: &PreparedRank,
    updates: &'a [Bf16Update],
) -> Result<(PayloadId, Vec<Patch<'a>>)> {
    let catalog = super::super::prepared_weights::catalog(body)?
        .ok_or_else(|| invalid("refit requires a prepared weight catalog"))?;
    let mut patches = Vec::new();
    let mut payload = None;
    for update in updates {
        let mut matches = catalog
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| v.name == update.name);
        let (i, view) = matches
            .next()
            .ok_or_else(|| invalid(format!("missing weight {}", update.name)))?;
        if matches.next().is_some() {
            return Err(invalid("ambiguous weight name"));
        }
        validate_view(view, update)?;
        let owner = rank
            .owners
            .get(i)
            .filter(|owner| owner.name == view.name)
            .ok_or_else(|| invalid("prepared owner does not match the weight catalog"))?;
        let src = owner
            .source
            .ok_or_else(|| invalid("refit requires a single contiguous initializer range"))?;
        if payload
            .replace(src.payload)
            .is_some_and(|p| p != src.payload)
        {
            return Err(invalid(
                "replicated edits must share one weight payload per rank",
            ));
        }
        let end = add_bytes(src.offset, src.nbytes)?;
        for (j, other) in rank.owners.iter().enumerate() {
            if i != j
                && other.segments.iter().any(|s| {
                    s.payload == src.payload
                        && s.offset < end
                        && s.offset.saturating_add(s.nbytes) > src.offset
                })
            {
                return Err(invalid("refit would alter an aliased weight"));
            }
        }
        let mut uses = 0;
        body.try_visit_payload_uses(|usage| -> Result<()> {
            if let Some(s) = usage.slice()
                && s.payload_id == src.payload.as_bytes()
                && s.offset < end
                && add_bytes(s.offset, s.nbytes)? > src.offset
            {
                if !matches!(usage, schema::RankPayloadUse::Initializer(_, Some(u))
                             if u.role == wire::PayloadRole::Weights as i32)
                {
                    return Err(invalid("refit intersects a non-weight consumer"));
                }
                uses += 1;
            }
            Ok(())
        })?;
        if uses != 1 {
            return Err(invalid(
                "refit requires one exclusive initializer per updated range",
            ));
        }
        patches.push(Patch {
            start: src.offset,
            end,
            update,
        });
    }
    patches.sort_by_key(|p| p.start);
    if patches.windows(2).any(|p| p[0].end > p[1].start) {
        return Err(invalid("duplicate or overlapping refit weights"));
    }
    Ok((
        payload.ok_or_else(|| invalid("no weight updates"))?,
        patches,
    ))
}

fn rewrite_payload(
    source: &container::Slice,
    expected_id: PayloadId,
    patches: &[Patch<'_>],
    path: &Path,
) -> Result<PayloadId> {
    fs::create_dir_all(path.parent().unwrap())
        .map_err(|e| invalid(format!("create refit directory: {e}")))?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| invalid(format!("create refit payload: {e}")))?;
    let mut input = ring::digest::Context::new(&ring::digest::SHA256);
    let mut writer = Writer::new(file, container::PAYLOAD_FORMAT)?;
    writer.add(
        COMPANION_TENSOR,
        source.len(),
        Source::Reader(Box::new(|offset, bytes| {
            source.read_at(offset, bytes)?;
            input.update(bytes);
            let end = add_bytes(offset, bytes.len() as u64)?;
            for p in patches {
                let a = offset.max(p.start);
                let b = end.min(p.end);
                if a >= b {
                    continue;
                }
                let dst = &mut bytes[(a - offset) as usize..(b - offset) as usize];
                let span = (a - p.start) as usize..(b - p.start) as usize;
                if *dst != p.update.expected[span.clone()] {
                    return Err(invalid(format!(
                        "prepared weight differs from expected bytes: {}",
                        p.update.name
                    )));
                }
                dst.copy_from_slice(&p.update.replacement[span]);
            }
            Ok(())
        })),
    )?;
    writer.finish()?;
    if PayloadId::from_digest(input.finish()) != expected_id {
        return Err(invalid("source weight payload changed during refit"));
    }
    container::Container::open(path)?
        .tensor(COMPANION_TENSOR)?
        .digest()
}

/// Validate both cores with the same development publisher. The signed owner
/// catalog fixes the layout; every replica must contain the expected old bytes.
pub fn refit_replicated(request: &RefitRequest<'_>) -> Result<()> {
    if request.output.exists() || !request.source.is_dir() || !request.checkpoint.is_absolute() {
        return Err(invalid(
            "refit requires a directory source, absolute checkpoint and unused destination",
        ));
    }
    let source_root = request
        .source
        .canonicalize()
        .map_err(|e| invalid(format!("resolve source: {e}")))?;
    let parent = request
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent
        .canonicalize()
        .map_err(|e| invalid(format!("resolve destination parent: {e}")))?;
    if parent.starts_with(&source_root) || request.output.file_name().is_none() {
        return Err(invalid("refit destination must be outside the source core"));
    }
    let verified = Verified::open(request.source, None)?;
    let metadata = &verified.metadata;
    let selection = protection::Selection::Deployment {
        deployment: 0,
        rank: None,
    };
    let auth = protection::verify_metadata(metadata, request.publishers, selection)?;
    let env = protection::envelope(&metadata.envelope)?;
    let public_key: [u8; 32] = request
        .key
        .public_key()
        .as_ref()
        .try_into()
        .map_err(|_| invalid("invalid development signing key"))?;
    let mut core =
        wire::CoreBody::decode(env.core_body.as_slice()).map_err(|e| invalid(e.to_string()))?;
    if env.signer != protection::fingerprint(&public_key)
        || env.deployments.len() != 1
        || !core
            .publisher
            .as_ref()
            .is_some_and(|p| p.development && p.namespace == "local-development")
        || !metadata.locations.external_repositories.is_empty()
    {
        return Err(invalid(
            "refit requires a single local deployment signed by the active development key",
        ));
    }
    let mut deployment = auth
        .deployment()
        .cloned()
        .ok_or_else(|| invalid("missing deployment"))?;
    let prep = deployment
        .preparation
        .as_mut()
        .filter(|p| p.local_checkpoint)
        .ok_or_else(|| invalid("refit requires local checkpoint provenance"))?;
    // The same replicated tensors can appear in cores with different backbones.
    // Bind the recipe's base checkpoint to the authenticated preparation record.
    if !request.source_checkpoint.is_absolute()
        || Path::new(&prep.checkpoint_repository) != request.source_checkpoint
        || request
            .source_checkpoint
            .file_name()
            .and_then(|name| name.to_str())
            != Some(core.model_identity.as_str())
    {
        return Err(invalid(
            "refit base checkpoint differs from signed preparation",
        ));
    }
    let identity = request
        .checkpoint
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| invalid("invalid local checkpoint name"))?;
    if prep.reproduction_args.get(2) != Some(&core.model_identity)
        || identity == core.model_identity
    {
        return Err(invalid(
            "refit requires a distinct checkpoint with explicit reproduction arguments",
        ));
    }
    prep.checkpoint_repository = request
        .checkpoint
        .to_str()
        .ok_or_else(|| invalid("invalid checkpoint path"))?
        .into();
    prep.reproduction_args[2] = identity.into();
    core.model_identity = identity.into();
    let files = verified.payload_files()?;
    verify_stored_data(&files, &StartupProgress::stderr_rows())?;
    let owners = prepared_rank_owners(auth.ranks(), files)?;
    let mut locations = metadata.locations.clone();
    let mut written = BTreeSet::new();
    let staging = unique_staging(request.output, "refit")?;
    fs::create_dir(&staging).map_err(|e| invalid(format!("create refit staging: {e}")))?;
    let _guard = TempDirectory(staging.clone());
    let mut bodies = Vec::new();
    for (rank, prepared) in auth.ranks().iter().zip(&owners) {
        let (old, patches) = plan(rank, prepared, request.updates)?;
        let mut body = rank.clone();
        let loc = locations
            .locations
            .iter_mut()
            .find(|l| l.payload_id == old.as_bytes())
            .ok_or_else(|| invalid("missing weight companion"))?;
        if loc.file.is_empty()
            || loc.tensor != COMPANION_TENSOR
            || !written.insert(loc.file.clone())
        {
            return Err(invalid(
                "refit requires separate standalone weight companions",
            ));
        }
        container::validate_relative_path(&loc.file)?;
        let src = prepared
            .payloads
            .get(&old)
            .ok_or_else(|| invalid("missing refit payload"))?;
        let new = rewrite_payload(src, old, &patches, &staging.join(&loc.file))?;
        if new == old {
            return Err(invalid("refit left the weight payload unchanged"));
        }
        loc.payload_id = new.as_bytes().to_vec();
        for desc in body.payloads.iter_mut().chain(&mut deployment.payloads) {
            if desc.id == old.as_bytes() {
                desc.id = loc.payload_id.clone();
            }
        }
        for init in &mut body.initializers {
            if let Some(s) = init.source.as_mut().and_then(|u| u.slice.as_mut())
                && s.payload_id == old.as_bytes()
            {
                s.payload_id = loc.payload_id.clone();
            }
        }
        let encoded = body.encode_to_vec();
        let commitment = deployment
            .ranks
            .iter_mut()
            .find(|r| r.rank == rank.rank)
            .ok_or_else(|| invalid("missing rank commitment"))?;
        commitment.body_digest = protection::sha256(&encoded).to_vec();
        bodies.push((rank.rank, encoded));
    }
    schema::validate_locations(&locations)?;
    let mut id = [0u8; 32];
    ring::rand::SystemRandom::new()
        .fill(&mut id)
        .map_err(|_| invalid("generate core identity"))?;
    core.core_id = id.to_vec();
    let encoded = deployment.encode_to_vec();
    core.deployments[0].body_digest = protection::sha256(&encoded).to_vec();
    let mut builder = protection::EnvelopeBuilder::new(core.encode_to_vec(), public_key, id)?;
    builder.deployment(0, encoded)?;
    for (rank, bytes) in bodies {
        builder.rank(0, rank, bytes)?;
    }
    let signed = builder.sign_envelope(request.key)?;
    edit::write_edited_directory(metadata, &locations, signed, &staging, None, None, &written)?;
    {
        let staged = Verified::open(&staging, None)?;
        protection::verify_metadata(&staged.metadata, request.publishers, selection)?;
        verify_stored_data(&staged.payload_files()?, &StartupProgress::stderr_rows())?;
    }
    crate::core::cache::synchronize(&staging)?;
    crate::core::cache::rename_noreplace(&staging, request.output)
        .map_err(|e| invalid(format!("install refitted directory: {e}")))?;
    sync_parent(request.output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_rejects_missing_duplicate_and_aliased_owners() {
        let id = PayloadId::of(b"1234");
        let view = wire::PreparedWeightView {
            name: "projection".into(),
            dtype: "bfloat16".into(),
            element_bytes: 2,
            shape: vec![2],
            stride: vec![1],
            nbytes: 4,
            packing: Some(wire::PackingParameters {
                format: "bfloat16".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut body = wire::RankBody::default();
        body.prepared_weights
            .get_or_insert_default()
            .views
            .push(view);
        let mut init = wire::Initializer::default();
        init.source = Some(wire::PayloadUse {
            role: wire::PayloadRole::Weights as i32,
            slice: Some(wire::PayloadSlice {
                payload_id: id.as_bytes().to_vec(),
                offset: 0,
                nbytes: 4,
            }),
        });
        body.initializers.push(init);
        let owner = PreparedOwner {
            name: "projection".into(),
            group: String::new(),
            allocation: "table".into(),
            allocation_offset: 0,
            nbytes: 4,
            element_bytes: 2,
            shape: vec![2],
            stride: vec![1],
            packing: None,
            statistics_domain: String::new(),
            padding: vec![],
            sources: vec![],
            source: Some(OwnerSource {
                payload: id,
                offset: 0,
                nbytes: 4,
            }),
            segments: vec![OwnerSegment {
                owner_offset: 0,
                payload: id,
                offset: 0,
                nbytes: 4,
            }],
        };
        let mut rank = PreparedRank {
            rank: 0,
            owners: vec![owner.clone()],
            payloads: BTreeMap::new(),
        };
        let update = |name: &str| Bf16Update {
            name: name.into(),
            shape: vec![2],
            expected: b"1234".to_vec(),
            replacement: b"5678".to_vec(),
        };
        assert!(plan(&body, &rank, &[update("projection")]).is_ok());
        assert!(plan(&body, &rank, &[update("missing")]).is_err());
        assert!(plan(&body, &rank, &[update("projection"), update("projection")]).is_err());
        rank.owners.push(PreparedOwner {
            name: "alias".into(),
            ..owner
        });
        assert!(plan(&body, &rank, &[update("projection")]).is_err());
    }
}
