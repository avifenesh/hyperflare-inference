/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

const TEMPLATE: &str = "{{ reasoning_effort|default('xhigh') }}{%- mark -%}";
const MEDIUM: &str = "{{ reasoning_effort|default('medium') }}{%- mark -%}";

fn editable_fixture(scratch: &Scratch, key: &signature::Ed25519KeyPair) -> Fixture {
    let mut source = fixture(scratch);
    let meta = Metadata::open(&source.directory).unwrap();
    let envelope = protect::envelope(&meta.envelope).unwrap();
    let mut core = wire::CoreBody::decode(envelope.core_body.as_slice()).unwrap();
    let id = PayloadId::of(TEMPLATE.as_bytes());
    core.payloads.push(descriptor(id, TEMPLATE.as_bytes()));
    core.assets.push(wire::FrontendAsset {
        name: "chat_template".into(),
        payload: Some(wire::PayloadUse {
            slice: Some(slice(id, TEMPLATE.len() as u64)),
            role: wire::PayloadRole::Frontend as i32,
        }),
        sha256: id.as_bytes().to_vec(),
    });
    let public_key = key.public_key().as_ref().try_into().unwrap();
    source.publishers[0].public_key = public_key;
    let mut builder = protect::EnvelopeBuilder::new(
        core.encode_to_vec(),
        public_key,
        envelope.core_id.as_slice().try_into().unwrap(),
    )
    .unwrap();
    for d in envelope.deployments {
        builder.deployment(d.index, d.body).unwrap();
    }
    for r in envelope.ranks {
        builder.rank(r.deployment, r.rank, r.body).unwrap();
    }
    let manifest = builder.sign(key).unwrap();
    let mut locations = meta.locations.clone();
    locations.locations.push(wire::PayloadLocation {
        payload_id: id.as_bytes().to_vec(),
        file: String::new(),
        tensor: "frontend.chat-template".into(),
        external_repository_id: 0,
    });
    let temp = source.directory.join("replacement");
    let mut writer = Writer::new(File::create(&temp).unwrap(), container::PAYLOAD_FORMAT).unwrap();
    for name in meta.primary().tensor_names() {
        if name.starts_with(container::ALIGNMENT_PREFIX)
            || name == reader::MANIFEST
            || name == reader::LOCATIONS
            || name == reader::LEGACY_DERIVATIONS
        {
            continue;
        }
        let slice = meta.primary().tensor(name).unwrap();
        writer.add(name, slice.len(), Source::Slice(slice)).unwrap();
    }
    writer
        .add(
            reader::MANIFEST,
            manifest.len() as u64,
            Source::Bytes(manifest),
        )
        .unwrap();
    let encoded = locations.encode_to_vec();
    writer
        .add(
            reader::LOCATIONS,
            encoded.len() as u64,
            Source::Bytes(encoded),
        )
        .unwrap();
    writer
        .add(
            "frontend.chat-template",
            TEMPLATE.len() as u64,
            Source::Bytes(TEMPLATE.as_bytes().to_vec()),
        )
        .unwrap();
    writer.finish().unwrap();
    fs::rename(temp, source.directory.join("model.safetensors")).unwrap();
    source
}

fn key() -> signature::Ed25519KeyPair {
    let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
    signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap()
}

#[test]
fn refit_checks_owner_contents_and_keeps_graph_and_untouched_bytes() {
    check_refit(None);
}

#[test]
fn refit_shared_companion_across_two_ranks() {
    check_refit(Some(b"abcd1234"));
}

#[test]
fn refit_distinct_companions_across_two_ranks() {
    check_refit(Some(b"efgh1234"));
}

fn check_refit(peer: Option<&[u8; 8]>) {
    let scratch = Scratch::new("refit");
    let signing = key();
    let public_key = signing.public_key().as_ref().try_into().unwrap();
    let base = fixture_with_encoding(&scratch, b"abcd1234", 8, 0, false);
    let meta = Metadata::open(&base.directory).unwrap();
    let env = protect::envelope(&meta.envelope).unwrap();
    let mut core = wire::CoreBody::decode(env.core_body.as_slice()).unwrap();
    let mut dep = wire::DeploymentBody::decode(env.deployments[0].body.as_slice()).unwrap();
    let mut rank = wire::RankBody::decode(env.ranks[0].body.as_slice()).unwrap();
    let view = &mut rank.prepared_weights.as_mut().unwrap().views[0];
    view.dtype = "bfloat16".into();
    view.packing.as_mut().unwrap().format = "bfloat16".into();
    view.element_bytes = 2;
    view.shape = vec![2];
    view.nbytes = 4;
    view.offset = 4;
    view.sources[0].ranges[0].end = 2;
    if peer.is_some() {
        dep.payloads.append(&mut rank.payloads);
    }
    let rank_bytes = rank.encode_to_vec();
    dep.ranks[0].body_digest = protect::sha256(&rank_bytes).to_vec();
    let mut locations = meta.locations.clone();
    let peer_bytes = peer.map(|bytes| {
        dep.tensor_parallel = 2;
        let mut second = rank.clone();
        second.rank = 1;
        second.resources[0].resource_id += 1;
        if bytes != b"abcd1234" {
            let id = PayloadId::of(bytes);
            let file = "weights/peer.safetensors";
            write_companion_file(&base.directory, file, bytes);
            second.initializers[0].source = Some(use_of(id, 8, wire::PayloadRole::Weights));
            dep.payloads.push(descriptor(id, bytes));
            locations.locations.push(wire::PayloadLocation {
                payload_id: id.as_bytes().to_vec(),
                file: file.into(),
                tensor: COMPANION_TENSOR.into(),
                external_repository_id: 0,
            });
        }
        let encoded = second.encode_to_vec();
        dep.ranks.push(wire::RankCommitment {
            rank: 1,
            body_digest: protect::sha256(&encoded).to_vec(),
        });
        encoded
    });
    dep.preparation = Some(runtime::PreparationManifest {
        version: crate::runtime_core::PREPARATION_MANIFEST_VERSION,
        recipe: "fixture".into(),
        source_identity: "test".into(),
        checkpoint_repository: scratch.join("fixture").to_str().unwrap().into(),
        local_checkpoint: true,
        reproduction_args: vec!["ignition".into(), "export".into(), "fixture".into()],
        ..Default::default()
    });
    let dep_bytes = dep.encode_to_vec();
    core.deployments[0].body_digest = protect::sha256(&dep_bytes).to_vec();
    let publisher = core.publisher.as_mut().unwrap();
    publisher.namespace = "local-development".into();
    publisher.official_source = "local-development".into();
    publisher.development = true;
    let mut builder = protect::EnvelopeBuilder::new(
        core.encode_to_vec(),
        public_key,
        core.core_id.as_slice().try_into().unwrap(),
    )
    .unwrap();
    builder.deployment(0, dep_bytes).unwrap();
    builder.rank(0, 0, rank_bytes).unwrap();
    if let Some(bytes) = peer_bytes {
        builder.rank(0, 1, bytes).unwrap();
    }
    let temp = base.directory.join("model-refit");
    let mut writer = Writer::new(File::create(&temp).unwrap(), container::PAYLOAD_FORMAT).unwrap();
    for (name, bytes) in [
        (reader::MANIFEST, builder.sign(&signing).unwrap()),
        (reader::LOCATIONS, locations.encode_to_vec()),
        (
            "frontend.tokenizer",
            tensor_bytes(meta.primary(), "frontend.tokenizer"),
        ),
    ] {
        writer
            .add(name, bytes.len() as u64, Source::Bytes(bytes))
            .unwrap();
    }
    writer.finish().unwrap();
    drop(meta);
    fs::rename(temp, base.directory.join("model.safetensors")).unwrap();
    let publishers = [Publisher {
        name: "Development".into(),
        namespace: "local-development".into(),
        public_key,
        development: true,
    }];
    let output = scratch.join("refitted");
    let checkpoint = scratch.join("retrained");
    let apply = |base_path: &Path,
                 old: &[u8],
                 new: &[u8],
                 shape: &[u64],
                 signer: &signature::Ed25519KeyPair| {
        refit_replicated(&RefitRequest {
            source: &base.directory,
            output: &output,
            publishers: &publishers,
            key: signer,
            source_checkpoint: base_path,
            checkpoint: &checkpoint,
            updates: &[Bf16Update {
                name: "layer-000".into(),
                shape: shape.to_vec(),
                expected: old.to_vec(),
                replacement: new.to_vec(),
            }],
        })
    };
    let wrong = scratch.join("unrelated").join("fixture");
    let err = apply(&wrong, b"1234", b"5678", &[2], &signing).unwrap_err();
    assert!(err.to_string().contains("base checkpoint differs"), "{err}");
    assert!(!output.exists());
    let attempt = |old: &[u8], new: &[u8], shape: &[u64], signer: &signature::Ed25519KeyPair| {
        apply(&scratch.join("fixture"), old, new, shape, signer)
    };
    assert!(attempt(b"1234", b"5678", &[2], &key()).is_err());
    assert!(attempt(b"abcd", b"5678", &[2], &signing).is_err());
    assert!(attempt(b"1234", b"1234", &[2], &signing).is_err());
    assert!(attempt(b"1234", b"5678", &[1, 2], &signing).is_err());
    assert!(attempt(b"1234", &[0x80, 0x7f, 0, 0], &[2], &signing).is_err());
    assert!(!output.exists());
    attempt(b"1234", b"5678", &[2], &signing).unwrap();
    assert!(attempt(b"1234", b"5678", &[2], &signing).is_err());
    for (dir, content) in [(&base.directory, b"abcd1234"), (&output, b"abcd5678")] {
        let ranks = authenticated_prepared_ranks(dir, 0, &publishers).unwrap();
        let payload = ranks[0].owners[0].source.unwrap().payload;
        assert_eq!(payload, PayloadId::of(content));
        if let Some(bytes) = peer {
            let mut expected = *bytes;
            expected[4..].copy_from_slice(&content[4..]);
            assert_eq!(ranks.len(), 2);
            assert_eq!(
                ranks[1].owners[0].source.unwrap().payload,
                PayloadId::of(&expected)
            );
            assert_eq!(
                dir.join("weights/peer.safetensors").exists(),
                bytes != b"abcd1234"
            );
        }
        let path = dir.join("deployments/sm120-tp1/rank-0/graphs.safetensors");
        assert_eq!(
            tensor_bytes(&Container::open(&path).unwrap(), COMPANION_TENSOR),
            base.stored
        );
    }
}

#[test]
fn frontend_edits_preserve_payloads_and_source_and_verify_signatures() {
    let scratch = Scratch::new("edit");
    let signing = key();
    let source = editable_fixture(&scratch, &signing);
    for (suffix, template) in [("alias", None), ("both", Some(MEDIUM.as_bytes()))] {
        let before = Metadata::open(&source.directory).unwrap();
        let original = fs::read(source.directory.join("model.safetensors")).unwrap();
        let output = scratch.join(suffix);
        edit(&EditRequest {
            source: &source.directory,
            output: &output,
            publishers: &source.publishers,
            key: &signing,
            served_model_name: Some("nvidia/model"),
            chat_template: template,
        })
        .unwrap();
        let after = Metadata::open(&output).unwrap();
        let publisher = Publisher {
            name: "Development".into(),
            namespace: "local-development".into(),
            public_key: signing.public_key().as_ref().try_into().unwrap(),
            development: true,
        };
        let verified = protect::verify(
            &after.envelope,
            &[publisher],
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(
            verified
                .deployment()
                .unwrap()
                .contract
                .as_ref()
                .unwrap()
                .served_names,
            ["nvidia/model"]
        );
        assert_eq!(verified.core().model_identity, "fixture");
        assert_eq!(
            fs::read(source.directory.join("model.safetensors")).unwrap(),
            original
        );
        let old_envelope = protect::envelope(&before.envelope).unwrap();
        let new_envelope = protect::envelope(&after.envelope).unwrap();
        assert_ne!(old_envelope.core_id, new_envelope.core_id);
        assert_eq!(old_envelope.ranks[0].body, new_envelope.ranks[0].body);
        let checked = Verified::open(&output, None).unwrap();
        checked.payload_files().unwrap().verify().unwrap();
        for relative in [
            "weights/layer-000.safetensors",
            "deployments/sm120-tp1/rank-0/graphs.safetensors",
        ] {
            assert_eq!(
                fs::read(source.directory.join(relative)).unwrap(),
                fs::read(output.join(relative)).unwrap()
            );
        }
        assert_eq!(
            tensor_bytes(after.primary(), "frontend.chat-template"),
            template.unwrap_or(TEMPLATE.as_bytes())
        );
        assert_eq!(
            tensor_bytes(before.primary(), "frontend.tokenizer"),
            tensor_bytes(after.primary(), "frontend.tokenizer")
        );
    }
}

#[test]
fn invalid_edits_and_untrusted_sources_leave_no_output() {
    let scratch = Scratch::new("edit-reject");
    let signing = key();
    let source = editable_fixture(&scratch, &signing);
    for (name, alias, template, trusted) in [
        ("empty", None, None, true),
        ("bad-name", Some(""), None, true),
        ("unmarked", None, Some("{{ messages }}".as_bytes()), true),
        ("syntax", None, Some("{% bad %}".as_bytes()), true),
        ("utf8", None, Some(b"\xff".as_slice()), true),
        ("untrusted", Some("name"), None, false),
    ] {
        let output = scratch.join(name);
        assert!(
            edit(&EditRequest {
                source: &source.directory,
                output: &output,
                publishers: if trusted { &source.publishers } else { &[] },
                key: &signing,
                served_model_name: alias,
                chat_template: template
            })
            .is_err()
        );
        assert!(!output.exists());
    }
}

#[test]
fn packed_input_keeps_stored_executable_bytes() {
    let scratch = Scratch::new("edit-packed");
    let signing = key();
    let source = editable_fixture(&scratch, &signing);
    let packed = scratch.join("input.safetensors");
    pack(&source.directory, &packed).unwrap();
    let output = scratch.join("edited");
    edit(&EditRequest {
        source: &packed,
        output: &output,
        publishers: &source.publishers,
        key: &signing,
        served_model_name: Some("name"),
        chat_template: Some(MEDIUM.as_bytes()),
    })
    .unwrap();
    let verified = Verified::open(&output, None).unwrap();
    let payloads = verified.payload_files().unwrap();
    payloads.verify().unwrap();
    for expected in [&source.payload, &source.stored] {
        let stored = payloads.get(PayloadId::of(expected).as_bytes()).unwrap();
        let mut actual = vec![0; expected.len()];
        stored.read_at(0, &mut actual).unwrap();
        assert_eq!(&actual, expected);
    }
}
