/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Convert and re-sign payload-format cores without CUDA initialization.
use super::{ExportResult as Result, invalid};
use super::protection::PublisherRequest;
#[cfg(test)]
use super::protection::Publisher;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{collections::BTreeSet, path::Path, time::SystemTime};

/// Report which canonical form a core uses, or `legacy` for the blob format.
#[pyfunction]
fn export_payload_form(py: Python<'_>, source: String) -> PyResult<String> {
    py.detach(|| {
        let form = helios_core::core::conversion::form(Path::new(&source))?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(
            match form {
                None => "legacy",
                Some(helios_core::core::conversion::Form::Packed) => "packed",
                Some(helios_core::core::conversion::Form::Directory) => "directory",
            }
            .to_string(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Convert a payload-format core between its packed and directory forms.
///
/// This is keyless: signed bodies, signatures, compressed executables and payload bytes are
/// copied exactly; only the unsigned location tensor is re-encoded.
#[pyfunction]
fn export_payload_convert(
    py: Python<'_>,
    source: String,
    destination: String,
    form: String,
) -> PyResult<String> {
    py.detach(|| {
        let (source, destination) = (Path::new(&source), Path::new(&destination));
        // Verification and copying of a large core take minutes; report them as the
        // export does, on standard error, and keep standard output for the result lines.
        let progress = helios_core::startup::StartupProgress::stderr_rows();
        match form.as_str() {
            "packed" => helios_core::core::conversion::pack_with(source, destination, None, &progress)?,
            "directory" => {
                helios_core::core::conversion::unpack_with(source, destination, None, &progress)?
            }
            other => {
                return Err(super::invalid(format!(
                    "unknown payload core form {other:?}"
                )));
            }
        }
        let bytes = packed_bytes(destination);
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(
            serde_json::json!({
                "form": form,
                "destination": destination.display().to_string(),
                "bytes": bytes,
            })
            .to_string(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}
fn packed_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        total = total.saturating_add(packed_bytes(&entry.path()));
    }
    total
}

#[derive(serde::Deserialize)]
struct PublicProfile {
    #[serde(default)]
    name: String,
    namespace: String,
    public_key: Vec<u8>,
    #[serde(default)]
    development: bool,
}

pub(crate) fn payload_publishers(profiles: &str) -> Result<Vec<helios_core::runtime_core::Publisher>> {
    let profiles: Vec<PublicProfile> = serde_json::from_str(profiles)?;
    profiles
        .into_iter()
        .map(|profile| {
            Ok(helios_core::runtime_core::Publisher {
                name: if profile.name.is_empty() {
                    profile.namespace.clone()
                } else {
                    profile.name
                },
                namespace: profile.namespace,
                public_key: profile
                    .public_key
                    .as_slice()
                    .try_into()
                    .map_err(|_| super::invalid("publisher public key must be 32 bytes"))?,
                development: profile.development,
            })
        })
        .collect()
}

/// Combine independently prepared TP cores into one signed core.
#[pyfunction]
fn export_payload_combine(
    py: Python<'_>,
    sources: Vec<String>,
    destination: String,
    publisher: String,
    profiles: String,
    accepted: String,
    target_accepted: String,
    form: String,
) -> PyResult<String> {
    let request: PublisherRequest =
        serde_json::from_str(&publisher).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let publishers =
        payload_publishers(&profiles).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if form != "directory" && form != "packed" {
        return Err(PyValueError::new_err(format!(
            "unknown core form {form:?}"
        )));
    }
    py.detach(|| {
        use helios_core::core::conversion;
        let source_paths: Vec<std::path::PathBuf> =
            sources.iter().map(std::path::PathBuf::from).collect();
        let publisher = request.publisher()?;
        let destination = Path::new(&destination);
        let progress = helios_core::startup::StartupProgress::stderr_rows();
        // Packed output is published to native staging then converted by the
        // shared keyless container writer; Python never touches the tree.
        let published = if form == "packed" {
            let parent = destination.parent().unwrap_or(Path::new("."));
            std::fs::create_dir_all(parent)?;
            let staging = tempfile::Builder::new()
                .prefix(".flare-packed-")
                .tempdir_in(parent)?;
            let directory = staging.path().join("core");
            let published = conversion::combine_with(
                &conversion::CombineRequest {
                    sources: &source_paths,
                    output: &directory,
                    publishers: &publishers,
                    accepted: &accepted,
                    target_accepted: &target_accepted,
                    target_publisher: None,
                    key: publisher.signing_key(),
                },
                &progress,
            )?;
            conversion::pack_with(&published.directory, destination, None, &progress)?;
            published
        } else {
            conversion::combine_with(
                &conversion::CombineRequest {
                    sources: &source_paths,
                    output: destination,
                    publishers: &publishers,
                    accepted: &accepted,
                    target_accepted: &target_accepted,
                    target_publisher: None,
                    key: publisher.signing_key(),
                },
                &progress,
            )?
        };
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(
            serde_json::json!({
                "form": form,
                "destination": destination.display().to_string(),
                "payloads": published.payloads.len(),
            })
            .to_string(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Assemble independently prepared deployments into one signed core by
/// deduplicating shared companion payloads directly by SHA-256 without
/// emitting derivations.
#[pyfunction]
#[pyo3(signature = (sources, destination, publisher, profiles, accepted, target_accepted, form="directory"))]
fn export_payload_assemble(
    py: Python<'_>,
    sources: Vec<String>,
    destination: String,
    publisher: String,
    profiles: String,
    accepted: String,
    target_accepted: String,
    form: &str,
) -> PyResult<String> {
    let request: PublisherRequest =
        serde_json::from_str(&publisher).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let publishers =
        payload_publishers(&profiles).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if form != "directory" && form != "packed" {
        return Err(PyValueError::new_err(format!(
            "unknown core form {form:?}"
        )));
    }
    let form_owned = form.to_string();
    py.detach(|| {
        use helios_core::core::conversion;
        let source_paths: Vec<std::path::PathBuf> =
            sources.iter().map(std::path::PathBuf::from).collect();
        let publisher = request.publisher()?;
        let destination = Path::new(&destination);
        let published = if form_owned == "packed" {
            let parent = destination.parent().unwrap_or(Path::new("."));
            std::fs::create_dir_all(parent)?;
            let staging = tempfile::Builder::new()
                .prefix(".flare-packed-")
                .tempdir_in(parent)?;
            let directory = staging.path().join("core");
            let published = conversion::assemble_deployments(&conversion::CombineRequest {
                sources: &source_paths,
                output: &directory,
                publishers: &publishers,
                accepted: &accepted,
                target_accepted: &target_accepted,
                target_publisher: None,
                key: publisher.signing_key(),
            })?;
            conversion::pack(&published.directory, destination)?;
            published
        } else {
            conversion::assemble_deployments(&conversion::CombineRequest {
                sources: &source_paths,
                output: destination,
                publishers: &publishers,
                accepted: &accepted,
                target_accepted: &target_accepted,
                target_publisher: None,
                key: publisher.signing_key(),
            })?
        };
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(
            serde_json::json!({
                "form": form_owned,
                "destination": destination.display().to_string(),
                "payloads": published.payloads.len(),
            })
            .to_string(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Assemble independently prepared LCM directory cores into one signed
/// multi-deployment directory core, packing shared and shard atoms into
/// bounded group companions without emitting derivations.
#[pyfunction]
#[pyo3(signature = (sources, destination, publisher, profiles, accepted, target_accepted, fail_on_divergence=false, exclude_deployments=None))]
fn export_payload_assemble_lcm(
    py: Python<'_>,
    sources: Vec<String>,
    destination: String,
    publisher: String,
    profiles: String,
    accepted: String,
    target_accepted: String,
    fail_on_divergence: bool,
    exclude_deployments: Option<Vec<(usize, String)>>,
) -> PyResult<String> {
    let request: PublisherRequest =
        serde_json::from_str(&publisher).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let publishers =
        payload_publishers(&profiles).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let exclusions = exclude_deployments.unwrap_or_default();
    py.detach(|| {
        let source_paths: Vec<std::path::PathBuf> =
            sources.iter().map(std::path::PathBuf::from).collect();
        let publisher = request.publisher()?;
        let report = super::lcm_atoms::assemble_lcm_deployments_excluding(
            &super::lcm_atoms::LcmAssembleRequest {
                sources: &source_paths,
                output: Path::new(&destination),
                publishers: &publishers,
                accepted: &accepted,
                target_accepted: &target_accepted,
                key: publisher.signing_key(),
                fail_on_divergence,
            },
            &exclusions,
        )?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(serde_json::to_string(&report)?)
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[derive(serde::Deserialize)]
struct ExternalRepositoryHintInput {
    id: u32,
    #[serde(default)]
    repository: String,
    commit_sha: String,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum RelocatedTargetInput {
    Tuple(u32, String),
    Object {
        #[serde(alias = "repository_id")]
        external_repository_id: u32,
        #[serde(alias = "path")]
        file: String,
    },
}

fn validate_relocate_prefix(prefix: &str) -> Result<()> {
    if prefix.is_empty() {
        return Err(invalid("relocate_prefix must be nonempty"));
    }
    if prefix.starts_with('/') {
        return Err(invalid("relocate_prefix must not start with '/'"));
    }
    if prefix.contains('\\') || prefix.split('/').any(|part| part == "..") {
        return Err(invalid(
            "relocate_prefix must be a portable relative companion path prefix",
        ));
    }
    Ok(())
}

fn relocate_payload(
    source: &Path,
    destination: &Path,
    raw_hints: Vec<ExternalRepositoryHintInput>,
    raw_relocated: std::collections::BTreeMap<String, RelocatedTargetInput>,
    relocate_prefix: Option<&str>,
) -> Result<String> {
    use helios_core::core::{PayloadId, conversion, reader, schema::wire};
    if let Some(prefix) = relocate_prefix {
        validate_relocate_prefix(prefix)?;
        if !raw_relocated.is_empty() {
            return Err(invalid(
                "cannot specify both relocated map and relocate_prefix",
            ));
        }
    }
    let mut external_repositories: Vec<wire::ExternalRepositoryHint> = raw_hints
        .into_iter()
        .map(|hint| wire::ExternalRepositoryHint {
            id: hint.id,
            repository: hint.repository,
            commit_sha: hint.commit_sha,
        })
        .collect();
    let mut relocated: std::collections::BTreeMap<PayloadId, (u32, String)> =
        std::collections::BTreeMap::new();
    for (hex_id, target) in raw_relocated {
        let id = PayloadId::parse(&hex_id)?;
        let pair = match target {
            RelocatedTargetInput::Tuple(repo_id, path) => (repo_id, path),
            RelocatedTargetInput::Object {
                external_repository_id,
                file,
            } => (external_repository_id, file),
        };
        relocated.insert(id, pair);
    }
    let needs_metadata =
        relocate_prefix.is_some() || external_repositories.iter().any(|hint| hint.id == 0);
    let metadata = if needs_metadata {
        Some(reader::Metadata::open(source)?)
    } else {
        None
    };
    if let Some(metadata) = metadata.as_ref()
        && external_repositories.iter().any(|hint| hint.id == 0)
    {
        let mut max_id = metadata
            .locations
            .external_repositories
            .iter()
            .map(|hint| hint.id)
            .chain(external_repositories.iter().map(|hint| hint.id))
            .max()
            .unwrap_or(0);
        let mut assigned_zero_ids = Vec::new();
        for hint in &mut external_repositories {
            if hint.id != 0 {
                continue;
            }
            if let Some(existing) = metadata
                .locations
                .external_repositories
                .iter()
                .find(|existing| {
                    existing.repository == hint.repository
                        && existing.commit_sha == hint.commit_sha
                })
            {
                hint.id = existing.id;
            } else {
                max_id = max_id
                    .checked_add(1)
                    .ok_or_else(|| invalid("external repository hint id overflow"))?;
                hint.id = max_id;
            }
            assigned_zero_ids.push(hint.id);
        }
        if relocate_prefix.is_none() && assigned_zero_ids.len() == 1 {
            let assigned = assigned_zero_ids[0];
            for (hint_id, _) in relocated.values_mut() {
                if *hint_id == 0 {
                    *hint_id = assigned;
                }
            }
        }
    }
    if let Some(prefix) = relocate_prefix {
        if external_repositories.len() != 1 {
            return Err(invalid(
                "relocate_prefix requires exactly one external repository hint",
            ));
        }
        let hint_id = external_repositories[0].id;
        let metadata = metadata.as_ref().expect("metadata opened for relocate_prefix");
        for loc in &metadata.locations.locations {
            if !loc.file.is_empty() && loc.file.starts_with(prefix) {
                let raw: [u8; 32] = loc
                    .payload_id
                    .as_slice()
                    .try_into()
                    .map_err(|_| invalid("payload id must be 32 bytes"))?;
                relocated.insert(PayloadId::from_bytes(raw), (hint_id, loc.file.clone()));
            }
        }
        if relocated.is_empty() {
            return Err(invalid(format!(
                "no companion locations match relocate_prefix {prefix:?}"
            )));
        }
    }
    let relocated_count = relocated.len();
    conversion::relocate_locations(&conversion::RelocateLocationsRequest {
        source,
        output: destination,
        external_repositories,
        relocated,
    })?;
    Ok(serde_json::json!({
        "destination": destination.display().to_string(),
        "relocated": relocated_count,
    })
    .to_string())
}

/// Keylessly rewrite unsigned `flare.locations` in a directory core so selected
/// companion payloads resolve through external repository hints.
#[pyfunction]
#[pyo3(signature = (source, destination, external_repositories_json, relocated_json, relocate_prefix=None))]
fn export_payload_relocate(
    py: Python<'_>,
    source: String,
    destination: String,
    external_repositories_json: String,
    relocated_json: String,
    relocate_prefix: Option<String>,
) -> PyResult<String> {
    let raw_hints: Vec<ExternalRepositoryHintInput> =
        serde_json::from_str(&external_repositories_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let raw_relocated: std::collections::BTreeMap<String, RelocatedTargetInput> =
        serde_json::from_str(&relocated_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.detach(|| {
        relocate_payload(
            Path::new(&source),
            Path::new(&destination),
            raw_hints,
            raw_relocated,
            relocate_prefix.as_deref(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn export_payload_edit(
    py: Python<'_>,
    source: String,
    destination: String,
    publisher: String,
    profiles: String,
    served_model_name: Option<String>,
    chat_template: Option<Vec<u8>>,
) -> PyResult<()> {
    let request: PublisherRequest = serde_json::from_str(&publisher)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let publishers = payload_publishers(&profiles)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.detach(|| -> Result<()> {
        let publisher = request.publisher()?;
        helios_core::core::conversion::edit(&helios_core::core::conversion::EditRequest {
            source: Path::new(&source),
            output: Path::new(&destination),
            publishers: &publishers,
            key: publisher.signing_key(),
            served_model_name: served_model_name.as_deref(),
            chat_template: chat_template.as_deref(),
        })?;
        Ok(())
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Refit explicitly named replicated BF16 weights of a local development deployment.
#[pyfunction]
fn export_refit_replicated(
    py: Python<'_>,
    source: String,
    destination: String,
    source_checkpoint: String,
    checkpoint: String,
    publisher: String,
    profiles: String,
    updates: Vec<(String, Vec<u64>, Vec<u8>, Vec<u8>)>,
) -> PyResult<()> {
    use helios_core::core::conversion::{Bf16Update, RefitRequest, refit_replicated};
    let request: PublisherRequest = serde_json::from_str(&publisher)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let publishers = payload_publishers(&profiles)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.detach(|| -> Result<()> {
        let publisher = request.publisher()?;
        let updates = updates.into_iter().map(|(name, shape, expected, replacement)| Bf16Update {
            name, shape, expected, replacement,
        }).collect::<Vec<_>>();
        refit_replicated(&RefitRequest {
            source: Path::new(&source),
            output: Path::new(&destination),
            source_checkpoint: Path::new(&source_checkpoint),
            checkpoint: Path::new(&checkpoint),
            publishers: &publishers,
            key: publisher.signing_key(),
            updates: &updates,
        })?;
        Ok(())
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Re-sign one payload core under a fresh identity, authenticating executables
/// without recompression.
#[pyfunction]
fn export_payload_promote(
    py: Python<'_>,
    source: String,
    destination: String,
    publisher: String,
    profiles: String,
    accepted: String,
    target_accepted: String,
    target_publisher: Option<String>,
) -> PyResult<String> {
    let request: PublisherRequest =
        serde_json::from_str(&publisher).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let publishers =
        payload_publishers(&profiles).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let target_publisher: Option<helios_core::core::conversion::TargetPublisher> =
        target_publisher
            .map(|value| serde_json::from_str(&value))
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.detach(|| {
        let publisher = request.publisher()?;
        let progress = helios_core::startup::StartupProgress::stderr_rows();
        let published = helios_core::core::conversion::promote_with(
            Path::new(&source),
            Path::new(&destination),
            &publishers,
            &accepted,
            &target_accepted,
            target_publisher.as_ref(),
            publisher.signing_key(),
            &progress,
        )?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(
            serde_json::json!({
                "form": "directory",
                "destination": published.directory.display().to_string(),
                "payloads": published.payloads.len(),
            })
            .to_string(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Install a payload core into the shared cache as a committed leased entry,
/// optionally exporting that entry to an exact destination path.
///
/// Cache entries use the directory canonical form. Packed input and a primary
/// file path are accepted directly; no Python or intermediate tree is created.
#[pyfunction]
#[pyo3(signature = (source, cache, destination, profiles, form, adopt_source = false))]
fn export_payload_convert_cache(
    py: Python<'_>,
    source: String,
    cache: String,
    destination: String,
    profiles: String,
    form: String,
    adopt_source: bool,
) -> PyResult<String> {
    py.detach(|| convert_cache(&source, &cache, &destination, &profiles, &form, adopt_source))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Install one payload core into the shared cache without selecting it until
/// the optional standalone export has succeeded.
fn convert_cache(
    source: &str,
    cache: &str,
    destination: &str,
    profiles: &str,
    form: &str,
    adopt_source: bool,
) -> Result<String> {
    convert_cache_at(
        source,
        cache,
        destination,
        profiles,
        form,
        adopt_source,
        SystemTime::now(),
    )
}

fn convert_cache_at(
    source: &str,
    cache: &str,
    destination: &str,
    profiles: &str,
    form: &str,
    adopt_source: bool,
    at: SystemTime,
) -> Result<String> {
    let publishers = payload_publishers(profiles)?;
    if form != "directory" {
        return Err(invalid("cache entries use the directory canonical form"));
    }
    use helios_core::core::cache::{CoreSource, Root};
    use helios_core::core::protection::Selection;
    let root = Root::open(cache)?;
    let metadata = helios_core::core::reader::Metadata::open(Path::new(source))?;
    let envelope = helios_core::core::protection::envelope(&metadata.envelope)?;
    let mut selections = Vec::with_capacity(envelope.deployments.len());
    for index in 0..envelope.deployments.len() {
        selections.push(Selection::Deployment {
            deployment: index,
            rank: None,
        });
    }
    if selections.is_empty() {
        return Err(invalid("payload core has no deployment"));
    }
    let mut core_source = CoreSource::open(Path::new(source), &publishers, selections[0])?;
    if selections.len() > 1 {
        core_source = core_source.union(&publishers, &selections)?;
    }
    let model = core_source
        .verified()
        .first()
        .map(|verified| verified.core().model_identity.as_str())
        .filter(|identity| !identity.is_empty())
        .ok_or_else(|| invalid("payload core has no model identity"))?;
    let model = helios_core::core::cache::model_key(model)?;
    let candidate = converted_core_candidate(core_source.verified(), at)?;
    // Reserve the readable name before installation. The reservation stays held
    // through commit, so same-minute conversions receive numeric suffixes rather
    // than racing a caller-chosen entry string.
    let staging = root.stage_named(&model, &candidate)?;
    let mut plan = root.plan_acquisition(core_source)?;
    if adopt_source {
        plan = plan.adopt_companions();
    }
    // Commit the entry without selecting it: a standalone export may still
    // fail, and a failed conversion must leave the prior default untouched.
    let committed = root.install_planned_named(plan, staging)?;
    if !destination.is_empty() {
        if let Err(error) = root.export_entry(&committed, Path::new(destination)) {
            let entry_id = committed.id().to_string();
            let model_key = committed.model().to_string();
            drop(committed);
            return match root.remove(&model_key, &entry_id, false) {
                Ok(()) => Err(error.into()),
                Err(cleanup) => Err(invalid(format!(
                    "{error}; the failed conversion left cache entry {model_key}@{entry_id}, which could not be removed: {cleanup}; remove it with `flare models remove`"
                ))),
            };
        }
    }
    // The entry is complete; this is the only step that selects it. A failure
    // here may already be visible, so no rollback of another caller's ref.
    if let Err(error) = root.publish_entry(&committed) {
        let entry_id = committed.id().to_string();
        let model_key = committed.model().to_string();
        drop(committed);
        return Err(invalid(format!(
            "publishing the default for completed cache entry {model_key}@{entry_id} failed: {error}; the entry is retained and the ref update may already be visible; verify with `flare models list`"
        )));
    }
    Ok::<_, Box<dyn std::error::Error + Send + Sync>>(
        serde_json::json!({
            "form": "directory",
            "model": committed.model(),
            "entry": committed.id(),
            "entry_path": committed.directory().display().to_string(),
            "destination": destination,
        })
        .to_string(),
    )
}

/// Name a converted core from its authenticated deployment identities.
fn converted_core_candidate(
    verified: &[helios_core::core::protection::VerifiedCore],
    at: SystemTime,
) -> Result<String> {
    use helios_core::core::naming;
    let mut sizes = BTreeSet::new();
    let mut platform: Option<&str> = None;
    for core in verified {
        let deployment = core
            .deployment()
            .ok_or_else(|| invalid("converted core lacks a deployment"))?;
        let tp = helios_core::core::schema::effective_tensor_parallel(deployment)
            .ok_or_else(|| invalid("converted core has a zero tensor-parallel size"))?;
        sizes.insert(tp);
        let hardware = core.core().hardware_identity.as_str();
        if naming::PLATFORMS.contains(&hardware) {
            if let Some(previous) = platform {
                if previous != hardware {
                    return Err(invalid(format!(
                        "converted deployments span {previous} and {hardware}; names require one device identity"
                    )));
                }
            } else {
                platform = Some(hardware);
            }
        }
    }
    let sizes: Vec<u32> = sizes.into_iter().collect();
    helios_core::core::naming::deployment_candidate(platform, &sizes, at)
        .ok_or_else(|| invalid("converted core naming requires a tensor-parallel size"))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(export_payload_form, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_convert, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_combine, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_assemble, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_assemble_lcm, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_relocate, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_promote, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_edit, module)?)?;
    module.add_function(wrap_pyfunction!(export_refit_replicated, module)?)?;
    module.add_function(wrap_pyfunction!(export_payload_convert_cache, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Publish one signed payload core whose model identity is `t/model`.
    fn payload_core(root: &std::path::Path) -> (std::path::PathBuf, Publisher) {
        use helios_core::core::{PayloadId, container, export as payload_export, schema::wire};
        let publisher = Publisher::from_seed(
            &[7u8; 32],
            "t".into(),
            "https://huggingface.co/t/model".into(),
            false,
            None,
        )
        .unwrap();
        let directory = root.join("core");
        std::fs::create_dir_all(&directory).unwrap();
        let weights = b"convert cache weights".to_vec();
        let weights_id = PayloadId::of(&weights);
        let weights_path = root.join("weights.bin");
        std::fs::write(&weights_path, &weights).unwrap();
        let graph = root.join("graph.bin");
        std::fs::write(&graph, b"graph-bytes").unwrap();
        let runtime = helios_core::runtime_core::wire::ServingContract {
            model_id: "t/model".into(),
            identity: "t/model".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(helios_core::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![helios_core::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: weights.len() as u64,
                alignment: 4096,
                ..Default::default()
            }],
            initializers: vec![wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: weights_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: weights.len() as u64,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = payload_export::PublishRequest {
            core: wire::CoreBody {
                model_identity: "t/model".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(helios_core::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    helios_core::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "t".into(),
                    official_source: "https://huggingface.co/t/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![payload_export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(runtime),
                    ..Default::default()
                },
                ranks: vec![payload_export::PublishRank {
                    body: rank,
                    payloads: vec![payload_export::PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: "weights/layer-000.safetensors".into(),
                        tensor: Some(container::COMPANION_TENSOR.into()),
                        source: container::Slice::new(
                            std::sync::Arc::new(std::fs::File::open(&weights_path).unwrap()),
                            0,
                            weights.len() as u64,
                        )
                        .unwrap()
                        .into(),
                        id: weights_id,
                    }],
                    resources: vec![payload_export::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph,
                        nbytes: 11,
                    }],
                }],
            }],
            core_id: [51u8; 32],
            public_key: publisher.public_key().try_into().unwrap(),
            accepted: "t".into(),
            no_weights: false,
        };
        payload_export::publish(
            &request,
            publisher.signing_key(),
            payload_export::Destination::Directory(&directory),
        )
        .unwrap();
        (directory.join("model.safetensors"), publisher)
    }

    fn profiles(publisher: &Publisher) -> String {
        serde_json::json!([{
            "name": "t",
            "namespace": "t",
            "public_key": publisher.public_key(),
            "development": false,
        }])
        .to_string()
    }

    fn fixed_time() -> SystemTime {
        std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_792_228_980)
    }

    #[test]
    fn cache_conversion_selects_only_after_a_successful_standalone_export() {
        use helios_core::core::cache::{CoreSource, Root};
        let scratch = tempfile::tempdir().unwrap();
        let (source, publisher) = payload_core(scratch.path());
        let cache = scratch.path().join("cache");
        let model = helios_core::core::cache::model_key("t/model").unwrap();
        let publishers = payload_publishers(&profiles(&publisher)).unwrap();
        let selection = helios_core::core::protection::Selection::Deployment {
            deployment: 0,
            rank: None,
        };
        {
            // The prior default is a verified payload entry.
            let source_core = CoreSource::open(&source, &publishers, selection).unwrap();
            let root = Root::open(&cache).unwrap();
            root.install_core(source_core, &model, "prior")
                .unwrap();
        }

        // A failed standalone export must not select the new entry or void the old one.
        let occupied = scratch.path().join("occupied");
        std::fs::create_dir_all(&occupied).unwrap();
        std::fs::write(occupied.join("keep"), b"keep").unwrap();
        let error = convert_cache_at(
            &source.display().to_string(),
            &cache.display().to_string(),
            &occupied.display().to_string(),
            &profiles(&publisher),
            "directory",
            false,
            fixed_time(),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("export destination {} already exists", occupied.display())
        );
        assert_eq!(std::fs::read(occupied.join("keep")).unwrap(), b"keep");
        let root = Root::open(&cache).unwrap();
        assert_eq!(root.ref_entry(&model).unwrap().as_deref(), Some("prior"));
        assert_eq!(root.versions(&model).unwrap(), vec!["prior".to_string()]);

        // A successful conversion selects the converted entry.
        let destination = scratch.path().join("converted");
        convert_cache_at(
            &source.display().to_string(),
            &cache.display().to_string(),
            &destination.display().to_string(),
            &profiles(&publisher),
            "directory",
            false,
            fixed_time(),
        )
        .unwrap();
        // The exported tree verifies as a signed core and still matches the
        // installed entry's payload closure.
        let exported = CoreSource::open(
            &destination.join("model.safetensors"),
            &publishers,
            selection,
        )
        .unwrap();
        let root = Root::open(&cache).unwrap();
        let current = root.ref_entry(&model).unwrap().unwrap();
        assert_ne!(current, "prior");
        assert_eq!(current, "unknown-device-tp1-202610170923");
        let selected = root.entry(&model, &current).unwrap();
        root.verify_ready(&selected, &exported).unwrap();
        assert!(root.versions(&model).unwrap().contains(&current));
    }

    #[test]
    fn payload_cache_conversion_reserves_same_minute_names() {
        let scratch = tempfile::tempdir().unwrap();
        let (source, publisher) = payload_core(scratch.path());
        let cache = scratch.path().join("cache");
        let model = helios_core::core::cache::model_key("t/model").unwrap();
        for _ in 0..2 {
            convert_cache_at(
                &source.display().to_string(),
                &cache.display().to_string(),
                "",
                &profiles(&publisher),
                "directory",
                false,
                fixed_time(),
            )
            .unwrap();
        }
        let root = helios_core::core::cache::Root::open(&cache).unwrap();
        let mut versions = root.versions(&model).unwrap();
        versions.sort();
        assert_eq!(
            versions,
            vec![
                "unknown-device-tp1-202610170923".to_string(),
                "unknown-device-tp1-202610170923-2".to_string(),
            ]
        );
        assert_eq!(
            root.ref_entry(&model).unwrap().as_deref(),
            Some("unknown-device-tp1-202610170923-2")
        );
    }

    #[test]
    fn cache_conversion_installs_all_deployments_of_a_combined_core() {
        use helios_core::core::{PayloadId, container, export as payload_export, schema::wire};
        let scratch = tempfile::tempdir().unwrap();
        let publisher = Publisher::from_seed(
            &[7u8; 32],
            "t".into(),
            "https://huggingface.co/t/model".into(),
            false,
            None,
        )
        .unwrap();
        let source = scratch.path().join("combined");
        std::fs::create_dir_all(&source).unwrap();
        let shared = b"shared-slab-bytes".to_vec();
        let shared_id = PayloadId::of(&shared);
        let shared_path = scratch.path().join("shared.bin");
        std::fs::write(&shared_path, &shared).unwrap();
        let res_only = b"resident-only-state".to_vec();
        let res_id = PayloadId::of(&res_only);
        let res_path = scratch.path().join("res.bin");
        std::fs::write(&res_path, &res_only).unwrap();
        let pool_only = b"pooled-only-state".to_vec();
        let pool_id = PayloadId::of(&pool_only);
        let pool_path = scratch.path().join("pool.bin");
        std::fs::write(&pool_path, &pool_only).unwrap();
        let graph_path = scratch.path().join("graph.bin");
        std::fs::write(&graph_path, b"graph-bytes").unwrap();

        let make_dep = |dep_id: &str, unique_id: PayloadId, unique_len: u64, unique_path: &std::path::Path| {
            let runtime = helios_core::runtime_core::wire::ServingContract {
                model_id: "t/model".into(),
                identity: "t/model".into(),
                max_sequence_tokens: 8,
                prefill_chunk_size: 1,
                pages: 1,
                state_rows: 1,
                page_tokens: 1,
                model_contract: Some(helios_core::runtime_core::wire::ModelContract {
                    vocabulary: 8,
                    graphs: vec![helios_core::runtime_core::wire::GraphContract {
                        graph: "decode".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            };
            let rank = wire::RankBody {
                rank: 0,
                deployment_id: dep_id.into(),
                context: Some(Default::default()),
                allocations: vec![
                    wire::Allocation {
                        name: "shared".into(),
                        nbytes: shared.len() as u64,
                        alignment: 4096,
                        ..Default::default()
                    },
                    wire::Allocation {
                        name: "unique".into(),
                        nbytes: unique_len,
                        alignment: 4096,
                        ..Default::default()
                    },
                ],
                initializers: vec![
                    wire::Initializer {
                        allocation: "shared".into(),
                        destination_offset: 0,
                        source: Some(wire::PayloadUse {
                            slice: Some(wire::PayloadSlice {
                                payload_id: shared_id.as_bytes().to_vec(),
                                offset: 0,
                                nbytes: shared.len() as u64,
                            }),
                            role: wire::PayloadRole::Weights as i32,
                        }),
                    },
                    wire::Initializer {
                        allocation: "unique".into(),
                        destination_offset: 0,
                        source: Some(wire::PayloadUse {
                            slice: Some(wire::PayloadSlice {
                                payload_id: unique_id.as_bytes().to_vec(),
                                offset: 0,
                                nbytes: unique_len,
                            }),
                            role: wire::PayloadRole::InitialState as i32,
                        }),
                    },
                ],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 0,
                    node_count: 1,
                    ..Default::default()
                }],
                ..Default::default()
            };
            payload_export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: dep_id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(runtime),
                    ..Default::default()
                },
                ranks: vec![payload_export::PublishRank {
                    body: rank,
                    resources: vec![payload_export::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path.clone(),
                        nbytes: 11,
                    }],
                    payloads: vec![
                        payload_export::PublishPayload {
                            role: wire::PayloadRole::InitialState,
                            relative: format!("deployments/{dep_id}/rank-0/initial-state.safetensors"),
                            tensor: Some(container::COMPANION_TENSOR.into()),
                            source: container::Slice::new(
                                std::sync::Arc::new(std::fs::File::open(unique_path).unwrap()),
                                0,
                                unique_len,
                            )
                            .unwrap()
                            .into(),
                            id: unique_id,
                        },
                    ],
                }],
            }
        };
        let request = payload_export::PublishRequest {
            core: wire::CoreBody {
                model_identity: "t/model".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(helios_core::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    helios_core::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "t".into(),
                    official_source: "https://huggingface.co/t/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![payload_export::PublishPayload {
                role: wire::PayloadRole::Weights,
                relative: String::new(),
                tensor: Some("weights.shared".into()),
                source: container::Slice::new(
                    std::sync::Arc::new(std::fs::File::open(&shared_path).unwrap()),
                    0,
                    shared.len() as u64,
                )
                .unwrap()
                .into(),
                id: shared_id,
            }],
            deployments: vec![
                make_dep("sm120-tp1", res_id, res_only.len() as u64, &res_path),
                make_dep("sm120-tp1-pool", pool_id, pool_only.len() as u64, &pool_path),
            ],
            core_id: [52u8; 32],
            public_key: publisher.public_key().try_into().unwrap(),
            accepted: "t".into(),
            no_weights: false,
        };
        payload_export::publish(
            &request,
            publisher.signing_key(),
            payload_export::Destination::Directory(&source),
        )
        .unwrap();

        let cache = scratch.path().join("cache");
        convert_cache_at(
            &source.display().to_string(),
            &cache.display().to_string(),
            "",
            &profiles(&publisher),
            "directory",
            false,
            fixed_time(),
        )
        .unwrap();

        let root = helios_core::core::cache::Root::open(&cache).unwrap();
        let model = helios_core::core::cache::model_key("t/model").unwrap();
        let entry_id = root.ref_entry(&model).unwrap().unwrap();
        let entry = root.entry(&model, &entry_id).unwrap();
        let publishers = payload_publishers(&profiles(&publisher)).unwrap();
        let installed = helios_core::core::reader::Metadata::open(entry.directory()).unwrap();
        for dep_idx in 0..2 {
            let verified = helios_core::core::protection::verify_metadata(
                &installed,
                &publishers,
                helios_core::core::protection::Selection::Deployment {
                    deployment: dep_idx,
                    rank: None,
                },
            )
            .unwrap();
            let required = helios_core::core::reader::required_payloads(&verified).unwrap();
            let files = installed
                .payloads(verified.catalog(), required.iter().map(Vec::as_slice))
                .unwrap();
            files.verify().unwrap();
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn payload_cache_conversion_adopt_source_hardlinks_companions() {
        use std::os::unix::fs::MetadataExt;

        let scratch = tempfile::tempdir().unwrap();
        let (source, publisher) = payload_core(scratch.path());
        let source_dir = if source.is_dir() {
            source.as_path()
        } else {
            source.parent().unwrap()
        };
        let source_meta = helios_core::core::reader::Metadata::open(&source).unwrap();
        let mut source_inodes = std::collections::BTreeMap::new();
        for loc in &source_meta.locations.locations {
            if !loc.file.is_empty() {
                let ino = std::fs::metadata(source_dir.join(&loc.file)).unwrap().ino();
                source_inodes.insert(loc.payload_id.clone(), (loc.file.clone(), ino));
            }
        }
        assert!(
            !source_inodes.is_empty(),
            "expected companion payload files in fixture"
        );

        let cache = scratch.path().join("cache");
        convert_cache_at(
            &source.display().to_string(),
            &cache.display().to_string(),
            "",
            &profiles(&publisher),
            "directory",
            true,
            fixed_time(),
        )
        .unwrap();

        let root = helios_core::core::cache::Root::open(&cache).unwrap();
        let model = helios_core::core::cache::model_key("t/model").unwrap();
        let entry_id = root.ref_entry(&model).unwrap().unwrap();
        let entry = root.entry(&model, &entry_id).unwrap();
        let installed = helios_core::core::reader::Metadata::open(entry.directory()).unwrap();
        for loc in &installed.locations.locations {
            if let Some((orig_file, orig_ino)) = source_inodes.get(&loc.payload_id) {
                let installed_ino = std::fs::metadata(entry.directory().join(&loc.file))
                    .unwrap()
                    .ino();
                assert_eq!(
                    installed_ino, *orig_ino,
                    "companion {orig_file} -> {} should hardlink without copying",
                    loc.file
                );
            }
        }
    }

    #[test]
    fn relocate_payload_validates_prefixes_rejects_conflicts_and_chains_dynamic_hint_ids() {
        use helios_core::core::{PayloadId, container, export as payload_export, reader, schema::wire};

        let scratch = tempfile::tempdir().unwrap();
        let publisher = Publisher::from_seed(
            &[8u8; 32],
            "t".into(),
            "https://huggingface.co/t/model".into(),
            false,
            None,
        )
        .unwrap();
        let source = scratch.path().join("source-core");
        std::fs::create_dir_all(&source).unwrap();

        let shared_bytes = b"shared-bucket-weights".to_vec();
        let shard0_bytes = b"shard-00-bucket-weights".to_vec();
        let shard1_bytes = b"shard-01-bucket-weights".to_vec();
        let shared_path = scratch.path().join("shared.bin");
        let shard0_path = scratch.path().join("shard0.bin");
        let shard1_path = scratch.path().join("shard1.bin");
        let graph_path = scratch.path().join("graph.bin");
        std::fs::write(&shared_path, &shared_bytes).unwrap();
        std::fs::write(&shard0_path, &shard0_bytes).unwrap();
        std::fs::write(&shard1_path, &shard1_bytes).unwrap();
        std::fs::write(&graph_path, b"graph-bytes").unwrap();

        let shared_id = PayloadId::of(&shared_bytes);
        let shard0_id = PayloadId::of(&shard0_bytes);
        let shard1_id = PayloadId::of(&shard1_bytes);

        let runtime = helios_core::runtime_core::wire::ServingContract {
            model_id: "t/model".into(),
            identity: "t/model".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(helios_core::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![helios_core::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let init_of = |alloc: &str, id: PayloadId, len: usize| wire::Initializer {
            allocation: alloc.into(),
            destination_offset: 0,
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: id.as_bytes().to_vec(),
                    offset: 0,
                    nbytes: len as u64,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(Default::default()),
            allocations: vec![
                wire::Allocation {
                    name: "shared".into(),
                    nbytes: shared_bytes.len() as u64,
                    alignment: 256,
                    ..Default::default()
                },
                wire::Allocation {
                    name: "shard0".into(),
                    nbytes: shard0_bytes.len() as u64,
                    alignment: 256,
                    ..Default::default()
                },
                wire::Allocation {
                    name: "shard1".into(),
                    nbytes: shard1_bytes.len() as u64,
                    alignment: 256,
                    ..Default::default()
                },
            ],
            initializers: vec![
                init_of("shared", shared_id, shared_bytes.len()),
                init_of("shard0", shard0_id, shard0_bytes.len()),
                init_of("shard1", shard1_id, shard1_bytes.len()),
            ],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = payload_export::PublishRequest {
            core: wire::CoreBody {
                model_identity: "t/model".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(helios_core::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    helios_core::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "t".into(),
                    official_source: "https://huggingface.co/t/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![payload_export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(runtime),
                    ..Default::default()
                },
                ranks: vec![payload_export::PublishRank {
                    body: rank,
                    payloads: vec![
                        payload_export::PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/shared/group-000.safetensors".into(),
                            tensor: None,
                            source: payload_export::PayloadSource::from_file(
                                &shared_path,
                                shared_bytes.len() as u64,
                            ),
                            id: shared_id,
                        },
                        payload_export::PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/shard-00/group-000.safetensors".into(),
                            tensor: None,
                            source: payload_export::PayloadSource::from_file(
                                &shard0_path,
                                shard0_bytes.len() as u64,
                            ),
                            id: shard0_id,
                        },
                        payload_export::PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/shard-01/group-000.safetensors".into(),
                            tensor: None,
                            source: payload_export::PayloadSource::from_file(
                                &shard1_path,
                                shard1_bytes.len() as u64,
                            ),
                            id: shard1_id,
                        },
                    ],
                    resources: vec![payload_export::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path,
                        nbytes: 11,
                    }],
                }],
            }],
            core_id: [53u8; 32],
            public_key: publisher.public_key().try_into().unwrap(),
            accepted: "t".into(),
            no_weights: false,
        };
        payload_export::publish(
            &request,
            publisher.signing_key(),
            payload_export::Destination::Directory(&source),
        )
        .unwrap();

        let mut original_manifest = Vec::new();
        container::Container::open(&source.join("model.safetensors"))
            .unwrap()
            .tensor(reader::MANIFEST)
            .unwrap()
            .copy_to(&mut original_manifest)
            .unwrap();
        let commit_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let commit_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        // Invalid prefixes and zero-match prefixes are rejected loudly.
        for bad_prefix in ["", "/weights/", "weights\\bad", "weights/../escape", "nonexistent/"] {
            let err = relocate_payload(
                &source,
                &scratch.path().join(format!("bad-{}", bad_prefix.len())),
                vec![ExternalRepositoryHintInput {
                    id: 0,
                    repository: "org/repo-a".into(),
                    commit_sha: commit_a.into(),
                }],
                std::collections::BTreeMap::new(),
                Some(bad_prefix),
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("relocate_prefix"),
                "expected relocate_prefix error for {bad_prefix:?}, got: {err}"
            );
        }

        // Simultaneous non-empty relocated map and relocate_prefix is rejected.
        let mut explicit = std::collections::BTreeMap::new();
        explicit.insert(
            shared_id.to_hex(),
            RelocatedTargetInput::Tuple(1, "weights/shared/group-000.safetensors".into()),
        );
        let conflict_err = relocate_payload(
            &source,
            &scratch.path().join("conflict"),
            vec![ExternalRepositoryHintInput {
                id: 1,
                repository: "org/repo-a".into(),
                commit_sha: commit_a.into(),
            }],
            explicit,
            Some("weights/shared/"),
        )
        .unwrap_err()
        .to_string();
        assert!(conflict_err.contains("relocate_prefix"), "{conflict_err}");

        // Two-step chained relocation with dynamic id=0 assigns hint IDs 1 and 2,
        // and a third step matching repo-a reuses hint ID 1 while keeping flare.manifest identical.
        let step1 = scratch.path().join("step1");
        relocate_payload(
            &source,
            &step1,
            vec![ExternalRepositoryHintInput {
                id: 0,
                repository: "org/repo-a".into(),
                commit_sha: commit_a.into(),
            }],
            std::collections::BTreeMap::new(),
            Some("weights/shared/"),
        )
        .unwrap();

        let step2 = scratch.path().join("step2");
        relocate_payload(
            &step1,
            &step2,
            vec![ExternalRepositoryHintInput {
                id: 0,
                repository: "org/repo-b".into(),
                commit_sha: commit_b.into(),
            }],
            std::collections::BTreeMap::new(),
            Some("weights/shard-00/"),
        )
        .unwrap();

        let step3 = scratch.path().join("step3");
        relocate_payload(
            &step2,
            &step3,
            vec![ExternalRepositoryHintInput {
                id: 0,
                repository: "org/repo-a".into(),
                commit_sha: commit_a.into(),
            }],
            std::collections::BTreeMap::new(),
            Some("weights/shard-01/"),
        )
        .unwrap();

        let mut final_manifest = Vec::new();
        container::Container::open(&step3.join("model.safetensors"))
            .unwrap()
            .tensor(reader::MANIFEST)
            .unwrap()
            .copy_to(&mut final_manifest)
            .unwrap();
        assert_eq!(final_manifest, original_manifest);

        let metadata = reader::Metadata::open(&step3).unwrap();
        let hints: std::collections::BTreeMap<u32, (&str, &str)> = metadata
            .locations
            .external_repositories
            .iter()
            .map(|h| (h.id, (h.repository.as_str(), h.commit_sha.as_str())))
            .collect();
        assert_eq!(
            hints,
            std::collections::BTreeMap::from([
                (1, ("org/repo-a", commit_a)),
                (2, ("org/repo-b", commit_b)),
            ])
        );
        let loc_by_file: std::collections::BTreeMap<&str, u32> = metadata
            .locations
            .locations
            .iter()
            .map(|l| (l.file.as_str(), l.external_repository_id))
            .collect();
        assert_eq!(loc_by_file["weights/shared/group-000.safetensors"], 1);
        assert_eq!(loc_by_file["weights/shard-00/group-000.safetensors"], 2);
        assert_eq!(loc_by_file["weights/shard-01/group-000.safetensors"], 1);
        assert!(!step3.join("weights/shared/group-000.safetensors").exists());
        assert!(!step3.join("weights/shard-00/group-000.safetensors").exists());
        assert!(!step3.join("weights/shard-01/group-000.safetensors").exists());
    }

    #[test]
    fn converted_core_candidate_resolves_zero_tensor_parallel() {
        use helios_core::core::{
            PayloadId,
            container::{self, Source, Writer},
            protection::{self, EnvelopeBuilder, Selection, compress, sha256},
            reader,
            schema::{self, wire},
        };
        use prost::Message as _;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let scratch = tempfile::tempdir().unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = helios_core::runtime_core::Publisher {
            name: "Zero TP Convert Publisher".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let (graph_stored, graph_meta) = compress(b"graph-bytes").unwrap();
        let graph_id = PayloadId::of(&graph_stored);
        let graph_rel = "deployments/gb202-tp2/graphs.safetensors";
        let graph_path = scratch.path().join(graph_rel);
        std::fs::create_dir_all(graph_path.parent().unwrap()).unwrap();
        {
            let mut out = std::fs::File::create(&graph_path).unwrap();
            let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
            writer
                .add(
                    container::COMPANION_TENSOR,
                    graph_stored.len() as u64,
                    Source::Bytes(graph_stored.clone()),
                )
                .unwrap();
            writer.finish().unwrap();
        }
        let make_rank = |rank: u32| {
            wire::RankBody {
                rank,
                deployment_id: "gb202-tp2".into(),
                context: Some(Default::default()),
                allocations: vec![wire::Allocation {
                    name: format!("device-{rank}"),
                    nbytes: 4096,
                    alignment: 4096,
                    ..Default::default()
                }],
                resources: vec![wire::ExecutableResource {
                    resource_id: rank as u64 + 1,
                    kind: wire::ExecutableKind::Graph as i32,
                    stored: Some(wire::PayloadSlice {
                        payload_id: graph_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: graph_stored.len() as u64,
                    }),
                    decoded_nbytes: 11,
                    chunk_nbytes: schema::MAX_CHUNK as u32,
                    chunk_sha256: graph_meta.chunk_sha256.clone(),
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 0,
                    node_count: 1,
                    ..Default::default()
                }],
                payloads: vec![wire::PayloadDescriptor {
                    id: graph_id.as_bytes().to_vec(),
                    nbytes: graph_stored.len() as u64,
                }],
                ..Default::default()
            }
            .encode_to_vec()
        };
        let r0 = make_rank(0);
        let r1 = make_rank(1);
        let dep = wire::DeploymentBody {
            deployment_id: "gb202-tp2".into(),
            architecture: vec![12, 0],
            tensor_parallel: 0,
            contract: Some(Default::default()),
            ranks: vec![
                wire::RankCommitment {
                    rank: 0,
                    body_digest: sha256(&r0).to_vec(),
                },
                wire::RankCommitment {
                    rank: 1,
                    body_digest: sha256(&r1).to_vec(),
                },
            ],
            payloads: vec![wire::PayloadDescriptor {
                id: graph_id.as_bytes().to_vec(),
                nbytes: graph_stored.len() as u64,
            }],
            ..Default::default()
        }
        .encode_to_vec();
        let core = wire::CoreBody {
            format_version: schema::FORMAT_VERSION,
            core_id: vec![0x88; 32],
            model_identity: "owner/zero-tp-convert".into(),
            hardware_identity: "gb202".into(),
            frontend: Some(Default::default()),
            sampling_defaults: Some(Default::default()),
            publisher: Some(wire::PublisherMetadata {
                namespace: "local-development".into(),
                official_source: "local-development".into(),
                development: true,
                ..Default::default()
            }),
            deployments: vec![wire::DeploymentCommitment {
                deployment_id: "gb202-tp2".into(),
                body_digest: sha256(&dep).to_vec(),
            }],
            ..Default::default()
        }
        .encode_to_vec();
        let mut builder = EnvelopeBuilder::new(core, public_key, [0x88; 32]).unwrap();
        builder.deployment(0, dep).unwrap();
        builder.rank(0, 0, r0).unwrap();
        builder.rank(0, 1, r1).unwrap();
        let envelope = builder.sign(&key).unwrap();
        let locations = wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![wire::PayloadLocation {
                payload_id: graph_id.as_bytes().to_vec(),
                file: graph_rel.into(),
                tensor: container::COMPANION_TENSOR.into(),
                external_repository_id: 0,
            }],
            available_deployments: vec!["gb202-tp2".into()],
            external_repositories: vec![],
        }
        .encode_to_vec();
        let primary = scratch.path().join("model.safetensors");
        {
            let mut out = std::fs::File::create(&primary).unwrap();
            let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
            writer
                .add(reader::MANIFEST, envelope.len() as u64, Source::Bytes(envelope))
                .unwrap();
            writer
                .add(reader::LOCATIONS, locations.len() as u64, Source::Bytes(locations))
                .unwrap();
            writer.finish().unwrap();
        }
        let metadata = reader::Metadata::open(&primary).unwrap();
        let verified = protection::verify_metadata(
            &metadata,
            std::slice::from_ref(&publisher),
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let candidate = converted_core_candidate(&[verified], SystemTime::UNIX_EPOCH).unwrap();
        assert!(candidate.starts_with("gb202-tp2-"), "{candidate}");
    }

}
