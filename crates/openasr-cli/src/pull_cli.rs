use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, bail};
use openasr_core::{
    CatalogPullRequest, DEFAULT_MODEL_BOOTSTRAP_QUANT, DEFAULT_MODEL_ID, DownloadSourcePref,
    InstalledPack, LaunchPackRequest, LicenseClass, ModelCatalog, ModelInstallLicenseDecision,
    NativeExecutionServices, OpenAsrConfig, PullModelPackRequest, QuantPreference,
    ResolvedCatalogPull, host_quant_recommendation_profile,
    install_model_pack_from_path_with_execution_services, list_installed_packs, load_config,
    model_install_license_decision, openasr_home, resolve_catalog_pull_with_profile, resolve_chain,
    resolve_launch_pack,
};

use crate::PullCommandOptions;
use crate::consent::{self, CliExit, ExitCode, PullConsent};

pub(crate) fn requested_source(
    config: &OpenAsrConfig,
    source: Option<&str>,
) -> Result<DownloadSourcePref> {
    Ok(match source {
        Some(value) => DownloadSourcePref::parse_env_value(value)
            .ok_or_else(|| anyhow::anyhow!("Unsupported download source '{value}'"))?,
        None => config.effective_download_source(),
    })
}

pub(crate) fn pull(
    native_execution_services: &Arc<NativeExecutionServices>,
    options: PullCommandOptions<'_>,
) -> Result<()> {
    if options.from.is_none() && PullConsent::resolve(false, false).offline {
        return Err(CliExit::new(
            ExitCode::ModelNotInstalled,
            "OpenASR is offline. Use --from <local.oasr> to import a model without downloading it.",
        )
        .into());
    }
    let home = openasr_home()?;
    let config = load_config(&home)?;
    let catalog = crate::catalog_cli::load_operator_model_catalog(options.catalog_url, &home)?;
    let pull_request = CatalogPullRequest {
        reference: options.reference.to_string(),
        quant: options.quant.map(ToOwned::to_owned),
        size: options.size.map(ToOwned::to_owned),
    };
    // §1.2: with no quant pinned, default to this machine's device-recommended
    // quant (largest that fits ~75% of RAM); an explicit :quant / --quant wins.
    let device_profile = host_quant_recommendation_profile();
    let resolved =
        resolve_catalog_pull_with_profile(&catalog, &pull_request, Some(device_profile))?;
    if options.quant.is_none() && !options.reference.contains(':') {
        eprintln!(
            "Selected quant '{}' for this machine; override with <model>:<quant> (e.g. :q4_k or :fp16).",
            resolved.quant
        );
    }

    ensure_explicit_pull_license_acceptance(&resolved, options.accept_license)?;

    let source_pref = requested_source(&config, options.source)?;
    let source_chain = resolve_chain(&source_pref);

    let installed = install_without_selection(
        native_execution_services,
        &resolved,
        &home,
        &source_chain,
        options.from,
    )?;

    let status = install_status(&catalog, &installed.model_id, &installed.pull);
    eprintln!("{status}");
    println!(
        "{}\t{}\t{}\t{}",
        installed.pull,
        installed.size_bytes,
        installed.sha256,
        installed.path.display()
    );
    Ok(())
}

fn install_status(catalog: &ModelCatalog, model_id: &str, pull: &str) -> String {
    let pack_kind = match catalog_model_kind(catalog, model_id) {
        Some(openasr_core::CatalogModelKind::AsrModel) => "ASR model",
        Some(openasr_core::CatalogModelKind::TranslationModel) => "translation model",
        _ => "capability pack",
    };
    format!("Installed {pack_kind} {pull}; default ASR model was not changed.")
}

fn catalog_model_kind(
    catalog: &ModelCatalog,
    model_id: &str,
) -> Option<openasr_core::CatalogModelKind> {
    catalog
        .models
        .iter()
        .find(|model| model.id == model_id)
        .map(|model| model.kind)
}

fn ensure_explicit_pull_license_acceptance(
    resolved: &ResolvedCatalogPull,
    accepted: bool,
) -> Result<()> {
    match model_install_license_decision(&resolved.license_class, accepted) {
        ModelInstallLicenseDecision::Allowed => Ok(()),
        ModelInstallLicenseDecision::Unsupported => bail!(
            "Model '{}' has an unsupported license class and cannot be installed by this OpenASR version.",
            resolved.model_id
        ),
        ModelInstallLicenseDecision::ExplicitAcceptanceRequired
            if resolved.license_class == LicenseClass::Noncommercial =>
        {
            bail!(
                "Model '{}' is licensed for non-commercial use only ({}).\nReview {} and rerun with --accept-license.",
                resolved.model_id,
                resolved.license,
                resolved.license_url,
            )
        }
        ModelInstallLicenseDecision::ExplicitAcceptanceRequired => bail!(
            "Model '{}' requires vendor license acceptance before installation.\nOpen vendor site: {}\nThen rerun with --accept-license.",
            resolved.model_id,
            resolved.license_url,
        ),
    }
}

/// Automatic CLI convenience pulls must never stand in for accepting a
/// restricted license. Returns a user-facing route to the explicit pull flow.
pub(crate) fn automatic_pull_license_refusal(resolved: &ResolvedCatalogPull) -> Option<String> {
    match model_install_license_decision(&resolved.license_class, false) {
        ModelInstallLicenseDecision::Allowed => None,
        ModelInstallLicenseDecision::ExplicitAcceptanceRequired
            if resolved.license_class == LicenseClass::Noncommercial =>
        {
            Some(format!(
                "Model '{}' is licensed for non-commercial use only ({}) and cannot be downloaded automatically.\nReview {} then run: openasr pull {} --accept-license",
                resolved.model_id, resolved.license, resolved.license_url, resolved.pull
            ))
        }
        ModelInstallLicenseDecision::ExplicitAcceptanceRequired => Some(format!(
            "Model '{}' requires accepting a vendor license and cannot be downloaded automatically.\nReview {} then run: openasr pull {} --accept-license",
            resolved.model_id, resolved.license_url, resolved.pull
        )),
        ModelInstallLicenseDecision::Unsupported => Some(format!(
            "Model '{}' has an unsupported license class and cannot be downloaded automatically.",
            resolved.model_id
        )),
    }
}

pub(crate) fn list_installed(json: bool, services: &Arc<NativeExecutionServices>) -> Result<()> {
    let home = openasr_home()?;
    let packs = list_installed_packs(&home)?;
    if json {
        // Inventory remains available for legacy installs and offline hosts.
        // Enrich only exact public bytes from a verified local catalog.
        let mut rows = serde_json::to_value(&packs)?;
        if !packs.is_empty() {
            let catalog =
                crate::catalog_cli::load_cli_model_catalog_for_run(&home, true).and_then(|local| {
                    match local {
                        Some(catalog) => Ok(catalog),
                        None => Ok(openasr_core::load_embedded_signed_catalog(&home)?),
                    }
                });
            if let Ok(catalog) = catalog {
                for (i, pack) in packs.iter().enumerate() {
                    if let Some(model) = catalog
                        .models
                        .iter()
                        .find(|m| m.public && m.installed_variant(pack).is_some())
                    {
                        rows[i]["kind"] = serde_json::to_value(model.kind)?;
                        rows[i]["languages"] = serde_json::to_value(&model.languages)?;
                    }
                }
            }
        }
        println!("{rows}");
        return Ok(());
    }
    if packs.is_empty() {
        println!("No models installed.");
        crate::recommend_cli::show_first_choice(services);
        return Ok(());
    }
    for pack in packs {
        println!(
            "{}\t{}\t{}\t{}",
            pack.pull,
            pack.size_bytes,
            pack.sha256,
            pack.path.display()
        );
    }
    Ok(())
}

pub(crate) fn remove_installed(
    native_execution_services: &Arc<NativeExecutionServices>,
    id: &str,
) -> Result<()> {
    let home = openasr_home()?;
    let (removed, _) = openasr_core::default_selection::uninstall(
        &home,
        id,
        None,
        Some(native_execution_services.as_ref()),
    )?;
    match removed {
        Some(pack) => {
            println!("Removed {}", pack.pull);
            Ok(())
        }
        None => bail!("Model pack is not installed: {id}"),
    }
}

/// Ensures an ASR model pack is installed for `model` (the resolved default when
/// `None`), pulling it with a visible, confirmed download when it is missing.
///
/// This is a CLI-only affordance and must never be called from the server. A
/// pull only happens here, gated on `--offline`, an interactive terminal, or an
/// explicit `--yes`. Restricted-license models are refused and routed to the
/// explicit `openasr pull --accept-license` path so download consent cannot
/// become license acceptance. When the model is already installed this answers
/// from on-disk packs with no network access.
fn resolve_persisted_default(
    home: &Path,
) -> Result<openasr_core::default_selection::DefaultModelResolution> {
    Ok(openasr_core::default_selection::resolve_with_catalog(
        home, None,
    )?)
}

pub(crate) fn ensure_asr_model_installed(
    native_execution_services: &Arc<NativeExecutionServices>,
    model: Option<&str>,
    config: &OpenAsrConfig,
    consent: &PullConsent,
    requirements: openasr_core::RecordingRequirements,
    anonymous: bool,
    json: bool,
) -> Result<()> {
    let home = openasr_home()?;
    let model_ref = match model {
        Some(model_ref) => model_ref.to_string(),
        None => match resolve_persisted_default(&home)? {
            openasr_core::default_selection::DefaultModelResolution::Installed(_) => return Ok(()),
            openasr_core::default_selection::DefaultModelResolution::NotInstalled(model_ref) => {
                return Err(CliExit::new(
                    ExitCode::ModelNotInstalled,
                    format!("Model '{model_ref}' is not installed.\nRun: openasr pull {model_ref}"),
                )
                .into());
            }
            openasr_core::default_selection::DefaultModelResolution::Unset => {
                DEFAULT_MODEL_ID.to_string()
            }
        },
    };
    let packs = list_installed_packs(&home)?;

    // Fast path: installed under its canonical id, answerable with zero network.
    let local_probe = LaunchPackRequest {
        model_ref: &model_ref,
        preference: &QuantPreference::Auto,
        catalog: None,
        host_profile: host_quant_recommendation_profile(),
    };
    if resolve_launch_pack(&packs, &local_probe).is_ok() {
        return Ok(());
    }

    // Model aliases live in the signed catalog. An installed pack must work
    // offline and without a TTY. An unavailable remote cache is a miss here;
    // only the consented download path below may contact its origin.
    if !packs.is_empty()
        && let Ok(catalog) = crate::catalog_cli::load_cli_model_catalog_for_run(&home, true)
            .and_then(|local| crate::native_segment_cli::native_catalog_or_embedded(local, &home))
        && resolve_launch_pack(
            &packs,
            &LaunchPackRequest {
                catalog: Some(&catalog),
                ..local_probe
            },
        )
        .is_ok()
    {
        return Ok(());
    }

    let preview = preview_only(consent);
    let unavailable = |error: anyhow::Error| {
        CliExit::new(
            ExitCode::ModelNotInstalled,
            format!(
                "Model '{model_ref}' is not installed{}: {error}\nRun: openasr pull {model_ref}",
                if consent.offline {
                    " and OpenASR is offline"
                } else {
                    ""
                }
            ),
        )
    };
    let catalog = recording_catalog(&home, preview).map_err(unavailable)?;
    if resolve_launch_pack(
        &packs,
        &LaunchPackRequest {
            catalog: Some(&catalog),
            ..local_probe
        },
    )
    .is_ok()
    {
        return Ok(());
    }
    let resolved = resolve_catalog_pull_with_profile(
        &catalog,
        &CatalogPullRequest {
            reference: model_ref.clone(),
            quant: (model_ref == DEFAULT_MODEL_ID)
                .then(|| DEFAULT_MODEL_BOOTSTRAP_QUANT.to_string()),
            size: None,
        },
        Some(local_probe.host_profile),
    )
    .map_err(|error| unavailable(error.into()))?;
    let asr = catalog
        .models
        .iter()
        .find(|m| m.id == resolved.model_id && m.kind == openasr_core::CatalogModelKind::AsrModel)
        .context("The selected pack is not a transcription model")?;
    let missing = requirements.missing_for_recording(None, Some(asr), anonymous)?;
    if !preview && !consent.assume_yes && model.is_none() && packs.is_empty() {
        crate::recommend_cli::show_bootstrap_cost(native_execution_services, &catalog, &resolved);
    }
    download_plan(
        native_execution_services,
        &home,
        config,
        consent,
        &catalog,
        Some(resolved),
        missing,
        requirements.segmenter,
        json,
    )
}

fn preview_only(consent: &PullConsent) -> bool {
    consent.offline || (!consent.assume_yes && !consent::is_interactive())
}

fn recording_catalog(home: &Path, preview: bool) -> Result<ModelCatalog> {
    if !preview {
        // Downloads must use the current operator catalog, never a stale
        // embedded offline fallback below the accepted epoch.
        return crate::catalog_cli::load_operator_model_catalog(None, home);
    }
    crate::native_segment_cli::native_catalog_or_embedded(
        crate::catalog_cli::load_cli_model_catalog_for_run(home, true)?,
        home,
    )
}

pub(crate) fn ensure_recording_packs(
    services: &Arc<NativeExecutionServices>,
    backend: openasr_core::BackendKind,
    path: Option<&Path>,
    requirements: openasr_core::RecordingRequirements,
    anonymous: bool,
    consent: &PullConsent,
    json: bool,
) -> Result<()> {
    if backend != openasr_core::BackendKind::Native {
        return crate::native_segment_cli::ensure_diarization_supported(
            backend,
            path,
            &requirements,
            anonymous,
        );
    }
    let missing = requirements.missing_for_recording(path, None, anonymous)?;
    if missing.is_empty() {
        return Ok(());
    }
    let home = openasr_home()?;
    let catalog = recording_catalog(&home, preview_only(consent)).map_err(|error| {
        CliExit::new(
            ExitCode::ModelNotInstalled,
            format!("Missing recording capabilities: {missing:?} (catalog unavailable: {error})"),
        )
    })?;
    download_plan(
        services,
        &home,
        &load_config(&home)?,
        consent,
        &catalog,
        None,
        missing,
        requirements.segmenter,
        json,
    )?;
    crate::native_segment_cli::ensure_diarization_supported(backend, path, &requirements, anonymous)
}

fn download_plan(
    services: &Arc<NativeExecutionServices>,
    home: &Path,
    config: &OpenAsrConfig,
    consent: &PullConsent,
    catalog: &ModelCatalog,
    primary: Option<ResolvedCatalogPull>,
    missing: Vec<openasr_core::CatalogCapabilityRole>,
    segmenter: openasr_core::config::VoiceIdSegmenterPreference,
    json: bool,
) -> Result<()> {
    if missing.contains(&openasr_core::CatalogCapabilityRole::ForcedAligner)
        && let Some(path) =
            std::env::var_os("OPENASR_FORCED_ALIGNER_PACK").filter(|v| !v.is_empty())
    {
        bail!(
            "OPENASR_FORCED_ALIGNER_PACK points to a missing or incompatible forced-alignment pack: {}\nReplace it with a current pack, or unset OPENASR_FORCED_ALIGNER_PACK and run: openasr pull qwen3-forced-aligner-0.6b",
            Path::new(&path).display()
        );
    }
    let title = primary.as_ref().map_or_else(
        || "Missing recording capabilities".to_owned(),
        |pack| format!("Model '{}' is not installed", pack.pull),
    );
    let mut plan: Vec<_> = primary.into_iter().collect();
    for role in missing {
        if role == openasr_core::CatalogCapabilityRole::SpeakerSegmenter
            && segmenter == openasr_core::config::VoiceIdSegmenterPreference::Nemotron
        {
            // The default capability resolver intentionally picks the legacy
            // segmenter. Never download that in response to a Nemotron request.
            const ID: &str = "nemotron-3-diarization";
            let model = catalog
                .models
                .iter()
                .find(|m| {
                    m.id == ID
                        && m.kind == openasr_core::CatalogModelKind::CapabilityPack
                        && m.capability.as_ref().is_some_and(|c| c.role == role)
                })
                .ok_or_else(|| {
                    CliExit::new(
                        ExitCode::ModelNotInstalled,
                        format!("{title}: {ID} is unavailable in this catalog"),
                    )
                })?;
            let resolved = resolve_catalog_pull_with_profile(
                catalog,
                &CatalogPullRequest {
                    reference: model.id.clone(),
                    quant: None,
                    size: None,
                },
                None,
            )?;
            if resolved.model_id != model.id || resolved.quant != model.recommended_quant {
                bail!("Inconsistent catalog selection for {ID}");
            }
            plan.push(resolved);
            continue;
        }
        plan.push(catalog.resolve_recording_pack(role).map_err(|error| {
            CliExit::new(ExitCode::ModelNotInstalled, format!("{title}: {error}"))
        })?);
    }
    let total = plan
        .iter()
        .try_fold(0u64, |bytes, pack| bytes.checked_add(pack.size_bytes))
        .context("Download size overflow")?;
    let refusal = plan.iter().find_map(automatic_pull_license_refusal);
    let summary = plan
        .iter()
        .map(|pack| {
            format!(
                "openasr pull {} ({} bytes, {})",
                pack.pull, pack.size_bytes, pack.license
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let disclosure = format!(
        "{title}. Download {} pack(s), {:.1} MB total:\n{summary}",
        plan.len(),
        total as f64 / 1_000_000.0
    );
    if preview_only(consent) || refusal.is_some() {
        if json {
            let packs: Vec<_> = plan.iter().map(|pack| serde_json::json!({
                "pull": pack.pull, "size_bytes": pack.size_bytes, "license": pack.license,
                "license_url": pack.license_url,
                "requires_license_acceptance": matches!(model_install_license_decision(&pack.license_class,false), ModelInstallLicenseDecision::ExplicitAcceptanceRequired),
                "automatic_download_allowed": automatic_pull_license_refusal(pack).is_none(),
            })).collect();
            eprintln!(
                "{}",
                serde_json::json!({"status": "missing_packs", "offline":consent.offline, "download_bytes":total,"packs":packs})
            );
        }
        let reason = refusal.as_deref().unwrap_or(if consent.offline {
            "OpenASR is offline"
        } else {
            "Download approval required"
        });
        return Err(CliExit::new(
            ExitCode::ModelNotInstalled,
            format!("{reason}. {disclosure}"),
        )
        .into());
    }
    // Check the entire set before starting the first transfer. A broken
    // override is not repaired by silently reinstalling an existing pack.
    let installed = list_installed_packs(home)?;
    for pack in &plan {
        if openasr_core::resolve_installed_pack_reference_with_catalog(
            &installed, catalog, &pack.pull,
        )?
        .is_some()
        {
            bail!(
                "{} is installed but unavailable. Check local pack overrides before retrying.",
                pack.pull
            );
        }
    }
    let sources = resolve_chain(&config.effective_download_source());
    let names = sources
        .iter()
        .map(|source| source.as_env_value())
        .collect::<Vec<_>>()
        .join(", ");
    eprintln!("{disclosure}\nDownload sources ({names}) can see your IP. Audio stays local.");
    if !consent.assume_yes && !consent::confirm("Download these packs now?") {
        return Err(CliExit::new(
            ExitCode::ModelNotInstalled,
            "Declined. No packs downloaded.",
        )
        .into());
    }
    for pack in &plan {
        install_without_selection(services, pack, home, &sources, None).with_context(|| {
            CliExit::new(
                ExitCode::DownloadFailed,
                format!("Download failed for {}", pack.pull),
            )
        })?;
    }
    Ok(())
}

// Consent and explicit pulls use the same installer. Neither changes the
// persisted default, including when the source is a local file.
fn install_without_selection(
    services: &NativeExecutionServices,
    resolved: &ResolvedCatalogPull,
    home: &Path,
    sources: &[openasr_core::DownloadSource],
    from: Option<&Path>,
) -> Result<InstalledPack> {
    let mut reporter = crate::progress::PullReporter::new(&resolved.pull);
    let progress = |event| reporter.on(event);
    Ok(match from {
        Some(path) => install_model_pack_from_path_with_execution_services(
            resolved,
            path,
            home,
            Some(services),
            progress,
        )?,
        None => PullModelPackRequest::new(resolved, home)
            .execution_services(services)
            .sources(sources)
            .execute(progress)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog_model(id: &str, kind: openasr_core::CatalogModelKind) -> openasr_core::CatalogModel {
        openasr_core::CatalogModel {
            id: id.to_string(),
            kind,
            capability: (kind == openasr_core::CatalogModelKind::CapabilityPack).then(|| {
                openasr_core::CatalogCapability {
                    feature: openasr_core::CATALOG_FEATURE_SPEAKER_DIARIZATION.to_string(),
                    role: openasr_core::CatalogCapabilityRole::SpeakerEmbedder,
                }
            }),
            experimental: false,
            display_name: id.to_string(),
            family: id.to_string(),
            aliases: Vec::new(),
            pull_alias: None,
            size: "tiny".to_string(),
            languages: vec!["en".to_string()],
            language_mode: None,
            language_default: None,
            source_langs: Vec::new(),
            target_langs: Vec::new(),
            vendor: None,
            license: "MIT".to_string(),
            license_url: "https://example.invalid/license".to_string(),
            license_class: LicenseClass::Permissive,
            hf_repo: format!("OpenASR/{id}"),
            hf_revision: "0123456789abcdef0123456789abcdef01234567".to_string(),
            public: true,
            min_cli_version: "0.1.0".to_string(),
            min_core_version: None,
            recommended_quant: "q8_0".to_string(),
            pull_recommended: format!("{id}:q8"),
            sort_weight: 0,
            recommended: false,
            upstream_release_date: None,
            speaker_source: None,
            word_timestamp_source: None,
            emits_punctuation: None,
            prose: None,
            prose_locales: None,
            quants: Vec::new(),
        }
    }

    fn resolved_pull(license_class: LicenseClass) -> ResolvedCatalogPull {
        ResolvedCatalogPull {
            requested: "diarizen-large-s80-v2".to_string(),
            model_id: "diarizen-large-s80-v2".to_string(),
            catalog_family_id: "diarizen-segmentation".to_string(),
            display_name: "DiariZen Large-s80-md-v2".to_string(),
            quant: "fp16".to_string(),
            suffix: "fp16".to_string(),
            pull: "diarizen-large-s80-v2:fp16".to_string(),
            filename: "diarizen-large-s80-v2-fp16.oasr".to_string(),
            url: "https://example.invalid/diarizen.oasr".to_string(),
            mirrors: Vec::new(),
            hf_revision: "0123456789abcdef0123456789abcdef01234567".to_string(),
            sha256: "a".repeat(64),
            size_bytes: 123,
            license: "CC BY-NC 4.0".to_string(),
            license_url: "https://example.invalid/license".to_string(),
            license_class,
        }
    }

    #[test]
    fn persisted_default_resolution_keeps_unset_and_not_installed_distinct() {
        let home = tempfile::tempdir().expect("temporary OPENASR_HOME");

        assert_eq!(
            resolve_persisted_default(home.path()).expect("resolve unset default"),
            openasr_core::default_selection::DefaultModelResolution::Unset
        );

        openasr_core::save_config(
            home.path(),
            &OpenAsrConfig {
                default_model: Some("moonshine-tiny".to_string()),
                ..OpenAsrConfig::default()
            },
        )
        .expect("persist configured default fixture");
        assert_eq!(
            resolve_persisted_default(home.path()).expect("resolve missing default"),
            openasr_core::default_selection::DefaultModelResolution::NotInstalled(
                "moonshine-tiny".to_string()
            )
        );
        assert_eq!(
            openasr_core::load_config(home.path())
                .expect("reload configured default fixture")
                .default_model
                .as_deref(),
            Some("moonshine-tiny")
        );
    }

    #[test]
    fn consent_pull_local_install_seam_preserves_default_selection() {
        use sha2::Digest as _;

        let home = tempfile::tempdir().expect("temporary OPENASR_HOME");
        let pack_path = home.path().join("moonshine-tiny-q8_0.oasr");
        let spec = openasr_core::testing::TinyGgufFixtureSpec::moonshine_oasr_v1_runtime_ready(
            "moonshine-tiny",
        );
        openasr_core::testing::write_tiny_gguf_runtime_source(&pack_path, &spec)
            .expect("write real local OASR fixture");
        let bytes = std::fs::read(&pack_path).expect("read local OASR fixture");
        let mut resolved = resolved_pull(LicenseClass::Permissive);
        resolved.requested = "moonshine-tiny:q8".to_string();
        resolved.model_id = "moonshine-tiny".to_string();
        resolved.catalog_family_id = "moonshine".to_string();
        resolved.display_name = "Moonshine Tiny".to_string();
        resolved.quant = "q8_0".to_string();
        resolved.suffix = "q8".to_string();
        resolved.pull = "moonshine-tiny:q8".to_string();
        resolved.filename = "moonshine-tiny-q8_0.oasr".to_string();
        resolved.sha256 = hex::encode(sha2::Sha256::digest(&bytes));
        resolved.size_bytes = bytes.len() as u64;
        let services = NativeExecutionServices::for_local_process()
            .expect("construct local execution services");
        let seeded = install_model_pack_from_path_with_execution_services(
            &resolved,
            &pack_path,
            home.path(),
            Some(&services),
            |_| {},
        )
        .expect("install and verify real OASR fixture");
        openasr_core::save_default_model_selection(
            home.path(),
            seeded.model_id.clone(),
            QuantPreference::pinned(&seeded.quant),
        )
        .expect("write explicit default config fixture");
        openasr_core::persist_default_pack_pointer(home.path(), &seeded)
            .expect("write valid default pointer fixture");
        let config_before = std::fs::read(home.path().join("config.json"))
            .expect("read configured default before consent seam");
        let pointer_before = std::fs::read(home.path().join("default.json"))
            .expect("read default pointer before consent seam");

        let installed =
            install_without_selection(&services, &resolved, home.path(), &[], Some(&pack_path))
                .expect("local consent installer must verify and install");
        assert_eq!(installed.model_id, "moonshine-tiny");
        assert_eq!(
            std::fs::read(home.path().join("config.json"))
                .expect("read configured default after consent seam"),
            config_before,
            "consent pull installation seam must not rewrite config default selection"
        );
        assert_eq!(
            std::fs::read(home.path().join("default.json"))
                .expect("read default pointer after consent seam"),
            pointer_before,
            "consent pull installation seam must not rewrite default pointer"
        );
    }

    #[test]
    fn pull_cli_is_selection_writer_free() {
        let source = include_str!("pull_cli.rs");
        let source = source
            .split("#[cfg(test)]")
            .next()
            .expect("pull_cli.rs must contain a test module boundary");
        for forbidden in [
            concat!("default_selection", "::", "persist"),
            concat!("default_selection", "::", "clear"),
            concat!("save_default_", "model_selection"),
            concat!("persist_default_", "pack_pointer"),
            concat!("save_config", "_document"),
            concat!("save", "_config"),
        ] {
            assert!(
                !source.contains(forbidden),
                "pull_cli.rs must not call selection writer {forbidden}"
            );
        }
    }

    #[test]
    fn restricted_pull_requires_explicit_acceptance_even_for_local_import() {
        let mut resolved = resolved_pull(LicenseClass::Noncommercial);
        let download_error = ensure_explicit_pull_license_acceptance(&resolved, false)
            .expect_err("download needs explicit license confirmation");
        assert!(
            download_error
                .to_string()
                .contains("non-commercial use only")
        );

        let import_error = ensure_explicit_pull_license_acceptance(&resolved, false)
            .expect_err("local import still needs explicit license confirmation");
        assert!(import_error.to_string().contains("--accept-license"));
        ensure_explicit_pull_license_acceptance(&resolved, true)
            .expect("explicit confirmation permits the pull");

        resolved.license_class = LicenseClass::Gated;
        ensure_explicit_pull_license_acceptance(&resolved, false)
            .expect_err("a local gated pack is not proof of license acceptance");
        ensure_explicit_pull_license_acceptance(&resolved, true)
            .expect("explicit confirmation permits a gated local pack");
    }

    #[test]
    fn automatic_pull_refuses_every_restricted_license_class() {
        let noncommercial =
            automatic_pull_license_refusal(&resolved_pull(LicenseClass::Noncommercial))
                .expect("noncommercial auto-pull refusal");
        assert!(noncommercial.contains("non-commercial use only"));
        assert!(noncommercial.contains("--accept-license"));

        assert!(automatic_pull_license_refusal(&resolved_pull(LicenseClass::Gated)).is_some());
        assert!(automatic_pull_license_refusal(&resolved_pull(LicenseClass::Unknown)).is_some());
        assert!(automatic_pull_license_refusal(&resolved_pull(LicenseClass::Permissive)).is_none());
    }

    #[test]
    fn asr_install_status_reports_that_default_was_not_changed() {
        let catalog = ModelCatalog {
            schema_version: 1,
            generated_at: "2026-06-11T00:00:00Z".to_string(),
            catalog_url: "fixture".to_string(),
            backends: Vec::new(),
            execution_approvals: None,
            language_labels: std::collections::BTreeMap::new(),
            models: vec![catalog_model(
                "moonshine-tiny",
                openasr_core::CatalogModelKind::AsrModel,
            )],
        };

        assert_eq!(
            install_status(&catalog, "moonshine-tiny", "moonshine-tiny:q8"),
            "Installed ASR model moonshine-tiny:q8; default ASR model was not changed."
        );
    }

    #[test]
    fn install_status_names_catalog_kind() {
        let catalog = ModelCatalog {
            schema_version: 1,
            generated_at: "2026-06-11T00:00:00Z".to_string(),
            catalog_url: "fixture".to_string(),
            backends: Vec::new(),
            execution_approvals: None,
            language_labels: std::collections::BTreeMap::new(),
            models: vec![
                catalog_model(
                    "redimnet2-b6-cn",
                    openasr_core::CatalogModelKind::CapabilityPack,
                ),
                catalog_model(
                    "translator-test",
                    openasr_core::CatalogModelKind::TranslationModel,
                ),
            ],
        };

        assert_eq!(
            install_status(&catalog, "redimnet2-b6-cn", "redimnet2-b6-cn:fp16"),
            "Installed capability pack redimnet2-b6-cn:fp16; default ASR model was not changed."
        );
        assert_eq!(
            install_status(&catalog, "translator-test", "translator-test:q4km"),
            "Installed translation model translator-test:q4km; default ASR model was not changed."
        );
    }
}
