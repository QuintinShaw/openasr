// The Desktop already starts a disposable CLI process. Give standalone
// commands the same boundary before loading even a discovery-only driver.
#[cfg(windows)]
fn isolated_provider_command(as_json: bool) -> Result<()> {
    crate::windows_job::contain_children()?;
    let status = std::process::Command::new(std::env::current_exe()?)
        .args(std::env::args_os().skip(1))
        .env("OPENASR_BACKEND_WORKER", "1")
        .status()?;
    if !status.success() {
        if status.code().is_none_or(|code| code < 0) && as_json {
            println!(
                "{}",
                json!({"event":"failed","schema_version":1,"class":"unsupported_device","code":"driver_aborted","message":"GPU driver process aborted"})
            );
        }
        std::process::exit(1);
    }
    Ok(())
}

// Stop a wedged driver even during initial discovery. Downloads reset the
// deadline on progress. Only local verification needs room for a GPU check
// (90s), four CPU passes (90s each) and cleanup (30s).
const VERIFY_TIMEOUT: Duration = Duration::from_secs(480);
const PREPARE_TIMEOUT: Duration = Duration::from_secs(240);

fn driver_watchdog(machine: bool, preparing: bool) -> std::sync::mpsc::SyncSender<Duration> {
    let (pulse, rx) = std::sync::mpsc::sync_channel(1);
    let mut timeout = if preparing {
        PREPARE_TIMEOUT
    } else {
        Duration::from_secs(60)
    };
    std::thread::spawn(move || {
        loop {
            match rx.recv_timeout(timeout) {
                Ok(next) => timeout = next,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if machine {
                        println!(
                            "{}",
                            json!({"event":"failed","schema_version":1,"class":"unsupported_device","code":"driver_timeout","message":"GPU operation timed out"})
                        );
                    }
                    eprintln!("GPU operation timed out.");
                    std::process::exit(1);
                }
            }
        }
    });
    pulse
}
use std::time::Duration;

use anyhow::{Context, Result};
use openasr_core::{
    CatalogBackendVendor, PullProgress, activate_installed_backend_pack_auto,
    backend_plugin_status, clear_backend_qualification, deactivate_backend_pack,
    describe_backend_provider, gc_backend_store, import_backend_provider_from_local_path,
    install_and_activate_backend_pack, install_and_activate_backend_provider,
    install_backend_pack_from_catalog, installed_backend_protected_bytes,
    list_installed_backend_packs, load_model_catalog, openasr_home,
    prepare_backend_pack_for_qualification, prepare_backend_provider_for_live_device,
    resolve_catalog_backend_pull, sha256_file, uninstall_backend_library_vendor,
};
use serde_json::json;

use crate::{
    catalog_cli::load_cli_model_catalog,
    cli_args::{BackendCommand, BackendPluginCommand},
};

// Public CLI keeps machine-only qualification, raw target IDs and catalog
// overrides out of the install workflow. Both clients resolve the same plan.
pub(crate) fn provider_command(
    command: BackendCommand,
    as_json: bool,
    offline: bool,
) -> Result<()> {
    let offline = crate::consent::PullConsent::resolve(false, offline).offline;
    #[cfg(windows)]
    if matches!(
        command,
        BackendCommand::Status | BackendCommand::Plan { .. } | BackendCommand::Install { .. }
    ) && std::env::var_os("OPENASR_BACKEND_WORKER").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        return isolated_provider_command(as_json);
    }
    let result = run_provider(command, offline, as_json);
    match result {
        Ok((record, summary)) => {
            if as_json {
                println!("{record}");
            } else {
                println!("{summary}");
            }
            Ok(())
        }
        Err(error) => {
            if as_json {
                let record = match error.downcast_ref::<openasr_core::BackendActivationError>() {
                    Some(failure) => provider_failure_record(failure),
                    None => {
                        json!({"event":"failed", "schema_version":1, "message":error.to_string()})
                    }
                };
                println!("{record}");
            }
            Err(error)
        }
    }
}

fn run_provider(
    command: BackendCommand,
    offline: bool,
    as_json: bool,
) -> Result<(serde_json::Value, String)> {
    let home = openasr_home().context("Could not resolve OpenASR home")?;
    if matches!(command, BackendCommand::Status) {
        let _guard = driver_watchdog(as_json, false);
        let status = backend_plugin_status(&home)?.with_recommendations();
        let saved = status
            .activated
            .as_ref()
            .map_or("none", |pack| pack.backend_id.as_str());
        let summary = format!(
            "Plugin host: {}\nSaved CLI selection: {saved}",
            status.host_mode
        );
        return Ok((serde_json::to_value(status)?, summary));
    }
    anyhow::ensure!(
        cfg!(all(windows, target_arch = "x86_64"))
            && openasr_core::ggml_runtime::backend_plugin_host_available(),
        openasr_core::BackendActivationError::UnsupportedDevice(
            "Optional plugins require the Windows x64 dynamic host. Run 'openasr doctor' for this build's devices.".into()
        )
    );
    if matches!(command, BackendCommand::Disable) {
        deactivate_backend_pack(&home)?;
        return Ok((
            json!({"schema_version":1, "event":"disabled"}),
            "Cleared the CLI selection. Installed files are unchanged.".into(),
        ));
    }

    crate::prepare_cli_user_data(false)?;
    let pulse = driver_watchdog(as_json, matches!(command, BackendCommand::Install { .. }));
    let refresh = matches!(command, BackendCommand::Plan { refresh: true, .. });
    anyhow::ensure!(
        !(refresh && offline),
        "Offline mode prevents refreshing the signed catalog."
    );
    let catalog = crate::catalog_cli::backend_catalog(&home, refresh)?;
    let provider = match &command {
        BackendCommand::Plan { provider, .. } | BackendCommand::Install { provider, .. } => {
            provider
        }
        _ => unreachable!(),
    };
    let vendor = provider_vendor(provider);
    let BackendCommand::Install {
        plan_id,
        enable,
        allow_local_verification,
        ..
    } = command
    else {
        let info = describe_backend_provider(&catalog, vendor, &home)?;
        let label = match info.readiness {
            openasr_core::ProviderReadiness::Blocked => "Unavailable",
            openasr_core::ProviderReadiness::Ready => "Eligible",
            openasr_core::ProviderReadiness::DiscoveryRequired => {
                "Requires a runtime download to identify the device"
            }
            openasr_core::ProviderReadiness::VerificationRequired => {
                "Requires local device verification"
            }
        };
        let trial = if info.local_trial_allowed {
            " --allow-local-verification"
        } else {
            ""
        };
        let summary = if let Some(id) = &info.plan_id {
            format!(
                "{provider}: {label}\nTarget: {}\nMissing: {} bytes (plugin {}, runtime {}). Retries can use additional data.\nInstall after review: openasr backend install {provider} --plan-id {id}{trial}\nAppend --enable to select this plugin for subsequent CLI processes.",
                info.device_target
                    .as_deref()
                    .unwrap_or("pending verification"),
                info.required_download_size_bytes,
                info.required_plugin_download_size_bytes,
                info.required_vendor_download_size_bytes
            )
        } else {
            format!(
                "{provider}: {label} ({}). No files requested. Check 'openasr doctor' or keep the current backend.",
                info.blocked_reason.as_deref().unwrap_or("no eligible plan")
            )
        };
        return Ok((serde_json::to_value(info)?, summary));
    };
    if offline {
        let info = describe_backend_provider(&catalog, vendor, &home)?;
        check_cached_plan(&info, &plan_id)?;
    }
    let progress = |event| {
        let _ = pulse.try_send(PREPARE_TIMEOUT);
        if !as_json {
            match event {
                PullProgress::DownloadStarted { bytes_total, .. } => {
                    eprintln!("Downloading {bytes_total} bytes…")
                }
                PullProgress::Installed { .. } => eprintln!("Verified the downloaded file."),
                _ => {}
            }
        }
    };
    if allow_local_verification {
        let mut measurements = None;
        let prepared = openasr_core::verify_local_provider(
            &catalog,
            vendor,
            &home,
            &plan_id,
            progress,
            || {
                // Do not drop the phase change behind a queued download pulse.
                let _ = pulse.send(VERIFY_TIMEOUT);
                if !as_json {
                    eprintln!("Checking the GPU offline with an installed model…");
                }
            },
            |report| {
                let _ = pulse.send(PREPARE_TIMEOUT);
                measurements = Some(local_check_summary(report));
            },
        )?;
        let (mut record, summary) = if enable {
            let active =
                activate_installed_backend_pack_auto(&catalog, &prepared.backend_id, &home)?;
            (
                terminal_record("activated", serde_json::to_value(&active)?),
                format!("Verified and selected {}.", active.backend_id),
            )
        } else {
            (
                terminal_record("prepared", serde_json::to_value(&prepared)?),
                format!(
                    "Verified {}. The current selection is unchanged.",
                    prepared.backend_id
                ),
            )
        };
        if let Some(metrics) = measurements {
            record["local_check"] = metrics;
        }
        return Ok((record, summary));
    }
    if enable {
        let pack = openasr_core::install_and_activate_confirmed_backend_provider(
            &catalog, vendor, &home, &plan_id, progress,
        )?;
        let summary = format!(
            "Selected {} for subsequent CLI processes. Run 'openasr doctor' to verify.",
            pack.backend_id
        );
        Ok((
            terminal_record("activated", serde_json::to_value(pack)?),
            summary,
        ))
    } else {
        let pack = openasr_core::prepare_confirmed_backend_provider(
            &catalog, vendor, &home, &plan_id, progress,
        )?;
        let summary = format!(
            "Installed {}. The current selection is unchanged.",
            pack.backend_id
        );
        Ok((
            terminal_record("prepared", serde_json::to_value(pack)?),
            summary,
        ))
    }
}

fn check_cached_plan(info: &openasr_core::BackendProviderDescription, plan_id: &str) -> Result<()> {
    if info.readiness == openasr_core::ProviderReadiness::Blocked
        || info.plan_id.as_deref() != Some(plan_id)
    {
        return Err(openasr_core::BackendActivationError::PlanChanged.into());
    }
    anyhow::ensure!(
        info.required_download_size_bytes == 0,
        "Offline mode prevents the required download of {} bytes.",
        info.required_download_size_bytes
    );
    Ok(())
}

pub(crate) fn backend_plugin_command(command: BackendPluginCommand) -> Result<()> {
    let home = openasr_home().context("Could not resolve OpenASR home")?;
    let offline = crate::consent::PullConsent::resolve(false, false).offline;
    // The sidecar inherits the same offline policy as the public CLI. Only a
    // confirmed, complete plan can prove that preparation needs no transfer.
    if offline
        && matches!(
            command,
            BackendPluginCommand::PrepareProvider { plan_id: None, .. }
                | BackendPluginCommand::Install { .. }
                | BackendPluginCommand::InstallActivate { .. }
                | BackendPluginCommand::InstallActivateProvider { .. }
                | BackendPluginCommand::PrepareQualification { .. }
        )
    {
        anyhow::bail!("Offline mode requires a confirmed cached provider plan.");
    }
    let watchdog = match &command {
        BackendPluginCommand::Status { recommend: true }
        | BackendPluginCommand::DescribeProvider { .. } => Some(driver_watchdog(true, false)),
        BackendPluginCommand::Activate { .. }
        | BackendPluginCommand::PrepareProvider { .. }
        | BackendPluginCommand::InstallActivate { .. }
        | BackendPluginCommand::InstallActivateProvider { .. } => {
            #[cfg(windows)]
            crate::windows_job::contain_children()?;
            Some(driver_watchdog(true, true))
        }
        _ => None,
    };
    let print_progress = |event| {
        if let Some(pulse) = &watchdog {
            let _ = pulse.try_send(PREPARE_TIMEOUT);
        }
        self::print_progress(event);
    };
    match command {
        BackendPluginCommand::Status { recommend } => {
            let mut status = backend_plugin_status(&home)?;
            if recommend {
                status = status.with_recommendations();
            }
            println!("{}", serde_json::to_string(&status)?);
        }
        BackendPluginCommand::DescribeProvider { provider, preview } => {
            let catalog = load_backend_catalog(&home)?;
            let result = if preview && provider == "hip" {
                openasr_core::backend_distribution::preview_hip_provider(&catalog, &home)
            } else {
                describe_backend_provider(&catalog, provider_vendor(&provider), &home)
            };
            match result {
                Ok(description) => println!("{}", serde_json::to_string(&description)?),
                Err(error) => return provider_failure(error),
            }
        }
        BackendPluginCommand::PrepareProvider {
            provider,
            plan_id,
            allow_local_verification,
        } => {
            let catalog = load_backend_catalog(&home)?;
            let vendor = provider_vendor(&provider);
            if offline && let Some(id) = &plan_id {
                check_cached_plan(&describe_backend_provider(&catalog, vendor, &home)?, id)?;
            }
            let result = match plan_id {
                Some(id) if allow_local_verification => openasr_core::verify_local_provider(
                    &catalog,
                    vendor,
                    &home,
                    &id,
                    print_progress,
                    || {
                        if let Some(pulse) = &watchdog {
                            let _ = pulse.send(VERIFY_TIMEOUT);
                        }
                        println!(
                            "{}",
                            json!({"schema_version":1,"event":"local_verification_started"})
                        );
                    },
                    |_| {
                        if let Some(pulse) = &watchdog {
                            let _ = pulse.send(PREPARE_TIMEOUT);
                        }
                    },
                ),
                Some(id) => openasr_core::prepare_confirmed_backend_provider(
                    &catalog,
                    vendor,
                    &home,
                    &id,
                    print_progress,
                ),
                None => prepare_backend_provider_for_live_device(
                    &catalog,
                    vendor,
                    &home,
                    print_progress,
                ),
            };
            match result {
                Ok(prepared) => println!(
                    "{}",
                    terminal_record("prepared", serde_json::to_value(prepared)?)
                ),
                Err(error) => return provider_failure(error),
            }
        }
        BackendPluginCommand::Install { backend_id } => {
            let catalog = load_backend_catalog(&home)?;
            let requested = resolve_catalog_backend_pull(&catalog, &backend_id)?;
            let device_target = match (requested.vendor, requested.targets.as_slice()) {
                (_, [target]) => Some(target.clone()),
                (CatalogBackendVendor::Vulkan, []) => None,
                _ => anyhow::bail!(
                    "install-only requires one target-scoped pack or one generic Vulkan pack"
                ),
            };
            let installed =
                install_backend_pack_from_catalog(&catalog, &backend_id, &home, print_progress)?;
            let protected_bytes = installed_backend_protected_bytes(&requested, &home)?;
            println!(
                "{}",
                json!({
                    "schema_version": 1,
                    "event": "installed",
                    "backend_id": installed.backend_id,
                    "vendor": requested.vendor,
                    "version": installed.version,
                    "artifact_fingerprint": installed.artifact_fingerprint,
                    "host_abi_fingerprint": requested.host_abi.fingerprint,
                    "device_target": device_target,
                    "size_bytes": requested.files.iter().map(|file| file.size_bytes).sum::<u64>(),
                    "protected_bytes": protected_bytes,
                })
            );
        }
        BackendPluginCommand::Activate { backend_id } => {
            let catalog = load_backend_catalog(&home)?;
            let activated = activate_installed_backend_pack_auto(&catalog, &backend_id, &home)?;
            println!("{}", serde_json::to_string(&activated)?);
        }
        BackendPluginCommand::InstallActivate { backend_id } => {
            let catalog = load_backend_catalog(&home)?;
            let activated =
                install_and_activate_backend_pack(&catalog, &backend_id, &home, print_progress)?;
            println!("{}", serde_json::to_string(&activated)?);
        }
        BackendPluginCommand::InstallActivateProvider { provider } => {
            let catalog = load_backend_catalog(&home)?;
            let vendor = provider_vendor(&provider);
            match install_and_activate_backend_provider(&catalog, vendor, &home, print_progress) {
                Ok(activated) => println!(
                    "{}",
                    terminal_record("activated", serde_json::to_value(activated)?)
                ),
                Err(error) => return provider_failure(error),
            }
        }
        BackendPluginCommand::PrepareQualification {
            backend_id,
            device_target,
            scope,
        } => {
            let catalog = load_backend_catalog(&home)?;
            let (_, catalog_sha256) = sha256_file(home.join("catalog.json"))
                .context("Could not hash the verified cached qualification catalog")?;
            let prepared = prepare_backend_pack_for_qualification(
                &catalog,
                &backend_id,
                device_target.as_deref(),
                &catalog_sha256,
                &scope,
                &home,
                print_progress,
            )?;
            println!("{}", serde_json::to_string(&prepared)?);
        }
        BackendPluginCommand::ClearQualification { scope } => {
            clear_backend_qualification(&home, &scope)?;
            println!(
                "{}",
                json!({"schema_version": 1, "event": "qualification_cleared"})
            );
        }
        BackendPluginCommand::Deactivate => {
            deactivate_backend_pack(&home)?;
            println!("{}", json!({"schema_version": 1, "event": "deactivated"}));
        }
        BackendPluginCommand::Gc {
            keep_backend_ids,
            min_age_seconds,
        } => {
            let report = gc_backend_store(
                &home,
                keep_backend_ids,
                Some(Duration::from_secs(min_age_seconds)),
            )?;
            println!("{}", serde_json::to_string(&report)?);
        }
        BackendPluginCommand::List => {
            let packs = list_installed_backend_packs(&home)?;
            println!(
                "{}",
                json!({
                    "schema_version": 1,
                    "event": "listed",
                    "packs": packs.iter().map(|pack| json!({
                        "backend_id": pack.backend_id,
                        "vendor": pack.vendor,
                        "version": pack.version,
                        "artifact_fingerprint": pack.artifact_fingerprint,
                        "host_abi_fingerprint": pack.host_abi.fingerprint,
                        "size_bytes": pack.files.iter().map(|file| file.size_bytes).sum::<u64>(),
                    })).collect::<Vec<_>>(),
                })
            );
        }
        BackendPluginCommand::Uninstall { provider } => {
            let report = uninstall_backend_library_vendor(&home, provider_vendor(&provider))?;
            println!(
                "{}",
                json!({
                    "schema_version": 1,
                    "event": "uninstalled",
                    "provider": provider,
                    "removed_pack_directories": report.removed_pack_directories,
                    "reclaimed_bytes": report.reclaimed_bytes,
                })
            );
        }
        BackendPluginCommand::Import { provider, path } => {
            let catalog = load_backend_catalog(&home)?;
            match import_backend_provider_from_local_path(
                &catalog,
                provider_vendor(&provider),
                &path,
                &home,
                print_progress,
            ) {
                Ok(prepared) => println!(
                    "{}",
                    terminal_record("imported", serde_json::to_value(prepared)?)
                ),
                Err(error) => return provider_failure(error),
            }
        }
    }
    Ok(())
}

fn load_backend_catalog(home: &std::path::Path) -> Result<openasr_core::ModelCatalog> {
    if crate::consent::PullConsent::resolve(false, false).offline {
        return crate::catalog_cli::backend_catalog(home, false);
    }
    load_cli_model_catalog(home)?
        .map(Ok)
        .unwrap_or_else(|| load_model_catalog(None, home).map_err(Into::into))
}

fn provider_vendor(provider: &str) -> CatalogBackendVendor {
    match provider {
        "cuda" => CatalogBackendVendor::Cuda,
        "hip" => CatalogBackendVendor::Hip,
        "vulkan" => CatalogBackendVendor::Vulkan,
        _ => unreachable!("clap validates provider"),
    }
}

// Only share timings and memory usage. Device identifiers stay in the local receipt.
fn local_check_summary(report: &serde_json::Value) -> serde_json::Value {
    let metrics = |key: &str| {
        let m = &report[key];
        json!({"first_seconds": m["first_seconds"], "median_seconds": m["median_seconds"],
            "peak_rss_bytes":m["peak_rss_bytes"], "dedicated_commit_bytes":m["dedicated_commit_bytes"]})
    };
    json!({"model":report["model"], "audio_seconds":report["audio_seconds"],
        "cpu": metrics("cpu"), "gpu":metrics("accelerated"), "speedup":report["speedup"]})
}

fn terminal_record(event: &'static str, value: serde_json::Value) -> serde_json::Value {
    let mut object = value.as_object().cloned().unwrap_or_default();
    object.insert("schema_version".to_string(), json!(1));
    object.insert("event".to_string(), json!(event));
    serde_json::Value::Object(object)
}

fn provider_failure(error: openasr_core::BackendActivationError) -> Result<()> {
    println!("{}", provider_failure_record(&error));
    Err(anyhow::anyhow!("backend provider command failed"))
}

fn provider_failure_record(error: &openasr_core::BackendActivationError) -> serde_json::Value {
    // A provider can be rejected before probing hardware. A catalog entry
    // used to explain that refusal is not necessarily the user's device.
    let message = match error {
        openasr_core::BackendActivationError::NotActivated { .. } => {
            "The signed catalog has no approved acceleration pack for this request.".to_string()
        }
        _ => error.to_string(),
    };
    let mut record = json!({
        "schema_version": 1,
        "event": "failed",
        "class": error.machine_failure_class(),
        "code": error.machine_failure_code(),
        "message": message,
    });
    if error.machine_failure_class() == "unsupported_device" {
        record["status"] = json!("backend_unavailable");
    }
    record
}

fn print_progress(progress: PullProgress) {
    let mut value = match progress {
        PullProgress::UsingInstalled { .. } => json!({"event": "using_installed"}),
        PullProgress::DownloadStarted {
            bytes_total,
            resume_from,
        } => json!({
            "event": "download_started",
            "bytes_total": bytes_total,
            "resume_from": resume_from,
        }),
        PullProgress::Downloading {
            bytes_done,
            bytes_total,
        } => json!({
            "event": "downloading",
            "bytes_done": bytes_done,
            "bytes_total": bytes_total,
        }),
        PullProgress::Verifying { bytes_done } => {
            json!({"event": "verifying", "bytes_done": bytes_done})
        }
        PullProgress::Installed { .. } => json!({"event": "installed_bytes"}),
    };
    if let Some(object) = value.as_object_mut() {
        object.insert("schema_version".to_string(), json!(1));
    }
    println!("{value}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_offline_install_requires_the_reviewed_complete_set() {
        use openasr_core::ProviderReadiness;
        let mut plan = openasr_core::BackendProviderDescription {
            local_trial_allowed: false,
            local_trial_model_missing: false,
            schema_version: 1,
            vendor: CatalogBackendVendor::Cuda,
            host_abi_fingerprint: "fixture".into(),
            target_pack_count: 1,
            catalog_activated_pack_count: 1,
            readiness: ProviderReadiness::Ready,
            plan_id: Some("bound".into()),
            blocked_reason: None,
            artifact_fingerprint: None,
            device_target: Some("sm_86".into()),
            driver_version: None,
            size_bytes: 48,
            plugin_size_bytes: 16,
            vendor_size_bytes: 32,
            required_download_size_bytes: 0,
            required_plugin_download_size_bytes: 0,
            required_vendor_download_size_bytes: 0,
        };
        check_cached_plan(&plan, "bound").unwrap();
        assert!(check_cached_plan(&plan, "stale").is_err());
        plan.required_download_size_bytes = 16;
        assert!(check_cached_plan(&plan, "bound").is_err());
        plan.required_download_size_bytes = 0;
        plan.readiness = ProviderReadiness::Blocked;
        assert!(check_cached_plan(&plan, "bound").is_err());
    }

    #[test]
    fn stale_provider_plan_returns_a_recoverable_machine_code() {
        let record = provider_failure_record(&openasr_core::BackendActivationError::PlanChanged);
        assert_eq!(record["event"], "failed");
        assert_eq!(record["code"], "plan_changed");
    }

    #[test]
    fn shared_measurements_omit_device_identity() {
        let report = json!({"speedup":2, "cpu":{"median_seconds":1}, "accelerated":{
            "median_seconds":0.5,"device_fingerprint":"private","physical_device_key":"private"}});
        let summary = super::local_check_summary(&report);
        assert_eq!(summary["gpu"]["median_seconds"], 0.5);
        assert_eq!(summary["speedup"], 2);
        assert!(!summary.to_string().contains("private"));
    }

    #[test]
    fn terminal_records_always_carry_the_machine_protocol_envelope() {
        let record = terminal_record(
            "prepared",
            json!({"backend_id":"cuda-windows-sm_86","schema_version":999}),
        );
        assert_eq!(record["schema_version"], 1);
        assert_eq!(record["event"], "prepared");
        assert_eq!(record["backend_id"], "cuda-windows-sm_86");
    }

    #[test]
    fn provider_refusal_does_not_identify_an_unprobed_target() {
        let record = provider_failure_record(&openasr_core::BackendActivationError::NotActivated {
            backend_id: "hip-windows-gfx1030".into(),
            state: "published-inert".into(),
        });
        assert_eq!(record["class"], "verification");
        assert_eq!(record["code"], "qualification_required");
        assert!(record.get("status").is_none());
        assert!(!record["message"].as_str().unwrap().contains("gfx1030"));
    }

    #[test]
    fn discovery_runtime_integrity_failure_is_not_device_unavailability() {
        let record = provider_failure_record(&openasr_core::BackendActivationError::DeviceProbe {
            code: "discovery_runtime_unavailable",
            message: "unverified dependency".to_string(),
        });
        assert_eq!(record["class"], "verification");
        assert_eq!(record["code"], "discovery_runtime_unavailable");
        assert!(record.get("status").is_none());
    }

    #[test]
    fn provider_failure_record_preserves_typed_activation_classification() {
        let record = provider_failure_record(&openasr_core::BackendActivationError::DeviceProbe {
            code: "driver_unavailable",
            message: "redacted".to_string(),
        });
        assert_eq!(record["event"], "failed");
        assert_eq!(record["class"], "unsupported_device");
        assert_eq!(record["code"], "driver_unavailable");
        assert_eq!(record["status"], "backend_unavailable");
    }
}
