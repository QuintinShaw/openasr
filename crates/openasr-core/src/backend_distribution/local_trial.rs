//! A local check is useful only for the exact signed artifact and live driver.
//! It never creates or substitutes for an official hardware attestation.
use super::*;
use crate::ResolvedCatalogBackendPull as Pack;
use BackendActivationError as Error;

pub(super) fn current_digest(home: &Path, catalog: &ModelCatalog) -> Result<String, Error> {
    crate::registry::verify_trial_catalog(home, catalog)
        .map_err(|e| Error::LocalVerification(e.to_string()))
}

pub(super) fn catalog_path(home: &Path) -> Result<PathBuf, Error> {
    let (local, warning) = crate::registry::resolve_local_catalog_env_override();
    if let Some(warning) = warning {
        return Err(Error::LocalVerification(warning));
    }
    Ok(local.map_or_else(|| home.join("catalog.json"), |source| source.path))
}

pub(super) fn allowed(pack: &Pack) -> bool {
    pack.activation.state == CatalogBackendActivationState::LocalTrial
}

pub(super) fn no_official_evidence(record: &ActivatedBackendPack) -> bool {
    record.qualification_source_catalog_sha256.is_empty()
        && record.hardware_evidence_sha256.is_empty()
        && record.correctness_matrix_sha256.is_empty()
        && record.correctness_receipts_sha256.is_empty()
}

/// Stable identity only: no fluctuating free-memory readings or adapter order.
/// Called inside loader initialization as well as the independent test worker.
pub fn local_device_fingerprint(
    devices: &[crate::GgmlBackendDevice],
    provider: crate::ExecutionProvider,
) -> Option<String> {
    let mut matches = devices
        .iter()
        .filter(|d| crate::ExecutionProvider::from_backend_name(&d.name) == provider);
    let d = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let uuid = d.physical_memory_uuid();
    if uuid.is_none() && d.device_id.as_deref().is_none_or(str::is_empty) {
        return None;
    }
    #[cfg(windows)]
    let instances = {
        let mut adapters = provider_plan::adapters()?;
        let vendor = match provider {
            crate::ExecutionProvider::Cuda => 0x10de,
            crate::ExecutionProvider::Hip => 0x1002,
            _ => d.pci_vendor_id?,
        };
        adapters.retain(|a| a.0 == vendor);
        if adapters.is_empty() {
            return None;
        }
        adapters
    };
    fingerprint_device(
        d,
        uuid,
        #[cfg(windows)]
        instances,
    )
}

fn fingerprint_device(
    d: &crate::GgmlBackendDevice,
    uuid: Option<[u8; 16]>,
    #[cfg(windows)] instances: Vec<(u32, u32, i32, u32)>,
) -> Option<String> {
    // ggml assigns Vulkan<N> per process. The worker and daemon can enumerate
    // the same adapter in different slots. Keep the legacy single-GPU encoding
    // without changing the live device name used to address it.
    let name = match d.name.strip_prefix("Vulkan") {
        Some(slot) if !slot.is_empty() && slot.bytes().all(|b| b.is_ascii_digit()) => "Vulkan0",
        _ => d.name.as_str(),
    };
    let identity = serde_json::to_vec(&(
        #[cfg(windows)]
        instances,
        name,
        &d.description,
        &d.device_id,
        uuid,
        d.pci_vendor_id,
        d.memory.as_ref().map(|m| m.total_bytes),
    ))
    .ok()?;
    Some(sha256_hex_bytes(&identity))
}

fn check_path(home: &Path, pack: &Pack) -> PathBuf {
    home.join("backends")
        .join("local-checks")
        .join(format!("{}.json", backend_artifact_fingerprint(pack)))
}

fn validate(
    pack: &Pack,
    target: &str,
    driver: &str,
    report: &serde_json::Value,
) -> Result<(), Error> {
    if !allowed(pack)
        || !catalog_backend_accepts_device_target(pack, target)
        || !is_dotted_numeric_driver_version(driver)
        || local_check::validate_report(report, pack, target, driver).is_err()
    {
        return Err(Error::LocalVerification(
            "the test does not match this device, driver or plugin".into(),
        ));
    }
    Ok(())
}

fn cached(home: &Path, pack: &Pack) -> Result<serde_json::Value, Error> {
    let data = fs::read(check_path(home, pack))
        .map_err(|_| Error::LocalVerification("run the local test first".into()))?;
    serde_json::from_slice(&data)
        .map_err(|_| Error::LocalVerification("invalid local result".into()))
}

pub(super) fn device_hint(home: &Path, pack: &Pack) -> Option<(String, String)> {
    let report = cached(home, pack).ok()?;
    let gpu = &report["accelerated"];
    let target = gpu["device_target"].as_str()?;
    let driver = gpu["driver_version"].as_str()?;
    validate(pack, target, driver, &report).ok()?;
    Some((target.to_owned(), driver.to_owned()))
}

pub(crate) fn check_active(
    home: &Path,
    pack: &Pack,
    record: &ActivatedBackendPack,
) -> Result<String, Error> {
    if !record.local_verified
        || !no_official_evidence(record)
        || record.backend_id != pack.backend_id
        || record.vendor != pack.vendor
        || record.version != pack.version
        || record.host_abi_fingerprint != pack.host_abi.fingerprint
        || record.artifact_fingerprint != backend_artifact_fingerprint(pack)
    {
        return Err(Error::MissingDeviceProof);
    }
    let report = cached(home, pack)?;
    validate(pack, &record.device_target, &record.driver_version, &report)?;
    Ok(report["accelerated"]["device_fingerprint"]
        .as_str()
        .ok_or(Error::MissingDeviceProof)?
        .to_owned())
}

fn with_scope<T>(
    home: &Path,
    catalog: &ModelCatalog,
    proven: &ProvenBackendPack,
    digest: &str,
    run: impl FnOnce(
        &str,
        QualificationBackendPack,
    ) -> Result<T, Box<dyn std::error::Error + Send + Sync>>,
) -> Result<T, Error> {
    let mut random = [0u8; 32];
    getrandom::fill(&mut random).map_err(|e| Error::LocalVerification(e.to_string()))?;
    let scope = format!("local-check/{}", sha256_hex_bytes(&random));
    let backend = save_scope(
        home,
        &scope,
        proven,
        digest,
        qualification_scope_sha256(&scope)?,
    )?;
    let result = run(&scope, backend);
    let path = qualification_backend_path(home, &scope)?;
    fs::remove_file(&path).map_err(|source| Error::Write { path, source })?;
    let result = result.map_err(|e| Error::LocalVerification(e.to_string()))?;
    if current_digest(home, catalog)? != digest {
        return Err(Error::PlanChanged);
    }
    Ok(result)
}

pub(super) fn activate(
    catalog: &ModelCatalog,
    home: &Path,
    pack: &Pack,
) -> Result<ActivatedBackendPack, Error> {
    let digest = current_digest(home, catalog)?;
    let report = cached(home, pack)?;
    let target = report["accelerated"]["device_target"]
        .as_str()
        .ok_or(Error::MissingDeviceProof)?;
    if !allowed(pack) || !catalog_backend_accepts_device_target(pack, target) {
        return Err(Error::MissingDeviceProof);
    }
    let proven = prove_installed_backend_pack_locked(catalog, pack, target, home)?;
    validate(pack, &proven.device_target, &proven.driver_version, &report)?;
    // Activation may run hours after preparation, even on a replacement GPU.
    let fingerprint = report["accelerated"]["device_fingerprint"]
        .as_str()
        .ok_or(Error::MissingDeviceProof)?;
    with_scope(home, catalog, &proven, &digest, |scope, backend| {
        local_check::confirm_device(home, scope, backend, fingerprint)
    })?;
    save_activation(
        home,
        ActivatedBackendPack {
            schema_version: ACTIVATED_BACKEND_SCHEMA_VERSION,
            local_verified: true,
            vulkan_fallback: None,
            backend_id: pack.backend_id.clone(),
            vendor: pack.vendor,
            version: pack.version.clone(),
            artifact_fingerprint: backend_artifact_fingerprint(pack),
            host_abi_fingerprint: pack.host_abi.fingerprint.clone(),
            device_target: proven.device_target,
            driver_version: proven.driver_version,
            qualification_source_catalog_sha256: String::new(),
            hardware_evidence_sha256: String::new(),
            correctness_matrix_sha256: String::new(),
            correctness_receipts_sha256: String::new(),
            activated_at_unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        },
    )
}

/// Prepare a confirmed local-only plan and run an offline differential check.
/// Callbacks report progress only. Core owns verification and cache reuse.
pub fn verify_local_provider(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    home: &Path,
    plan_id: &str,
    mut progress: impl FnMut(PullProgress),
    started: impl FnOnce(),
    measured: impl FnOnce(&serde_json::Value),
) -> Result<PreparedBackendPack, Error> {
    let _lock = BackendStoreMutationLock::acquire(home).map_err(|e| Error::Store(e.to_string()))?;
    let plan = provider_plan::resolve(catalog, vendor, home)?;
    if !plan.description.local_trial_allowed || plan.description.plan_id.as_deref() != Some(plan_id)
    {
        return Err(Error::PlanChanged);
    }
    let sample = local_check::sample(home, catalog, vendor)?;
    let digest = current_digest(home, catalog)?;
    let proven = plan.prepare(catalog, home, Some(plan_id), &mut progress)?;
    let pack = &proven.resolved;
    // A shared HIP runtime can reveal an already certified target.
    if !allowed(pack) {
        provider_plan::require_live_binding(pack, &proven.device_target, &proven.driver_version)?;
        return prepared_summary(home, proven, false);
    }
    // Vulkan discovery already made the exact signed live probe.
    let proven = if vendor == CatalogBackendVendor::Vulkan {
        proven
    } else {
        prove_installed_backend_pack_locked(catalog, pack, &proven.device_target, home)?
    };
    let pack = &proven.resolved;
    let previous = cached(home, pack).ok().filter(|report| {
        report["model_sha256"] == sample.0.sha256
            && report["model"] == sample.0.pull
            && report["audio_fixture"] == sample.1.audio().0
            && validate(pack, &proven.device_target, &proven.driver_version, report).is_ok()
    });
    let recheck = std::env::var(DaemonRecovery::RECHECK_ENV).is_ok_and(|failed| {
        failed
            .split(',')
            .any(|id| id == backend_artifact_fingerprint(pack))
    });
    let previous = previous.filter(|_| !recheck);
    #[cfg(windows)]
    let vulkan_trial = previous.is_none() && vendor == CatalogBackendVendor::Vulkan;
    let gpu_dir = tempfile::tempdir().map_err(|e| Error::LocalVerification(e.to_string()))?;
    // A failed or interrupted retest must not revive a stale pass.
    let receipt = check_path(home, pack);
    if let Err(source) = fs::remove_file(&receipt)
        && source.kind() != io::ErrorKind::NotFound
    {
        return Err(Error::Write {
            path: receipt,
            source,
        });
    }
    started();
    let report = with_scope(home, catalog, &proven, &digest, |scope, backend| {
        // Do not add a probe to ordinary receipt hits. Daemon recovery
        // always exercises a cold driver, even if a snapshot is available.
        #[cfg(windows)]
        if vulkan_trial {
            super::vulkan_cache::restore(
                home,
                gpu_dir.path(),
                scope,
                &backend,
                &sample.0.sha256,
                recheck,
            );
        }
        local_check::verify(home, scope, backend, sample, previous, &gpu_dir)
    })?;
    validate(pack, &proven.device_target, &proven.driver_version, &report)?;
    let path = receipt;
    fs::create_dir_all(path.parent().expect("local checks directory")).map_err(|source| {
        Error::Write {
            path: path.clone(),
            source,
        }
    })?;
    let bytes = serde_json::to_vec(&report).map_err(|e| Error::LocalVerification(e.to_string()))?;
    write_file_atomically(&path, &bytes).map_err(|source| Error::Write { path, source })?;
    #[cfg(windows)]
    if vulkan_trial {
        super::vulkan_cache::save(home, gpu_dir.path(), &report);
    }
    measured(&report);
    prepared_summary(home, proven, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    const TARGET: &str = "vk_caps_00008086_0000744c_0123456789abcdef0123456789abcdef";
    #[test]
    fn vulkan_fingerprint_follows_hardware_not_registry_slot() {
        let mut gpu = crate::GgmlBackendDevice::for_test_with_hardware_facts(
            "Vulkan0",
            "Discrete GPU",
            crate::GgmlBackendKind::Gpu,
            None,
            Some("0000:01:00.0"),
            Some(0x10de),
        );
        // Supply memory-domain and DXGI facts without querying a mock FFI handle.
        let digest = |device: &crate::GgmlBackendDevice, uuid| {
            fingerprint_device(
                device,
                uuid,
                #[cfg(windows)]
                vec![(0x10de, 0x2d19, 0, 1)],
            )
            .unwrap()
        };
        let uuid = Some([7; 16]);
        let worker = digest(&gpu, uuid);
        let pci_only = digest(&gpu, None);
        gpu.name = "Vulkan1".into();
        assert_eq!(worker, digest(&gpu, uuid));
        assert_eq!(pci_only, digest(&gpu, None));
        assert_ne!(worker, digest(&gpu, Some([8; 16])));
        gpu.device_id = Some("0000:02:00.0".into());
        assert_ne!(pci_only, digest(&gpu, None));
        gpu.name = "CUDA0".into();
        let cuda = digest(&gpu, uuid);
        gpu.name = "CUDA1".into();
        assert_ne!(cuda, digest(&gpu, uuid));
    }

    fn record() -> ActivatedBackendPack {
        ActivatedBackendPack {
            schema_version: ACTIVATED_BACKEND_SCHEMA_VERSION,
            vulkan_fallback: None,
            local_verified: true,
            backend_id: "vk".into(),
            vendor: CatalogBackendVendor::Vulkan,
            version: "0.2.3".into(),
            artifact_fingerprint: "a".repeat(64),
            host_abi_fingerprint: "b".repeat(64),
            device_target: TARGET.into(),
            driver_version: "123".into(),
            qualification_source_catalog_sha256: String::new(),
            hardware_evidence_sha256: String::new(),
            correctness_matrix_sha256: String::new(),
            correctness_receipts_sha256: String::new(),
            activated_at_unix_seconds: 1,
        }
    }
    #[test]
    fn fallback_uses_previous_selection_only_and_disable_forgets_it() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let vk = record();
        let accelerator = ActivatedBackendPack {
            vendor: CatalogBackendVendor::Hip,
            backend_id: "hip".into(),
            device_target: "gfx1100".into(),
            ..vk.clone()
        };
        save_activation(home, accelerator.clone()).unwrap();
        assert!(
            read_activated_backend(home)
                .unwrap()
                .unwrap()
                .vulkan_fallback
                .is_none()
        );
        save_activation(home, vk.clone()).unwrap();
        save_activation(home, accelerator.clone()).unwrap();
        assert_eq!(
            read_activated_backend(home)
                .unwrap()
                .unwrap()
                .vulkan_fallback
                .as_deref(),
            Some(&vk)
        );
        deactivate_backend_pack(home).unwrap();
        save_activation(home, accelerator).unwrap();
        assert!(
            read_activated_backend(home)
                .unwrap()
                .unwrap()
                .vulkan_fallback
                .is_none()
        );
    }
    #[test]
    fn supervised_cpu_switch_does_not_clear_a_failed_artifact_until_verified() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let selector = activated_backend_path(home);
        fs::create_dir_all(selector.parent().unwrap()).unwrap();
        let active = record();
        fs::write(&selector, serde_json::to_vec(&active).unwrap()).unwrap();
        let policy = DaemonRecovery::default();
        let requests_verification = || {
            let mut command = std::process::Command::new("openasr");
            policy.configure_verification(&mut command);
            command.get_envs().any(|(k, v)| {
                k == DaemonRecovery::RECHECK_ENV && v == Some(active.artifact_fingerprint.as_ref())
            })
        };
        assert!(!policy.unexpected_exit(Some(home)));
        assert!(!requests_verification());
        assert!(policy.unexpected_exit(Some(home)));
        assert!(policy.cpu_only());
        policy.reset();
        assert!(!policy.cpu_only());
        assert!(requests_verification());
        policy.verified("other");
        assert!(requests_verification());
        policy.verified(&active.artifact_fingerprint);
        assert!(!requests_verification());
    }

    #[test]
    fn consecutive_hip_and_vulkan_crashes_require_both_artifacts_to_be_rechecked() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let selector = activated_backend_path(home);
        fs::create_dir_all(selector.parent().unwrap()).unwrap();
        let hip = ActivatedBackendPack {
            vendor: CatalogBackendVendor::Hip,
            backend_id: "hip".into(),
            device_target: "gfx1100".into(),
            artifact_fingerprint: "c".repeat(64),
            ..record()
        };
        let vulkan = record();
        let policy = DaemonRecovery::default();
        let crash = |artifact| {
            fs::write(&selector, serde_json::to_vec(artifact).unwrap()).unwrap();
            policy.unexpected_exit(Some(home))
        };
        assert!(!crash(&hip));
        policy.ready();
        assert!(!crash(&hip));
        assert!(crash(&vulkan));
        policy.reset();
        policy.verified(&vulkan.artifact_fingerprint);
        let mut command = std::process::Command::new("openasr");
        policy.configure_verification(&mut command);
        assert!(
            command
                .get_envs()
                .any(|(k, v)| k == DaemonRecovery::RECHECK_ENV
                    && v == Some(hip.artifact_fingerprint.as_ref()))
        );
    }

    #[test]
    fn supervised_children_recheck_both_trials_after_consecutive_exits() {
        use crate::catalog_security as security;
        use std::process::Command;
        const URL: &str = "file:///local-trial-fixture.json";
        const STEP: &str = "OPENASR_TEST_RECOVERY_STEP";
        if let Ok(step) = std::env::var(STEP) {
            let home = PathBuf::from(std::env::var_os("OPENASR_HOME").unwrap());
            if step == "cpu" || step == "retry" {
                assert_eq!(supervised_cpu_only(), step == "cpu");
                let hashes = std::env::var(DaemonRecovery::RECHECK_ENV).unwrap();
                let expected = if step == "cpu" {
                    format!("{},{}", "a".repeat(64), "c".repeat(64))
                } else {
                    "c".repeat(64)
                };
                assert_eq!(hashes, expected);
                return;
            }
            let snapshot = fs::read_to_string(home.join("trials.json")).unwrap();
            let signature = fs::read_to_string(home.join("trials.sig")).unwrap();
            security::verify_local_catalog_signature_manifest(&snapshot, &signature, URL).unwrap();
            assert!(
                security::verify_catalog_signature_manifest(&snapshot, &signature, URL).is_err()
            );
            let trials: [ActivatedBackendPack; 2] = serde_json::from_str(&snapshot).unwrap();
            let selection = trials[usize::from(step == "vulkan")].clone();
            assert_eq!(
                selection.host_abi_fingerprint,
                BackendHostAbi::current().fingerprint
            );
            save_activation(&home, selection).unwrap();
            std::process::exit(37);
        }
        let dir = tempfile::tempdir().unwrap();
        // Simulate supervised exits only. No native library is loaded and
        // the local fixture must never pass the production trust root.
        let vk = ActivatedBackendPack {
            version: "0.2.4".into(),
            host_abi_fingerprint: BackendHostAbi::current().fingerprint,
            ..record()
        };
        let hip = ActivatedBackendPack {
            vendor: CatalogBackendVendor::Hip,
            backend_id: "hip".into(),
            device_target: "gfx1200".into(),
            artifact_fingerprint: "c".repeat(64),
            ..vk.clone()
        };
        let snapshot = serde_json::to_string(&[hip, vk]).unwrap();
        let signature = security::render_catalog_signature_manifest(
            &snapshot,
            URL,
            1,
            security::CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID,
            security::LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX,
        )
        .unwrap();
        fs::write(dir.path().join("trials.json"), snapshot).unwrap();
        fs::write(dir.path().join("trials.sig"), signature).unwrap();
        let policy = DaemonRecovery::default();
        let child = |step| {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                &format!(
                    "{}::supervised_children_recheck_both_trials_after_consecutive_exits",
                    module_path!().split_once("::").unwrap().1
                ),
            ])
            .env(STEP, step)
            .env("OPENASR_HOME", dir.path())
            .env(SERVER_INSTANCE_TOKEN_ENV, "fixture")
            .env_remove("OPENASR_GGML_BACKEND")
            .env_remove(DaemonRecovery::RECHECK_ENV)
            .envs(DaemonRecovery::launch_environment(policy.cpu_only()));
            policy.configure_verification(&mut cmd);
            let out = cmd.output().unwrap();
            eprintln!("supervised {step}: {:?}", out.status.code());
            if step == "hip" || step == "vulkan" {
                assert_eq!(out.status.code(), Some(37), "{out:?}");
            } else {
                assert!(
                    out.status.success()
                        && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                    "{out:?}"
                );
            }
        };
        child("hip");
        assert!(!policy.unexpected_exit(Some(dir.path())));
        child("vulkan");
        assert!(policy.unexpected_exit(Some(dir.path())));
        child("cpu");
        policy.reset();
        policy.verified(&"a".repeat(64));
        child("retry");
    }

    #[test]
    fn hip_preview_is_a_hint_and_cannot_authorize_a_runtime_repair() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let vendor = CatalogBackendVendor::Hip;
        let mut catalog = super::super::tests::provider_catalog(vendor);
        let backend = &mut catalog.backends[0];
        backend.activation.state = CatalogBackendActivationState::LocalTrial;
        for file in &mut backend.files {
            file.size_bytes = 1;
            file.sha256 = sha256_hex_bytes(if file.role == CatalogBackendFileRole::Plugin {
                b"x"
            } else {
                b"y"
            });
        }
        let pack = resolve_catalog_backend_pull(&catalog, &catalog.backends[0].id).unwrap();
        let installed = backend_pack_install_dir(home, &pack).unwrap();
        fs::create_dir_all(&installed).unwrap();
        fs::write(installed.join("backend.json"), b"{}").unwrap();
        for file in &pack.files {
            if file.role == CatalogBackendFileRole::Plugin {
                fs::write(installed.join(&file.filename), b"x").unwrap();
            } else {
                let object = home.join("backends/_objects").join(&file.sha256);
                fs::create_dir_all(object.join("payload")).unwrap();
                fs::create_dir_all(object.join("source")).unwrap();
                fs::write(object.join("source").join(&file.filename), b"!").unwrap();
                fs::write(object.join("object.json"), b"{}").unwrap();
            }
        }
        let preview = |c: &ModelCatalog| provider_plan::hip_trial_preview(c, home);
        assert!(preview(&catalog).is_none());
        let report = local_check::sample_report(&pack, &pack.targets[0], "99.0.0");
        let path = check_path(home, &pack);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, report.to_string()).unwrap();
        let hint = preview(&catalog).unwrap();
        assert_eq!(hint.readiness, ProviderReadiness::VerificationRequired);
        assert_eq!(hint.required_download_size_bytes, 0);
        let live = provider_plan::resolve_with_probe(&catalog, vendor, home, |_, _| {
            panic!("invalid runtime")
        })
        .unwrap();
        assert!(live.description.required_vendor_download_size_bytes > 0);
        assert!(matches!(
            live.prepare(&catalog, home, hint.plan_id.as_deref(), &mut |_| panic!(
                "no transfer"
            )),
            Err(Error::PlanChanged)
        ));
        assert!(!activated_backend_path(home).exists());
        catalog.backends[0].activation.state = CatalogBackendActivationState::Revoked;
        assert!(preview(&catalog).is_none());
        catalog.backends[0].activation.state = CatalogBackendActivationState::LocalTrial;
        fs::write(path, b"invalid").unwrap();
        assert!(preview(&catalog).is_none());
    }

    #[test]
    fn incomplete_or_inconsistent_local_reports_cannot_skip_verification() {
        let mut catalog = super::super::tests::provider_catalog(CatalogBackendVendor::Vulkan);
        catalog.backends[0].activation.state = CatalogBackendActivationState::LocalTrial;
        let pack = resolve_catalog_backend_pull(&catalog, &catalog.backends[0].id).unwrap();
        let report = local_check::sample_report(&pack, TARGET, "123");
        let valid = |r: &serde_json::Value| validate(&pack, TARGET, "123", r).is_ok();
        assert!(valid(&report));
        for field in [
            "cpu",
            "model",
            "model_sha256",
            "audio_fixture",
            "audio_seconds",
        ] {
            let mut incomplete = report.clone();
            incomplete.as_object_mut().unwrap().remove(field);
            assert!(!valid(&incomplete), "{field}");
        }
        for (path, value) in [
            ("/cpu/provider", serde_json::json!("hip")),
            ("/cpu/median_seconds", serde_json::json!(0.0)),
            ("/accelerated/placement", serde_json::json!("CpuOnly")),
            ("/accelerated/first_seconds", serde_json::json!(-1.0)),
            ("/speedup", serde_json::json!(1.0)),
        ] {
            let mut changed = report.clone();
            *changed.pointer_mut(path).unwrap() = value;
            assert!(!valid(&changed), "{path}");
        }
    }

    #[test]
    fn local_receipts_do_not_transfer_to_new_drivers_bytes_or_revoked_packs() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let mut catalog = super::super::tests::provider_catalog(CatalogBackendVendor::Vulkan);
        catalog.backends[0].activation.state = CatalogBackendActivationState::LocalTrial;
        let mut pack = resolve_catalog_backend_pull(&catalog, &catalog.backends[0].id).unwrap();
        let mut active = ActivatedBackendPack {
            backend_id: pack.backend_id.clone(),
            version: pack.version.clone(),
            artifact_fingerprint: backend_artifact_fingerprint(&pack),
            host_abi_fingerprint: pack.host_abi.fingerprint.clone(),
            ..record()
        };
        let report = local_check::sample_report(&pack, TARGET, "123");
        assert!(check_active(home, &pack, &active).is_err());
        let path = check_path(home, &pack);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, report.to_string()).unwrap();
        assert!(check_active(home, &pack, &active).is_ok());
        active.driver_version = "124".into();
        assert!(check_active(home, &pack, &active).is_err());
        active.driver_version = "123".into();
        pack.activation.state = CatalogBackendActivationState::Revoked;
        assert!(check_active(home, &pack, &active).is_err());
        pack.activation.state = CatalogBackendActivationState::LocalTrial;
        active.hardware_evidence_sha256 = "a".repeat(64);
        assert!(check_active(home, &pack, &active).is_err());
        active.hardware_evidence_sha256.clear();
        pack.files[0].size_bytes += 1;
        assert!(check_active(home, &pack, &active).is_err());
    }
}
