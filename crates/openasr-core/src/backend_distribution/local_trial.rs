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
    let identity = serde_json::to_vec(&(
        #[cfg(windows)]
        instances,
        &d.name,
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
    let gpu = &report["accelerated"];
    if !allowed(pack)
        || !catalog_backend_accepts_device_target(pack, target)
        || !is_dotted_numeric_driver_version(driver)
        || report["schema_version"] != 1
        || require_sha256(
            "device_fingerprint",
            gpu["device_fingerprint"].as_str().unwrap_or_default(),
        )
        .is_err()
        || gpu["backend_id"] != pack.backend_id
        || gpu["device_target"] != target
        || gpu["driver_version"] != driver
        || gpu["artifact_fingerprint"] != backend_artifact_fingerprint(pack)
        || !report["speedup"]
            .as_f64()
            .is_some_and(|s| s.is_finite() && s > 0.0)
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
            && validate(pack, &proven.device_target, &proven.driver_version, report).is_ok()
    });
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
        local_check::verify(home, scope, backend, sample, previous)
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
    measured(&report);
    prepared_summary(home, proven, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    const TARGET: &str = "vk_caps_00008086_0000744c_0123456789abcdef0123456789abcdef";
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
        let report = serde_json::json!({"schema_version":1,"speedup":1.2,"accelerated":{
            "device_fingerprint":"c".repeat(64),"device_target":TARGET,"driver_version":"123",
            "artifact_fingerprint":active.artifact_fingerprint,"backend_id":active.backend_id
        }});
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
