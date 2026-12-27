//! Resolve the provider before a shell asks for permission to download it.
//! A plan id is a stale-view check, never a substitute for catalog verification.
use super::*;
use crate::{
    ResolvedCatalogBackendPull as Pack,
    backend_device_probe::{BackendDeviceProbeError, BackendDeviceProof},
    pull::{backend_download_plan, cached_backend_runtime_objects, install_with_consent_locked},
};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProviderReadiness {
    #[default]
    Blocked,
    Ready,
    DiscoveryRequired,
    VerificationRequired,
}

pub(super) struct ProviderPlan {
    pub description: BackendProviderDescription,
    selection: Result<Selection, BackendActivationError>,
    allowed: BTreeSet<String>,
}

enum Selection {
    Device(Pack, BackendDeviceProof),
    HipBootstrap(Pack),
    Vulkan(Pack),
}

fn device_proof(
    probe: impl FnOnce() -> Result<BackendDeviceProof, BackendDeviceProbeError>,
) -> Result<BackendDeviceProof, BackendActivationError> {
    probe().map_err(|error| BackendActivationError::DeviceProbe {
        code: error.code(),
        message: error.to_string(),
    })
}

pub(super) fn require_live_binding(
    pack: &Pack,
    target: &str,
    driver: &str,
) -> Result<(), BackendActivationError> {
    require_catalog_backend_activated(pack)?;
    if !catalog_backend_accepts_device_target(pack, target)
        || pack.activation.qualified_device_target.as_deref() != Some(target)
        || pack.activation.qualified_driver_version.as_deref() != Some(driver)
    {
        return Err(BackendActivationError::UnqualifiedDevice);
    }
    Ok(())
}

pub(super) fn select_device(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    device: &BackendDeviceProof,
) -> Result<Pack, BackendActivationError> {
    let pack = resolve_compatible_catalog_backend_pull_for_driver(
        catalog,
        vendor,
        &BackendHostAbi::current(),
        Some(&device.target),
        Some(&device.driver_api_version),
    )
    .map_err(|error| BackendActivationError::NoCatalogMatch {
        target: device.target.clone(),
        message: error.to_string(),
    })?;
    if !local_trial::allowed(&pack) {
        require_live_binding(&pack, &device.target, &device.driver_api_version)?;
    }
    Ok(pack)
}

pub(super) fn resolve(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    home: &Path,
) -> Result<ProviderPlan, BackendActivationError> {
    verify_trial_catalog(catalog, vendor, home)?;
    resolve_with_probe(catalog, vendor, home, probe_provider_device)
}

pub(super) fn verify_trial_catalog(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    home: &Path,
) -> Result<(), BackendActivationError> {
    let host = BackendHostAbi::current();
    if catalog.backends.iter().any(|b| {
        b.vendor == vendor
            && host.is_compatible_with(&b.host_abi)
            && b.activation.state == CatalogBackendActivationState::LocalTrial
    }) {
        local_trial::current_digest(home, catalog)?;
    }
    Ok(())
}

pub(super) fn resolve_with_probe(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    home: &Path,
    probe: impl FnOnce(
        CatalogBackendVendor,
        &PreparedBackendRuntimeObjects,
    ) -> Result<BackendDeviceProof, BackendDeviceProbeError>,
) -> Result<ProviderPlan, BackendActivationError> {
    let host = BackendHostAbi::current();
    let variants = compatible_provider_packs(catalog, vendor, &host)?;
    let eligible: Vec<_> = variants
        .iter()
        .filter(|p| local_trial::allowed(p) || require_catalog_backend_activated(p).is_ok())
        .collect();
    let mut allowed = BTreeSet::new();
    let mut info = initial_description(vendor, &host, &variants);
    let mut shared_runtime_bytes = None;
    let selection = (|| {
        if eligible.is_empty() {
            require_catalog_backend_activated(&variants[0])?;
        }
        match vendor {
            CatalogBackendVendor::Cuda | CatalogBackendVendor::Hip => {
                let runtime = match optional_shared_runtime_bootstrap(vendor, &variants)? {
                    Some(shared) => match cached_backend_runtime_objects(&shared, home) {
                        Ok(runtime) => {
                            shared_runtime_bytes = Some(0);
                            runtime
                        }
                        Err(_) => return Ok(Selection::HipBootstrap(shared)),
                    },
                    None => PreparedBackendRuntimeObjects::default(),
                };
                let device = device_proof(|| probe(vendor, &runtime))?;
                info.device_target = Some(device.target.clone());
                info.driver_version = Some(device.driver_api_version.clone());
                let pack = select_device(catalog, vendor, &device)?;
                Ok(Selection::Device(pack, device))
            }
            CatalogBackendVendor::Vulkan => {
                let pack = resolve_compatible_catalog_backend_pull_for_driver(
                    catalog, vendor, &host, None, None,
                )
                .map_err(|error| BackendActivationError::Resolution(error.to_string()))?;
                if !local_trial::allowed(&pack) {
                    require_catalog_backend_activated(&pack)?;
                }
                Ok(Selection::Vulkan(pack))
            }
            _ => Err(BackendActivationError::Resolution(
                "expected a GPU provider".into(),
            )),
        }
    })();
    let candidates = match &selection {
        Ok(Selection::Device(pack, _)) => {
            info.readiness = ProviderReadiness::Ready;
            vec![pack]
        }
        Ok(Selection::Vulkan(pack)) => {
            info.readiness = ProviderReadiness::VerificationRequired;
            vec![pack]
        }
        Ok(Selection::HipBootstrap(_)) => {
            // A first HIP install needs the signed runtime to query the driver.
            // Bound consent to the largest eligible target, never their sum.
            info.readiness = ProviderReadiness::DiscoveryRequired;
            eligible
        }
        Err(error) => {
            info.blocked_reason = Some(error.machine_failure_code().into());
            return Ok(ProviderPlan {
                description: info,
                selection,
                allowed,
            });
        }
    };
    info.local_trial_allowed = candidates.iter().any(|p| local_trial::allowed(p));
    if info.local_trial_allowed && info.readiness == ProviderReadiness::Ready {
        info.readiness = ProviderReadiness::VerificationRequired;
    }
    if let [pack] = candidates.as_slice() {
        info.artifact_fingerprint = Some(backend_artifact_fingerprint(pack));
    }
    // optional_shared_runtime_bootstrap checked the signed runtime identity
    // across every target. Check its cache once per plan, even on a miss.
    if let Ok(Selection::HipBootstrap(shared)) = &selection {
        let plan = backend_download_plan(home, shared, Some(&mut allowed), None)
            .map_err(|error| BackendActivationError::Install(error.to_string()))?;
        shared_runtime_bytes = Some(plan.required_vendor_bytes);
    }
    summarize_download(
        home,
        &mut info,
        candidates,
        shared_runtime_bytes,
        &mut allowed,
    )?;
    Ok(ProviderPlan {
        description: info,
        selection,
        allowed,
    })
}

fn initial_description(
    vendor: CatalogBackendVendor,
    host: &BackendHostAbi,
    variants: &[Pack],
) -> BackendProviderDescription {
    BackendProviderDescription {
        schema_version: 1,
        vendor,
        host_abi_fingerprint: host.fingerprint.clone(),
        target_pack_count: variants.len(),
        catalog_activated_pack_count: eligible_provider_packs(variants).count(),
        local_trial_allowed: false,
        local_trial_model_missing: false,
        readiness: ProviderReadiness::Blocked,
        plan_id: None,
        blocked_reason: None,
        device_target: None,
        driver_version: None,
        artifact_fingerprint: None,
        size_bytes: 0,
        plugin_size_bytes: 0,
        vendor_size_bytes: 0,
        required_download_size_bytes: 0,
        required_plugin_download_size_bytes: 0,
        required_vendor_download_size_bytes: 0,
    }
}

fn summarize_download(
    home: &Path,
    info: &mut BackendProviderDescription,
    candidates: Vec<&Pack>,
    shared_runtime_bytes: Option<u64>,
    allowed: &mut BTreeSet<String>,
) -> Result<(), BackendActivationError> {
    let mut identities = Vec::new();
    for pack in candidates {
        let plan = backend_download_plan(home, pack, Some(&mut *allowed), shared_runtime_bytes)
            .map_err(|error| BackendActivationError::Install(error.to_string()))?;
        info.size_bytes = info.size_bytes.max(plan.total_bytes);
        info.plugin_size_bytes = info.plugin_size_bytes.max(plan.plugin_bytes);
        info.vendor_size_bytes = info.vendor_size_bytes.max(plan.vendor_bytes);
        info.required_download_size_bytes = info
            .required_download_size_bytes
            .max(plan.required_download_bytes);
        info.required_plugin_download_size_bytes = info
            .required_plugin_download_size_bytes
            .max(plan.required_plugin_bytes);
        info.required_vendor_download_size_bytes = info
            .required_vendor_download_size_bytes
            .max(plan.required_vendor_bytes);
        identities.push((
            backend_artifact_fingerprint(pack),
            &pack.activation,
            &pack.files,
            plan.required_plugin_bytes,
            plan.required_vendor_bytes,
        ));
    }
    let bytes = serde_json::to_vec(&("provider-plan-v1", &info, identities, &allowed))
        .map_err(|error| BackendActivationError::Resolution(error.to_string()))?;
    info.plan_id = Some(sha256_hex_bytes(&bytes));
    Ok(())
}

// Only return a display estimate, never an executable ProviderPlan. A stale
// driver, device or cache cannot authorize a transfer: prepare resolves the
// live plan under the store lock and compares its id before any transfer.
pub(super) fn hip_trial_preview(
    catalog: &ModelCatalog,
    home: &Path,
) -> Option<BackendProviderDescription> {
    let vendor = CatalogBackendVendor::Hip;
    let host = BackendHostAbi::current();
    let variants = compatible_provider_packs(catalog, vendor, &host).ok()?;
    optional_shared_runtime_bootstrap(vendor, &variants).ok()??;
    let mut hints = variants
        .iter()
        .filter(|p| local_trial::allowed(p))
        .filter_map(|pack| {
            let (target, driver) = local_trial::device_hint(home, pack)?;
            crate::pull::backend_install_hint_present(home, pack).then_some((pack, target, driver))
        });
    let (pack, target, driver) = hints.next()?;
    if hints.next().is_some() {
        return None;
    }
    let selected = resolve_compatible_catalog_backend_pull_for_driver(
        catalog,
        vendor,
        &host,
        Some(&target),
        Some(&driver),
    )
    .ok()?;
    if selected.backend_id != pack.backend_id {
        return None;
    }
    let mut info = initial_description(vendor, &host, &variants);
    info.device_target = Some(target);
    info.driver_version = Some(driver);
    info.local_trial_allowed = true;
    info.readiness = ProviderReadiness::VerificationRequired;
    info.artifact_fingerprint = Some(backend_artifact_fingerprint(pack));
    summarize_download(home, &mut info, vec![pack], Some(0), &mut BTreeSet::new()).ok()?;
    (info.required_download_size_bytes == 0).then_some(info)
}

impl ProviderPlan {
    pub(super) fn prepare(
        self,
        catalog: &ModelCatalog,
        home: &Path,
        expected_plan_id: Option<&str>,
        progress: &mut impl FnMut(PullProgress),
    ) -> Result<ProvenBackendPack, BackendActivationError> {
        let selected = self.selection?;
        let info = self.description;
        if expected_plan_id.is_some() && expected_plan_id != info.plan_id.as_deref() {
            return Err(BackendActivationError::PlanChanged);
        }
        let mut allowed = self.allowed;
        let install_error = |error| match error {
            crate::PullError::BackendPlanChanged => BackendActivationError::PlanChanged,
            other => BackendActivationError::Install(other.to_string()),
        };
        let (resolved, device) = match selected {
            Selection::Device(pack, device) => (pack, device),
            Selection::HipBootstrap(shared) => {
                let runtime =
                    prepare_backend_runtime_objects_locked(&shared, home, &allowed, &mut *progress)
                        .map_err(install_error)?;
                // The shared runtime is paid for at most once. A second cache
                // miss during pack assembly must restart the consent flow.
                for file in &shared.files {
                    allowed.remove(&file.sha256);
                }
                let device = device_proof(|| probe_provider_device(info.vendor, &runtime))?;
                let pack = select_device(catalog, info.vendor, &device)?;
                let remaining = backend_pack_download_plan(home, &pack)
                    .map_err(|error| BackendActivationError::Install(error.to_string()))?;
                if remaining.required_vendor_bytes != 0
                    || remaining.required_plugin_bytes > info.required_plugin_download_size_bytes
                {
                    return Err(BackendActivationError::PlanChanged);
                }
                (pack, device)
            }
            Selection::Vulkan(pack) => {
                if local_trial::allowed(&pack) {
                    install_with_consent_locked(&pack, home, Some(&allowed), progress)
                        .map_err(install_error)?;
                    return prove_installed_backend_pack_locked(catalog, &pack, "", home);
                }
                let target = pack
                    .activation
                    .qualified_device_target
                    .as_deref()
                    .ok_or(BackendActivationError::MissingDeviceProof)?;
                install_with_consent_locked(&pack, home, Some(&allowed), progress)
                    .map_err(install_error)?;
                let proven = prove_installed_backend_pack_locked(catalog, &pack, target, home)?;
                require_live_binding(&pack, &proven.device_target, &proven.driver_version)?;
                return Ok(proven);
            }
        };
        install_with_consent_locked(&resolved, home, Some(&allowed), progress)
            .map_err(install_error)?;
        Ok(ProvenBackendPack {
            resolved,
            device_target: device.target,
            driver_version: device.driver_api_version,
        })
    }
}

// DXGI sees discrete GPUs even when a hybrid laptop drives the screen on its iGPU.
// No driver DLL is loaded from the optional plugin store to build these hints.
pub(super) fn recommendations() -> Vec<CatalogBackendVendor> {
    #[cfg(windows)]
    return provider_order(
        adapters()
            .unwrap_or_default()
            .into_iter()
            .map(|adapter| adapter.vendor),
    );
    #[cfg(not(windows))]
    Vec::new()
}

// AdapterLuid must not enter a persistent hardware key. Only use it
// explicitly when a trial has to remain scoped to the current session.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub(super) struct AdapterHardware {
    pub vendor: u32,
    pub device: u32,
    pub subsystem: u32,
    pub revision: u32,
    #[serde(skip)]
    pub session_luid: (i32, u32),
}

#[cfg(windows)]
impl From<&windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1> for AdapterHardware {
    fn from(d: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1) -> Self {
        Self {
            vendor: d.VendorId,
            device: d.DeviceId,
            subsystem: d.SubSysId,
            revision: d.Revision,
            session_luid: (d.AdapterLuid.HighPart, d.AdapterLuid.LowPart),
        }
    }
}

// Indirect displays may mirror the same PCI device under different LUIDs.
// Only a successful kernel query can exclude a display-only adapter; an
// unknown result must not turn two possible rendering devices into one.
#[cfg(any(windows, test))]
fn possible_renderer(adapter_type: Option<u32>) -> bool {
    // D3DKMT_ADAPTERTYPE::RenderSupported is the low bit.
    adapter_type.is_none_or(|bits| bits & 1 != 0)
}

#[cfg(windows)]
fn adapter_type(adapter: &AdapterHardware) -> Option<u32> {
    use windows_sys::Wdk::Graphics::Direct3D::{
        D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID, D3DKMT_QUERYADAPTERINFO,
        D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo,
        KMTQAITYPE_ADAPTERTYPE,
    };
    let (high, low) = adapter.session_luid;
    let mut open = D3DKMT_OPENADAPTERFROMLUID {
        AdapterLuid: windows_sys::Win32::Foundation::LUID {
            LowPart: low,
            HighPart: high,
        },
        hAdapter: 0,
    };
    // SAFETY: DXGI supplied this LUID. The output is valid until closed below.
    if unsafe { D3DKMTOpenAdapterFromLuid(&mut open) } != 0 {
        return None;
    }
    let mut flags = 0u32;
    let mut query = D3DKMT_QUERYADAPTERINFO {
        hAdapter: open.hAdapter,
        Type: KMTQAITYPE_ADAPTERTYPE,
        pPrivateDriverData: std::ptr::from_mut(&mut flags).cast(),
        PrivateDriverDataSize: size_of::<u32>() as u32,
    };
    // SAFETY: ADAPTERTYPE writes one UINT into flags synchronously. Close
    // the adapter exactly once, including on a failed query.
    let status = unsafe { D3DKMTQueryAdapterInfo(&mut query) };
    let close = D3DKMT_CLOSEADAPTER {
        hAdapter: open.hAdapter,
    };
    let closed = unsafe { D3DKMTCloseAdapter(&close) };
    (status == 0 && closed == 0).then_some(flags)
}

#[cfg(test)]
#[test]
fn display_mirrors_do_not_hide_ambiguity_between_renderers() {
    let count = |types: &[Option<u32>]| types.iter().filter(|&&t| possible_renderer(t)).count();
    assert_eq!(count(&[Some(834), Some(834), Some(8971)]), 1);
    assert_eq!(count(&[Some(8971), None]), 2);
    assert_eq!(count(&[Some(8971), Some(8971)]), 2);
    assert_eq!(count(&[Some(834), Some(834)]), 0);
}

#[cfg(windows)]
pub(super) fn adapters() -> Option<Vec<AdapterHardware>> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ERROR_NOT_FOUND, IDXGIFactory1};
    // SAFETY: COM wrappers own the factory and adapter references for this call.
    let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.ok()?;
    let mut adapters = Vec::new();
    for index in 0.. {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(_) => return None,
        };
        let d = unsafe { adapter.GetDesc1() }.ok()?;
        if hardware_adapter(d.Flags, &d.Description) {
            let adapter = AdapterHardware::from(&d);
            if possible_renderer(adapter_type(&adapter)) {
                adapters.push(adapter);
            }
        }
    }
    adapters.sort_unstable();
    (!adapters.is_empty()).then_some(adapters)
}

#[cfg(any(windows, test))]
fn hardware_adapter(flags: u32, name: &[u16]) -> bool {
    const SOFTWARE: u32 = 2;
    let end = name.iter().position(|c| *c == 0).unwrap_or(name.len());
    flags & SOFTWARE == 0
        && !String::from_utf16_lossy(&name[..end])
            .eq_ignore_ascii_case("Microsoft Basic Render Driver")
}

#[cfg(any(windows, test))]
fn provider_order(vendors: impl Iterator<Item = u32>) -> Vec<CatalogBackendVendor> {
    use crate::device::execution_route::{ExecutionHardwareVendor, hardware_vendor_for_device};
    use CatalogBackendVendor::{Cuda, Hip, Vulkan};
    let mut order = Vec::new();
    let mut has_gpu = false;
    for id in vendors {
        has_gpu = true;
        match hardware_vendor_for_device(crate::ExecutionProvider::Vulkan, Some(id)) {
            Some(ExecutionHardwareVendor::Nvidia) if !order.contains(&Cuda) => {
                order.insert(0, Cuda)
            }
            Some(ExecutionHardwareVendor::Amd) if !order.contains(&Hip) => order.push(Hip),
            _ => {}
        }
    }
    if has_gpu {
        order.push(Vulkan);
    }
    order
}

#[test]
fn recommendations_cover_hybrid_adapters_without_duplicate_choices() {
    use CatalogBackendVendor::{Cuda, Hip, Vulkan};
    assert_eq!(
        provider_order([0x8086, 0x10de, 0x10de].into_iter()),
        [Cuda, Vulkan]
    );
    assert_eq!(provider_order([0x1002].into_iter()), [Hip, Vulkan]);
    assert_eq!(provider_order([0x8086].into_iter()), [Vulkan]);
    assert!(provider_order(std::iter::empty()).is_empty());
}

#[test]
fn software_adapter_flag_is_respected() {
    assert!(!hardware_adapter(2, &[]));
    assert!(hardware_adapter(0, &[]));
}

#[test]
fn basic_render_driver_is_filtered_even_without_software_flag() {
    let name: Vec<_> = "Microsoft Basic Render Driver\0".encode_utf16().collect();
    assert!(!hardware_adapter(0, &name));
}

#[test]
fn hybrid_vendor_order_keeps_both_accelerators() {
    use CatalogBackendVendor::{Cuda, Hip, Vulkan};
    assert_eq!(
        provider_order([0x1002, 0x10de].into_iter()),
        [Cuda, Hip, Vulkan]
    );
}

#[test]
fn unknown_vendor_only_suggests_vulkan_and_discloses_no_device_identity() {
    let hints = provider_order([0xabcd].into_iter());
    assert_eq!(serde_json::to_string(&hints).unwrap(), r#"["vulkan"]"#);
}
