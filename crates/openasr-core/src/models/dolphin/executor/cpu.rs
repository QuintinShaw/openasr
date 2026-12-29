use super::super::decoder_graph::dolphin_decoder_runner_config;
use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_execution_lane_key, current_memory_reservation_cohort_id,
    current_native_execution_memory_broker, selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryOwnerError, reserve_host_activation};

pub(super) type Model = LoadedModel<PackWeightResidencyHandle>;
type Key = (
    DolphinPreparedRuntimeCacheKey,
    crate::StrongFileIdentity,
    GgmlDecodeReuseMode,
);
type Lease = Session<Key, DolphinPreparedRuntimeActorState>;

impl HostNeutralPreparedRuntime for DolphinRuntimeWeights {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity = |reason| SystemMemoryOwnerError::capacity_failure("dolphin_model", reason);
        let proof =
            Model::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let (peak, retained) =
            Self::quoted_system_memory_bytes(context.tensor_index, true).map_err(capacity)?;
        let total = |bytes: u64| {
            proof
                .checked_add(bytes)
                .ok_or_else(|| capacity("model quote overflowed".into()))
        };
        SystemMemoryAllocationQuote::new(
            format!("dolphin-model:{id}"),
            total(peak)?,
            total(retained)?,
        )
    }
}

impl SystemMemoryMaterialization for DolphinRuntimeWeights {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = self
            .cpu_preflight()
            .ok_or("missing dolphin model binding")?;
        Model::binding_bytes(
            &proof.metadata,
            &proof.tensor_index,
            proof.runtime_source.content_id(),
        )?
        .checked_add(self.retained_system_memory_bytes()?)
        .ok_or_else(|| "dolphin model retained bytes overflowed".into())
    }
}

fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<DolphinRuntimeWeights, String> {
    let capacity =
        |reason| SystemMemoryOwnerError::capacity_failure("dolphin_residency", reason).to_string();
    let broker = current_native_execution_memory_broker()
        .ok_or_else(|| capacity("no injected memory broker"))?;
    let snapshot = DeviceMemorySnapshot {
        free_bytes: crate::host::host_available_memory_bytes()
            .ok_or_else(|| capacity("host available memory unavailable"))?,
        total_bytes: crate::host::host_total_memory_bytes()
            .ok_or_else(|| capacity("host total memory unavailable"))?,
        confidence: MemoryObservationConfidence::DeviceSnapshot,
    };
    let mapping = preflight.runtime_source.backing_mmap();
    let cohort = current_memory_reservation_cohort_id();
    let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
        broker.acquire_open_pack_weight_residency(
            MemoryDomainKey::SystemMemory,
            Arc::clone(&mapping),
            snapshot,
            cohort,
        )
    })?;
    let reader =
        build_runtime_tensor_reader_from_preflight(preflight).map_err(|e| e.to_string())?;
    load_table(
        &reader,
        Some(LoadedModel {
            preflight: preflight.clone(),
            weights,
        }),
    )
    .map_err(|e| e.to_string())
}

// A digest qualifies the layout, not the lifetime of the file. Only the
// store's sealed object may back live graph views across requests.
fn qualified(id: &str, sealed: Option<&str>) -> bool {
    sealed == Some(id)
        && matches!(
            id,
            "sha256:8e6dac3908f96871c3b887eb13880dbf516b35946aa7ae4e0a1f142ba8a2941e"
                | "sha256:95554064292e0e63461b07839a254bd232030809bcb1b64b1dc34aee26767eec"
        )
}

// The display path can have been replaced since verification. Compare the
// held mapping's generation with the store's own object, never with a second
// open of the caller-controlled path. No bytes from this check feed a graph.
fn matches_sealed_generation(
    root: &std::path::Path,
    source: &crate::GgmlRuntimeSource,
) -> Option<()> {
    let path =
        crate::content_store::object_path(root, source.content_id().strip_prefix("sha256:")?)
            .ok()?;
    let file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || !metadata.permissions().readonly() {
        return None;
    }
    (crate::StrongFileIdentity::of_file(&file, &metadata)? == source.strong_file_identity())
        .then_some(())
}

pub(super) fn configs(request: &GgmlAsrExecutionViewRequest) -> Option<[GgmlCpuGraphConfig; 2]> {
    let runtime = request.resolved_runtime;
    let backend = runtime.backend();
    if backend != GgmlCpuGraphBackend::Cpu
        || request.request_options.serve_batch.enabled()
        || request.request_options.adapter_path.is_some()
        || request.request_options.phrase_bias.is_some()
        || selection_evidence_requested()
    {
        return None;
    }
    let source = &request.runtime_source_preflight().runtime_source;
    if !qualified(
        source.content_id(),
        source.trusted_store_content_id().as_deref(),
    ) {
        return None;
    }
    matches_sealed_generation(&crate::content_store::default_models_root()?, source)?;
    let encoder = DolphinEncoderRuntime::graph_config(backend);
    let decoder = dolphin_decoder_runner_config(backend);
    crate::models::graph_runtime_config::prefer_shared_cpu_owner(
        backend,
        encoder,
        decoder,
        runtime.reuse_mode(),
    )
    .then_some([encoder, decoder])
}

pub(super) struct CpuCache {
    sessions: SessionPool<Key, DolphinPreparedRuntimeActorState>,
    models: PreparedRuntimeCache<DolphinRuntimeWeights>,
}

impl CpuCache {
    pub(super) fn new(limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-dolphin-cpu", limits),
            models: PreparedRuntimeCache::default(),
        }
    }
    pub(super) fn clear(&self) {
        self.sessions.clear();
        self.models.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        self.sessions
            .evict_where(|((content, _), _, _)| content.pack_content_id == id);
        self.models.evict_content_id(id);
    }
    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        configs: [GgmlCpuGraphConfig; 2],
    ) -> Result<Lease, String> {
        let _demand = CpuSessionDemand::preparing();
        let proof = request.runtime_source_preflight();
        let source = &proof.runtime_source;
        let backend = request.resolved_runtime.backend();
        let weights = self.models.get_or_try_insert_with(
            source,
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: &proof.metadata,
                tensor_index: &proof.tensor_index,
                backend,
            },
            || load(proof),
            || "dolphin model cache poisoned".to_string(),
            |e| e.to_string(),
        )?;
        let key = (
            crate::models::runtime_cache_coordinator::PackContentKey::for_runtime_source(source),
            current_execution_lane_key(backend),
        );
        let content_id = source.content_id();
        let build_weights = Arc::clone(&weights);
        let metadata = Arc::clone(&proof.metadata);
        self.sessions.checkout_session(
            (
                key,
                source.strong_file_identity(),
                request.resolved_runtime.reuse_mode(),
            ),
            SessionRequest {
                content_id,
                control: &request.execution_context.control,
                cpu: Some(configs),
                max_sessions: DOLPHIN_RUNTIME_MAX_INSTANCES_PER_KEY,
            },
            || DolphinPreparedRuntime::quote(&weights, &proof.metadata, content_id),
            move || {
                Ok(DolphinPreparedRuntimeActorState {
                    runtime: build_dolphin_prepared_runtime(&build_weights, &metadata, backend)?,
                    _weights: build_weights,
                })
            },
            |state| state.runtime.retained_system_memory_bytes(),
            |e| e.to_string(),
        )
    }
}

#[cfg(test)]
#[test]
fn mapped_sessions_share_one_charge_and_pin_the_proof_through_eviction() {
    use crate::ggml_runtime::{
        GgufWriteTensor, GgufWriteTensorType, GgufWriteValue, write_gguf_file_v0,
    };
    use crate::models::native_execution_services::{
        install_native_execution_services, test_native_execution_services,
    };
    let services = test_native_execution_services();
    use crate::models::native_execution_services::{
        ActivationReservationContext, install_activation_reservation_context,
    };
    let _guard = install_native_execution_services(&services);
    let _group = install_activation_reservation_context(Some(ActivationReservationContext::mint()));
    let broker = current_native_execution_memory_broker().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("views.gguf");
    let matrix = |name: &str| GgufWriteTensor {
        name: name.into(),
        dims: vec![3, 8],
        tensor_type: GgufWriteTensorType::F16,
        data: vec![0; 48],
    };
    write_gguf_file_v0(
        &path,
        &[(
            TOKENIZER_TOKENS_KEY.into(),
            GgufWriteValue::StringArray(vec!["test".repeat(512)]),
        )]
        .into(),
        &[
            matrix("decoder.embed.0.weight"),
            matrix("ctc.ctc_lo.weight"),
            GgufWriteTensor {
                name: "ctc.ctc_lo.bias".into(),
                dims: vec![3],
                tensor_type: GgufWriteTensorType::F32,
                data: vec![0; 12],
            },
        ],
    )
    .unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    let proof = GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
    let cache = PreparedRuntimeCache::<DolphinRuntimeWeights>::default();
    let get = || {
        cache
            .get_or_try_insert_with(
                &source,
                PreparedRuntimeQuoteContext {
                    metadata: &proof.metadata,
                    tensor_index: &proof.tensor_index,
                    model_architecture: crate::arch::DOLPHIN_GGML_ARCHITECTURE_ID,
                    backend: GgmlCpuGraphBackend::Cpu,
                },
                || load(&proof),
                || "poisoned".into(),
                |e| e.to_string(),
            )
            .unwrap()
    };
    let a = get();
    let b = get();
    assert!(Arc::ptr_eq(&a, &b));
    assert!(a.tensor("decoder.embed.0.weight").is_none());
    assert!(a.committed_requested_bytes() >= a.retained_system_memory_bytes().unwrap() + 2048);
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    cache.evict_content_id(source.content_id());
    drop(a);
    assert_eq!(broker.pack_weight_residency_live_count(), 1);
    let head = DolphinCtcHeadRuntime::new(&**b, 8, 3, GgmlCpuGraphBackend::Cpu).unwrap();
    drop(head);
    drop(b);
    assert_eq!(broker.pack_weight_residency_live_count(), 0);
}

#[cfg(all(test, unix))]
#[test]
fn replacing_a_path_with_the_sealed_object_does_not_authorize_the_old_mapping() {
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let direct = dir.path().join("direct.oasr");
    fs::write(&direct, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&direct).unwrap();
    let held = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    let id = held.content_id();
    let root = dir.path().join("models");
    let object =
        crate::content_store::object_path(&root, id.strip_prefix("sha256:").unwrap()).unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::copy(&direct, &object).unwrap();
    crate::content_store::seal_object(&object).unwrap();
    fs::rename(&direct, dir.path().join("original")).unwrap();
    std::os::unix::fs::symlink(&object, &direct).unwrap();
    let current = crate::validate_ggml_runtime_source_path(&direct).unwrap();
    assert_eq!(current.content_id(), id);
    assert_eq!(
        held.current_strong_file_identity(),
        Some(held.strong_file_identity())
    );
    assert!(matches_sealed_generation(&root, &current).is_some());
    assert!(matches_sealed_generation(&root, &held).is_none());
}

#[cfg(test)]
#[test]
fn only_sealed_qualified_multilingual_small_packs_use_views() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model-registry/catalog.public.json"
    )))
    .unwrap();
    let mut accepted = Vec::new();
    for model in catalog["models"].as_array().unwrap() {
        for pack in model["quants"].as_array().unwrap() {
            let hash = pack["sha256"].as_str().unwrap();
            let id = format!("sha256:{hash}");
            assert!(!qualified(&id, None));
            assert!(!qualified(&id, Some(hash)));
            if qualified(&id, Some(&id)) {
                assert_eq!(model["id"], "dolphin-small");
                accepted.push(pack["quant"].as_str().unwrap());
            }
        }
    }
    accepted.sort_unstable();
    assert_eq!(accepted, ["fp16", "q8_0"]);
}
