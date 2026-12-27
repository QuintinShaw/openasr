//! Service-scoped actor for the GigaAM encoder and both decoder heads.
use std::cell::RefCell;

use super::encoder_weights::EncoderWeights;
use super::head_load::{HeadVariant, load_verified_heads};
use super::head_weights::HeadWeights;
use super::package_import::{META_VARIANT, SourceVariant};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphRunner, GgmlCpuTensor,
};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    DynamicPinnedRuntimeActorCheckout,
};
use crate::models::native_execution_services::{ExecutionLaneKey, install_resolved_execution_lane};
use crate::models::pack_verifier::VerifiedPack;
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::SystemMemoryOwner;

// An idle actor retains charges in its original service root. Identical
// pack/lane/thread selections must not bypass another root's budget.
type RuntimeKey = (
    PackContentKey,
    ExecutionLaneKey,
    Option<usize>,
    crate::models::native_execution_services::NativeExecutionScopeId,
);
pub(super) type RuntimeCheckout = DynamicPinnedRuntimeActorCheckout<RuntimeKey, RuntimeOwner>;

// Field order matters: both GGML arenas drop before the shared runner.
// No borrowed head or raw GGML handle leaves the actor.
pub(super) struct RuntimeOwner {
    variant: HeadVariant,
    encoder: EncoderWeights,
    heads: HeadWeights,
    runner: RefCell<GgmlCpuGraphRunner>,
    offline_rnnt_threads: Option<OfflineRnntThreads>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OfflineRnntThreads {
    regular: usize,
    offline: usize,
}

impl OfflineRnntThreads {
    fn select(
        backend: GgmlCpuGraphBackend,
        variant: SourceVariant,
        explicit: bool,
        regular: Option<usize>,
        available: Option<usize>,
    ) -> Option<Self> {
        if backend != GgmlCpuGraphBackend::Cpu
            || !matches!(variant, SourceVariant::Rnnt)
            || explicit
        {
            return None;
        }
        let regular = regular?;
        let offline = available?.min(8);
        (offline > regular).then_some(Self { regular, offline })
    }

    fn run<O>(
        self,
        runner: &RefCell<GgmlCpuGraphRunner>,
        offline: impl FnOnce() -> Result<O, String>,
    ) -> Result<O, String> {
        // An explicit request uses the shared budget's compute-time override,
        // without changing either the actor baseline or the backend up front.
        if crate::models::graph_runtime_config::request_inference_threads_override().is_some() {
            return offline();
        }
        let reconfigure = |n| {
            runner
                .try_borrow_mut()
                .map_err(|_| "GigaAM shared runner already in use".to_owned())?
                .reconfigure_cpu_thread_count(n)
                .map_err(|e| e.to_string())
        };
        reconfigure(self.offline)?;
        let result = offline();
        reconfigure(self.regular)?;
        result
    }
}

fn variant(pack: &VerifiedPack) -> Result<SourceVariant, String> {
    match pack.preflight().metadata().get_string(META_VARIANT) {
        Some("ctc") => Ok(SourceVariant::Ctc),
        Some("rnnt") => Ok(SourceVariant::Rnnt),
        _ => Err("invalid GigaAM variant metadata".into()),
    }
}

impl RuntimeOwner {
    pub(super) fn head_parts(&self) -> (HeadVariant, &HeadWeights, &RefCell<GgmlCpuGraphRunner>) {
        (self.variant, &self.heads, &self.runner)
    }

    /// A streaming graph may borrow the arenas but cannot replace the backend
    /// that owns them, or outlive this actor-local owner.
    pub(super) fn encoder_graph(
        &mut self,
    ) -> Result<
        (
            &EncoderWeights,
            crate::ggml_runtime::GgmlCpuGraphBuilder<'_>,
        ),
        String,
    > {
        let graph = self
            .runner
            .get_mut()
            .try_start_graph()
            .map_err(|e| e.to_string())?;
        Ok((&self.encoder, graph))
    }

    /// Includes admitted arenas and direct graph buffers. The runner
    /// fails closed if backend-private high-water leases cannot be counted.
    fn nested_host_cache_weight(
        &self,
    ) -> Result<crate::models::system_memory_owner::NestedHostCacheWeight, String> {
        let mut weight = crate::models::system_memory_owner::NestedHostCacheWeight::default();
        self.encoder.add_host_cache_weight(&mut weight)?;
        self.heads.add_host_cache_weight(&mut weight)?;
        self.runner
            .try_borrow()
            .map_err(|_| "GigaAM shared runner is borrowed".to_string())?
            .add_direct_graph_cache_weight(&mut weight)?;
        Ok(weight)
    }

    fn new(
        pack: &VerifiedPack,
        backend: GgmlCpuGraphBackend,
        threads: Option<usize>,
    ) -> Result<Self, String> {
        if !pack.proves_asr_family("gigaam", "gigaam") {
            return Err("verified pack is not GigaAM".into());
        }
        let variant = variant(pack)?;
        let mut config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend);
        // Keep encoder and both heads on the resolved backend without CPU fallback.
        config.use_scheduler = false;
        config.n_threads = threads.or(config.n_threads);
        let offline_rnnt_threads = OfflineRnntThreads::select(
            backend,
            variant,
            threads.is_some()
                || crate::models::graph_runtime_config::has_explicit_thread_override(),
            config.n_threads,
            std::thread::available_parallelism().ok().map(|n| n.get()),
        );
        config.set_graph_node_capacity(32768);
        // Declare the runner before either arena: on any later build failure,
        // local reverse-drop order destroys arenas before their backend.
        let runner = RefCell::new(
            GgmlCpuGraphRunner::new_bounded_direct(config).map_err(|e| e.to_string())?,
        );
        let encoder = {
            let runner = runner
                .try_borrow()
                .map_err(|_| "GigaAM shared runner already in use".to_string())?;
            EncoderWeights::load(pack, variant, &runner)?
        };
        let head_variant = match variant {
            SourceVariant::Ctc => HeadVariant::Ctc,
            SourceVariant::Rnnt => HeadVariant::Rnnt,
        };
        let heads = load_verified_heads(pack, head_variant, &runner)?;
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM owner construction canceled".into());
        }
        Ok(Self {
            variant: head_variant,
            encoder,
            heads,
            runner,
            offline_rnnt_threads,
        })
    }
}

pub(super) struct RuntimePool {
    pool: AdmittedPinnedRuntimeActorCheckoutPool<RuntimeKey, RuntimeOwner>,
}
impl Default for RuntimePool {
    fn default() -> Self {
        Self {
            pool: AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-gigaam-owner",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    4,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    4,
                ),
            ),
        }
    }
}
impl RuntimePool {
    pub(super) fn checkout(
        &self,
        pack: &VerifiedPack,
        lane: &ExecutionLaneKey,
        backend: GgmlCpuGraphBackend,
        threads: Option<usize>,
    ) -> Result<RuntimeCheckout, String> {
        if !pack.proves_asr_family("gigaam", "gigaam") || lane.backend() != backend {
            return Err("GigaAM proof or execution lane mismatch".into());
        }
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM checkout canceled".into());
        }
        let scope = crate::models::native_execution_services::current_native_execution_scope_id()
            .ok_or("missing GigaAM execution scope")?;
        if crate::models::native_execution_services::current_native_execution_memory_broker()
            .is_none()
        {
            return Err("GigaAM checkout requires a scoped broker".into());
        }
        let _lane = install_resolved_execution_lane(lane.clone());
        let key = (
            PackContentKey::for_runtime_source(pack.preflight().runtime_source()),
            lane.clone(),
            threads,
            scope,
        );
        self.pool.checkout_dynamic_or_try_build_with(
            key,
            // The worker owns the struct inline. Its payloads are all separately
            // admitted before allocation, not re-reserved by the cache.
            || Ok((0, pack.clone())),
            move |pack| {
                let owner = RuntimeOwner::new(&pack, backend, threads)?;
                SystemMemoryOwner::without_allocation(owner)
                    .with_dynamic_nested_host_cache_weight(RuntimeOwner::nested_host_cache_weight)
            },
            |e| e.to_string(),
        )
    }

    pub(super) fn clear(&self) {
        self.pool.clear();
    }

    pub(super) fn evict(&self, content_id: &str) {
        self.pool
            .evict_where(|(key, _, _, _)| key.pack_content_id == content_id);
    }
}

impl RuntimeOwner {
    /// Keep both histories and all predictor state on the owner thread. The
    /// caller only sees borrowed emissions after every valid frame succeeds.
    pub(super) fn offline_dual<T, O>(
        &mut self,
        features: &[f32],
        frames: usize,
        valid: usize,
        limit: super::stream_limit::StreamBatchLimit,
        tokenizers: super::decode::DualHeads<T>,
        finish: impl FnOnce(
            super::decode::DualHeads<super::publication::Emissions<'_, T>>,
        ) -> Result<O, String>,
    ) -> Result<O, String> {
        let decode =
            || self.offline_dual_with_runner(features, frames, valid, limit, tokenizers, finish);
        match self.offline_rnnt_threads {
            Some(threads) => threads.run(&self.runner, decode),
            None => decode(),
        }
    }

    fn offline_dual_with_runner<T, O>(
        &self,
        features: &[f32],
        frames: usize,
        valid: usize,
        limit: super::stream_limit::StreamBatchLimit,
        tokenizers: super::decode::DualHeads<T>,
        finish: impl FnOnce(
            super::decode::DualHeads<super::publication::Emissions<'_, T>>,
        ) -> Result<O, String>,
    ) -> Result<O, String> {
        use super::decode::DualHeads;
        use super::frame_execution::{
            CtcFrameHead, RnntBinding, RnntFrameHead, append_ctc_dual_batch,
            append_rnnt_dual_batch, append_rnnt_offline_batch,
        };
        let encoded = self.encode_offline(features, frames, valid, limit)?;
        let (variant, weights, runner) = self.head_parts();
        let d = variant.dimensions();
        let n = valid
            .div_ceil(4)
            .checked_mul(d.encoder)
            .ok_or("encoder length overflow")?;
        let rows = encoded.get(..n).ok_or("missing valid encoder frames")?;
        let output = match variant {
            HeadVariant::Ctc => {
                let bind = |prefix, classes, tokenizer| {
                    CtcFrameHead::new(
                        weights,
                        runner,
                        prefix,
                        d.encoder,
                        classes,
                        tokenizer,
                        classes - 1,
                    )
                };
                let heads = DualHeads {
                    raw: bind("raw.", d.raw_classes, tokenizers.raw)?,
                    e2e: bind("e2e.", d.e2e_classes, tokenizers.e2e)?,
                };
                let heads = append_ctc_dual_batch(heads, rows, d.encoder)?;
                finish(DualHeads {
                    raw: heads.raw.decoder.emissions(),
                    e2e: heads.e2e.decoder.emissions(),
                })?
            }
            HeadVariant::Rnnt => {
                let bind = |prefix, classes, tokenizer| {
                    let binding = RnntBinding::new(
                        weights, runner, prefix, d.encoder, d.hidden, d.joint, classes,
                    )?;
                    RnntFrameHead::new(binding, tokenizer, classes - 1)
                };
                let heads = DualHeads {
                    raw: bind("raw.", d.raw_classes, tokenizers.raw)?,
                    e2e: bind("e2e.", d.e2e_classes, tokenizers.e2e)?,
                };
                let cpu = runner.borrow().backend_kind() == GgmlCpuGraphBackend::Cpu;
                let heads = if cpu {
                    append_rnnt_offline_batch(heads, rows, d.encoder)?
                } else {
                    append_rnnt_dual_batch(heads, rows, d.encoder)?
                };
                finish(DualHeads {
                    raw: heads.raw.decoder.emissions(),
                    e2e: heads.e2e.decoder.emissions(),
                })?
            }
        };
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM dual-head execution canceled".into());
        }
        Ok(output)
    }

    /// `features` are frame-major log-mel values.
    pub(super) fn encode_offline(
        &self,
        features: &[f32],
        frames: usize,
        valid_frames: usize,
        limit: super::stream_limit::StreamBatchLimit,
    ) -> Result<SystemMemoryOwner<Vec<f32>>, String> {
        if crate::models::native_execution_services::current_native_execution_memory_broker()
            .is_none()
        {
            return Err("GigaAM encoder requires an injected broker".into());
        }
        if frames == 0
            || valid_frames == 0
            || valid_frames > frames
            || frames > limit.feature_frames()
            || frames.checked_mul(64) != Some(features.len())
            || features.iter().any(|v| !v.is_finite())
        {
            return Err("invalid GigaAM offline feature envelope".into());
        }
        let encoder_frames = frames.div_ceil(4);
        let padded = encoder_frames
            .checked_add(encoder_frames % 2)
            .ok_or("encoder frame overflow")?;
        if padded > 10_000 {
            return Err("GigaAM offline RoPE limit exceeded".into());
        }
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM encode canceled".into());
        }
        let n = encoder_frames
            .checked_mul(768)
            .ok_or("GigaAM output overflow")?;
        let mut result = super::graph_readback::admit_graph_readback(n)?;
        let mut runner = self
            .runner
            .try_borrow_mut()
            .map_err(|_| "GigaAM shared runner already in use".to_string())?;
        let mut graph = runner.try_start_graph().map_err(|e| e.to_string())?;
        let input = graph
            .new_tensor_2d_f32(64, frames, "GigaAM features")
            .map_err(|e| e.to_string())?;
        let one = graph
            .new_tensor_1d_f32(1, "GigaAM one")
            .map_err(|e| e.to_string())?;
        graph.set_input(input).map_err(|e| e.to_string())?;
        graph.set_input(one).map_err(|e| e.to_string())?;
        let [s0, s1, s2] = self.encoder.stacks(&graph, [padded, padded / 2, padded])?;
        let a = s0.view();
        let b = s1.view();
        let c = s2.view();
        let output = super::frontend_graph::offline_logmel_encoder(
            &graph,
            input,
            one,
            self.encoder.frontend()?,
            frames,
            valid_frames,
            [&a, &b, &c],
            self.encoder.output_scale,
            self.encoder.output_eps,
        )
        .map_err(|e| e.to_string())?;
        prepare_offline_encoder_upload(&mut graph, output, one)?;
        graph
            .set_f32_slice(input, features, "GigaAM features")
            .map_err(|e| e.to_string())?;
        graph
            .set_f32_slice(one, &[1.0], "GigaAM one")
            .map_err(|e| e.to_string())?;
        graph
            .compute_outputs_into_f32(&mut [(output, result.as_mut_slice())])
            .map_err(|e| e.to_string())?;
        if crate::ggml_runtime::thread_job_cancel_requested()
            || result.iter().any(|v| !v.is_finite())
        {
            return Err("canceled or invalid GigaAM encoder output".into());
        }
        Ok(result)
    }
}

fn prepare_offline_encoder_upload<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    output: GgmlCpuTensor<'a>,
    one: GgmlCpuTensor<'a>,
) -> Result<(), String> {
    graph.set_output(output).map_err(|e| e.to_string())?;
    if graph.backend_kind() == GgmlCpuGraphBackend::Cpu {
        // The wide encoder uses liveness-based scratch, not the decoder's
        // retained step arena. The scalar upload must also work on the SiLU
        // path, where the scalar is not an ancestor of the output.
        graph
            .prepare_one_shot_outputs_for_upload(&[output, one])
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::topology::InvocationEnvelope;
    use crate::ggml_runtime::{
        GgufWriteValue, load_runtime_source_metadata_and_tensor_index, write_gguf_file_v0,
    };
    use crate::models::gigaam::package_import::for_each_native_source_tensor;
    use crate::models::local_source_import::SafetensorsFile;
    use std::{collections::BTreeMap, num::NonZeroU32, path::PathBuf};

    #[test]
    fn offline_encoder_upload_reuses_scratch_without_retaining_a_step_arena() {
        use crate::device::execution_memory::MemoryDomainKey;
        use crate::models::native_execution_services::{
            install_native_execution_services, test_native_execution_services,
        };
        let services = test_native_execution_services();
        let _scope = install_native_execution_services(&services);
        let broker = services.memory_broker();
        let domain = MemoryDomainKey::SystemMemory;
        let mut runner =
            GgmlCpuGraphRunner::new_bounded_direct(GgmlCpuGraphConfig::conservative_default())
                .unwrap();
        // The shorter second graph can reuse metadata, not the first graph's
        // scratch. The unreferenced scalar is still an upload target.
        for values in [&[2.0, 3.0, -2.0][..], &[4.0][..]] {
            let mut graph = runner.try_start_graph().unwrap();
            let input = graph.new_tensor_1d_f32(values.len(), "input").unwrap();
            let one = graph.new_tensor_1d_f32(1, "unused scalar").unwrap();
            graph.set_input(input).unwrap();
            graph.set_input(one).unwrap();
            let squares = graph.mul(input, input).unwrap();
            let output = graph.add(squares, input).unwrap();
            let before = broker.usage(&domain).committed_bytes;
            prepare_offline_encoder_upload(&mut graph, output, one).unwrap();
            assert!(graph.prepared_direct_graph_allocation_bytes().unwrap() > 0);
            assert!(broker.usage(&domain).committed_bytes > before);
            graph.set_f32_slice(input, values, "input").unwrap();
            graph.set_f32_slice(one, &[1.0], "unused scalar").unwrap();
            assert_eq!(
                graph.compute_output_f32(output, values.len()).unwrap(),
                values.iter().map(|v| v * v + v).collect::<Vec<_>>()
            );
            drop(graph);
            assert_eq!(broker.usage(&domain).committed_bytes, before);
        }
    }

    #[test]
    fn offline_rnnt_thread_budget_only_raises_the_implicit_cpu_default() {
        use GgmlCpuGraphBackend::{Cpu, Metal};
        use SourceVariant::{Ctc, Rnnt};
        let select = OfflineRnntThreads::select;
        for (available, regular, offline) in [(4, 3, 4), (8, 6, 8), (10, 7, 8)] {
            assert_eq!(
                select(Cpu, Rnnt, false, Some(regular), Some(available)),
                Some(OfflineRnntThreads { regular, offline })
            );
        }
        assert_eq!(select(Cpu, Rnnt, false, Some(8), Some(12)), None);
        assert_eq!(select(Cpu, Rnnt, false, Some(12), Some(16)), None);
        assert_eq!(select(Cpu, Rnnt, false, Some(3), None), None);
        assert_eq!(select(Cpu, Rnnt, true, Some(3), Some(8)), None);
        assert_eq!(select(Cpu, Ctc, false, Some(3), Some(8)), None);
        assert_eq!(select(Metal, Rnnt, false, Some(3), Some(8)), None);
    }

    #[test]
    fn offline_rnnt_thread_budget_restores_regular_on_success_and_error() {
        use crate::models::graph_runtime_config::install_request_inference_threads_override;
        use crate::models::native_execution_services::{
            install_native_execution_services, test_native_execution_services,
        };
        let services = test_native_execution_services();
        let _scope = install_native_execution_services(&services);
        let runner = RefCell::new(
            GgmlCpuGraphRunner::new_bounded_direct(GgmlCpuGraphConfig {
                n_threads: Some(2),
                ..GgmlCpuGraphConfig::conservative_default()
            })
            .unwrap(),
        );
        let threads = OfflineRnntThreads {
            regular: 2,
            offline: 4,
        };
        let applied = || runner.borrow().applied_cpu_threads_for_test();
        let compute = || {
            assert_eq!(
                runner.borrow_mut().compute_add_f32(&[2.], &[3.]).unwrap(),
                [5.]
            );
        };
        for result in [Ok(()), Err("canceled".to_owned())] {
            assert_eq!(
                threads.run(&runner, || {
                    compute();
                    assert_eq!(applied(), 4);
                    result.clone()
                }),
                result
            );
            assert_eq!(applied(), 2);
        }
        {
            let _override = install_request_inference_threads_override(Some(1));
            threads
                .run(&runner, || {
                    assert_eq!(
                        applied(),
                        2,
                        "offline policy must not write around an override"
                    );
                    compute();
                    assert_eq!(applied(), 1);
                    Ok(())
                })
                .unwrap();
        }
        compute();
        assert_eq!(applied(), 2, "next request sees the unchanged baseline");
    }

    #[test]
    fn owner_checkout_requires_service_root_before_model_build() {
        use crate::ggml_runtime::{GgufWriteTensor, GgufWriteTensorType};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("candidate.oasr");
        write_gguf_file_v0(
            &path,
            &BTreeMap::new(),
            &[GgufWriteTensor {
                name: "test".into(),
                dims: vec![1],
                tensor_type: GgufWriteTensorType::F32,
                data: 0f32.to_le_bytes().to_vec(),
            }],
        )
        .unwrap();
        let preflight = load_runtime_source_metadata_and_tensor_index(&path).unwrap();
        let pack = VerifiedPack::from_unverified_preflight_and_route_for_test(
            preflight, "gigaam", "gigaam",
        );
        for backend in [
            GgmlCpuGraphBackend::Cpu,
            GgmlCpuGraphBackend::Metal,
            GgmlCpuGraphBackend::Gpu,
        ] {
            let lane = ExecutionLaneKey::unscoped_for_backend(backend);
            let error = RuntimePool::default()
                .checkout(&pack, &lane, backend, Some(1))
                .err()
                .expect("unscoped actor admitted");
            assert!(error.contains("missing GigaAM execution scope"), "{error}");
            if backend.is_gpu_class() {
                let mismatch = RuntimePool::default()
                    .checkout(&pack, &lane, GgmlCpuGraphBackend::Cpu, Some(1))
                    .err()
                    .expect("device lane downgraded to CPU");
                assert!(mismatch.contains("execution lane mismatch"), "{mismatch}");
            }
        }
    }

    fn owner_test_lane(backend: GgmlCpuGraphBackend) -> ExecutionLaneKey {
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        if backend == GgmlCpuGraphBackend::Metal {
            use crate::device::execution_policy::{
                AcceleratedDeviceConstraint, ExecutionIntent, ExecutionPolicyResolver,
            };
            use crate::device::execution_route::{
                ExecutionProvider, enumerate_compute_devices_from_ggml,
            };
            let inventory = enumerate_compute_devices_from_ggml(&crate::ggml_available_devices());
            let descriptor = super::super::architecture::architecture_descriptor();
            let plan = DefaultExecutionPolicyResolver
                .resolve(
                    ExecutionIntent::ConstrainedAcceleratedOnly(
                        AcceleratedDeviceConstraint::Provider(ExecutionProvider::Metal),
                    ),
                    descriptor.optimization_contract.auto_gpu_policy,
                    descriptor.execution_contract.execution_capabilities,
                    &inventory,
                )
                .unwrap();
            ExecutionLaneKey::from_candidate(plan.candidates().first().unwrap(), backend).unwrap()
        } else {
            ExecutionLaneKey::unscoped_for_backend(backend)
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_metal_graph_requires_headroom_and_refunds_on_actor_exit() {
        use crate::device::execution_memory::{
            DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
        };
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        use crate::models::native_execution_services::{
            NativeExecutionServices, install_native_execution_services,
        };
        use std::sync::Arc;
        let domain = MemoryDomainKey::SystemMemory;
        for headroom in [0, DeviceMemoryPolicy::default().minimum_headroom_bytes] {
            let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
                minimum_headroom_bytes: headroom,
                ..Default::default()
            }));
            let worker_broker = Arc::clone(&broker);
            // Mirror the actor's thread-local device-cache lifetime.
            std::thread::spawn(move || {
                let services = NativeExecutionServices::new_with_broker(
                    Arc::new(DefaultExecutionPolicyResolver),
                    worker_broker,
                )
                .unwrap();
                let _scope = install_native_execution_services(&services);
                let backend = GgmlCpuGraphBackend::Metal;
                let _lane = install_resolved_execution_lane(owner_test_lane(backend));
                let mut scheduled =
                    GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend);
                scheduled.use_scheduler = true;
                assert!(GgmlCpuGraphRunner::new_bounded_direct(scheduled).is_err());
                let mut config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend);
                config.use_scheduler = false;
                let mut runner = GgmlCpuGraphRunner::new_bounded_direct(config).unwrap();
                assert_eq!(runner.backend_kind(), backend);
                assert!(!runner.uses_scheduler());
                let output = runner.compute_add_f32(&[1., 2.], &[3., 4.]);
                if headroom == 0 {
                    let error = output.unwrap_err().to_string();
                    assert!(error.contains("headroom"), "{error}");
                } else {
                    assert_eq!(output.unwrap(), vec![4., 6.]);
                    let mut weight =
                        crate::models::system_memory_owner::NestedHostCacheWeight::default();
                    runner.add_direct_graph_cache_weight(&mut weight).unwrap();
                    let usage = services
                        .memory_broker()
                        .usage(&MemoryDomainKey::SystemMemory);
                    assert_eq!(usage.pending_bytes, 0);
                    assert_eq!(usage.committed_bytes, weight.bytes());
                }
            })
            .join()
            .unwrap();
            assert_eq!(broker.usage(&domain), Default::default());
        }
    }

    /// The checkpoint fixture uses a test route, not a release pack proof.
    #[test]
    #[ignore = "requires isolated candidate CPU or Metal plugin, official weights and reference"]
    fn official_encoder_arena_checkout_matches_reference_and_reuses_owner() {
        let path = PathBuf::from(std::env::var_os("GIGAAM_OWNER_CHECKPOINT").unwrap());
        let reference = PathBuf::from(std::env::var_os("GIGAAM_OWNER_REFERENCE").unwrap());
        let variant = match std::env::var("GIGAAM_OWNER_VARIANT").unwrap().as_str() {
            "ctc" => SourceVariant::Ctc,
            "rnnt" => SourceVariant::Rnnt,
            _ => panic!("variant"),
        };
        let file = SafetensorsFile::open(path).unwrap();
        let mut tensors = Vec::new();
        for_each_native_source_tensor(&file, variant, |t| {
            tensors.push(t);
            Ok(())
        })
        .unwrap();
        let dir = tempfile::tempdir_in(std::env::current_dir().unwrap()).unwrap();
        let output = dir.path().join("candidate.oasr");
        let mut metadata = BTreeMap::new();
        metadata.insert(
            super::super::package_import::META_STORAGE.into(),
            GgufWriteValue::String(crate::models::pack_quant::PackQuant::Fp16.label().into()),
        );
        metadata.insert(
            META_VARIANT.to_string(),
            GgufWriteValue::String(
                match variant {
                    SourceVariant::Ctc => "ctc",
                    SourceVariant::Rnnt => "rnnt",
                }
                .into(),
            ),
        );
        write_gguf_file_v0(&output, &metadata, &tensors).unwrap();
        drop(tensors);
        drop(file);
        let preflight = load_runtime_source_metadata_and_tensor_index(&output).unwrap();
        let pack = VerifiedPack::from_unverified_preflight_and_route_for_test(
            preflight, "gigaam", "gigaam",
        );
        let bytes = std::fs::read(reference.join("logmel.f32")).unwrap();
        let features: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("shape.json")).unwrap()).unwrap();
        let frames = meta["frames"].as_u64().unwrap() as usize;
        let valid = meta["valid_frames"].as_u64().unwrap_or(frames as u64) as usize;
        let limit = super::super::stream_limit::StreamBatchLimit::from_invocation(
            4,
            InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), frames * 160).unwrap(),
        )
        .unwrap();
        let backend = match std::env::var("GIGAAM_OWNER_BACKEND").as_deref() {
            Ok("cpu") | Err(std::env::VarError::NotPresent) => GgmlCpuGraphBackend::Cpu,
            Ok("metal") => GgmlCpuGraphBackend::Metal,
            other => panic!("unsupported owner test backend: {other:?}"),
        };
        let lane = owner_test_lane(backend);
        use crate::device::execution_memory::{
            DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
        };
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        use crate::models::native_execution_services::{
            NativeExecutionServices, install_native_execution_services,
        };
        use std::sync::Arc;
        let services = |maximum_owned_basis_points, headroom| {
            NativeExecutionServices::new_with_broker(
                Arc::new(DefaultExecutionPolicyResolver),
                Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
                    maximum_owned_basis_points,
                    minimum_headroom_bytes: headroom,
                })),
            )
            .unwrap()
        };
        let domain = MemoryDomainKey::SystemMemory;
        let pool = Arc::new(RuntimePool::default());
        {
            let low = services(10_000, u64::MAX);
            let _scope = install_native_execution_services(&low);
            let failure = pool
                .checkout(&pack, &lane, lane.backend(), Some(4))
                .err()
                .expect("budget must reject");
            assert!(
                failure.contains("memory") || failure.contains("capacity"),
                "{failure}"
            );
            assert_eq!(pool.pool.usage_for_test(), (0, 0));
            assert_eq!(low.memory_broker().usage(&domain), Default::default());
        }
        // Permit runner metadata and both descriptor passes, but not the
        // encoder weight buffer. A partially built actor must refund everything.
        let total = crate::host::host_total_memory_bytes().unwrap();
        let basis = (64_u64 * 1024 * 1024 * 10_000 / total).clamp(1, 10_000) as u16;
        {
            let low = services(basis, 0);
            let _scope = install_native_execution_services(&low);
            let err = pool
                .checkout(&pack, &lane, lane.backend(), Some(4))
                .err()
                .expect("real weight buffer must exceed budget");
            let operation = if backend.is_gpu_class() {
                "context-buffer"
            } else {
                "cpu-arena-buffer"
            };
            assert!(err.contains(operation), "{err}");
            assert_eq!(pool.pool.usage_for_test(), (0, 0));
            assert_eq!(low.memory_broker().usage(&domain), Default::default());
        }
        let make_services = services;
        let services = make_services(10_000, DeviceMemoryPolicy::default().minimum_headroom_bytes);
        let _scope = install_native_execution_services(&services);
        let broker = services.memory_broker();
        let _execution_lane = install_resolved_execution_lane(lane.clone());
        let run = || {
            let actor = pool
                .checkout(&pack, &lane, lane.backend(), Some(4))
                .unwrap();
            let input = super::super::graph_host::admit_graph_host_copy(&features).unwrap();
            actor
                .call_mut_fallible(move |owner| {
                    Ok::<_, String>((
                        {
                            assert_eq!(owner.runner.get_mut().backend_kind(), backend);
                            std::thread::current().id()
                        },
                        owner.encode_offline(&input, frames, valid, limit)?,
                    ))
                })
                .unwrap()
                .unwrap()
        };
        let (first_thread, first) = run();
        let (second_thread, second) = run();
        assert_eq!(first_thread, second_thread);
        assert_eq!(first.as_slice(), second.as_slice());
        let bytes = std::fs::read(reference.join("encoder.f32")).unwrap();
        let expected: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(first.len(), expected.len());
        let max = first
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0_f32, f32::max);
        eprintln!("GigaAM owner reference max_abs_error={max}");
        assert!(max < 0.0005, "encoder error {max}");
        drop(first);
        drop(second);
        let (idle, retained) = pool.pool.usage_for_test();
        assert_eq!(idle, 1);
        assert_eq!(retained, broker.usage(&domain).committed_bytes);
        {
            let low = make_services(10_000, u64::MAX);
            let _low_scope = install_native_execution_services(&low);
            let error = pool
                .checkout(&pack, &lane, lane.backend(), Some(4))
                .err()
                .expect("warm actor crossed broker roots");
            assert!(
                error.contains("memory") || error.contains("capacity"),
                "{error}"
            );
            assert_eq!(low.memory_broker().usage(&domain), Default::default());
            assert_eq!(pool.pool.usage_for_test(), (1, retained));
            assert_eq!(broker.usage(&domain).committed_bytes, retained);
            eprintln!("warm owner rejected under second broker; original lease unchanged");
        }
        let kind = std::env::var("GIGAAM_OWNER_VARIANT").unwrap();
        let refs: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                PathBuf::from(std::env::var_os("GIGAAM_FRAME_REFERENCE").unwrap())
                    .join(format!("{kind}-reference.json")),
            )
            .unwrap(),
        )
        .unwrap();
        // No partial head state or output escapes the actor on failure.
        let input = super::super::graph_host::admit_graph_host_copy(&features).unwrap();
        let actor = pool
            .checkout(&pack, &lane, lane.backend(), Some(4))
            .unwrap();
        actor
            .call_mut_fallible(move |owner| -> Result<(), String> {
                let check = |name: &str, log: super::super::publication::Emissions<'_, ()>| {
                    let expected = refs[name]["tokens"].as_array().unwrap();
                    assert!(
                        log.closed
                            .iter()
                            .copied()
                            .chain(log.open)
                            .map(u64::from)
                            .eq(expected.iter().map(|v| v.as_u64().unwrap())),
                        "{name} token mismatch"
                    );
                };
                owner.offline_dual(
                    &input,
                    frames,
                    valid,
                    limit,
                    super::super::decode::DualHeads { raw: (), e2e: () },
                    |logs| {
                        check("raw", logs.raw);
                        check("e2e", logs.e2e);
                        Ok(())
                    },
                )
            })
            .unwrap()
            .unwrap();
        drop(actor);
        if let Some(stream_dir) = std::env::var_os("GIGAAM_OWNER_STREAM_REFERENCE") {
            let root = PathBuf::from(stream_dir);
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(root.join("shape.json")).unwrap()).unwrap();
            let chunk = meta["chunk"].as_u64().unwrap() as usize;
            let steps = meta["steps"].as_array().unwrap();
            let read = |path: &std::path::Path| -> Vec<f32> {
                let bytes = std::fs::read(path).unwrap();
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect()
            };
            let stream_features = read(&root.join("logmel.f32"));
            let mut offset = 0;
            let mut blocks = Vec::new();
            let mut max_batch = 0;
            for (i, step) in steps.iter().enumerate() {
                let valid = step["valid_input"].as_u64().unwrap() as usize;
                let batch = step["batch_input"].as_u64().unwrap() as usize;
                let end = offset + valid * 64;
                let mut block = stream_features[offset..end].to_vec();
                block.resize(batch * 64, 0.);
                offset = end;
                max_batch = max_batch.max(batch);
                let all = read(&root.join(format!("{i:04}.f32")));
                let span = step["fields"]["encoded"].as_array().unwrap();
                let start = span[0].as_u64().unwrap() as usize;
                let length = span[1].as_u64().unwrap() as usize;
                blocks.push((
                    block,
                    valid,
                    i + 1 == steps.len(),
                    all[start..start + length].to_vec(),
                ));
            }
            assert_eq!(offset, stream_features.len());
            let stream_limit = super::super::stream_limit::StreamBatchLimit::from_invocation(
                chunk,
                InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), max_batch * 160).unwrap(),
            )
            .unwrap();
            let actor = pool
                .checkout(&pack, &lane, lane.backend(), Some(4))
                .unwrap();
            let stream_error = actor
                .call_mut_fallible(move |owner| -> Result<f32, String> {
                    let mut state = super::super::stream_state::StreamState::new(stream_limit)
                        .map_err(|e| format!("{e:?}"))?;
                    // A rejected packet must not advance any state.
                    if owner
                        .encode_stream_batch(&mut state, stream_limit, &[0.], 1, false)
                        .is_ok()
                        || state.position() != 0
                    {
                        return Err("invalid packet changed streaming state".into());
                    }
                    {
                        use std::sync::{Arc, atomic::AtomicBool};
                        let cancel = Arc::new(AtomicBool::new(true));
                        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&cancel);
                        let block = vec![0.; chunk * 4 * 64];
                        if owner
                            .encode_stream_batch(&mut state, stream_limit, &block, chunk * 4, false)
                            .is_ok()
                            || state.position() != 0
                            || state.finished()
                        {
                            return Err("canceled packet changed streaming state".into());
                        }
                    }
                    let mut max = 0_f32;
                    for (block, valid, final_block, expected) in blocks {
                        let actual = owner.encode_stream_batch(
                            &mut state,
                            stream_limit,
                            &block,
                            valid,
                            final_block,
                        )?;
                        if actual.len() != expected.len() {
                            return Err("stream output length mismatch".into());
                        }
                        max = max.max(
                            actual
                                .iter()
                                .zip(expected)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0_f32, f32::max),
                        );
                    }
                    if !state.finished() {
                        return Err("stream did not finish".into());
                    }
                    Ok(max)
                })
                .unwrap()
                .unwrap();
            eprintln!("GigaAM owner streaming max_abs_error={stream_error}");
            assert!(stream_error < 0.003, "stream encoder error {stream_error}");
        }
        let (idle, retained) = pool.pool.usage_for_test();
        assert_eq!(idle, 1);
        assert_eq!(retained, broker.usage(&domain).committed_bytes);
        let actor = pool
            .checkout(&pack, &lane, lane.backend(), Some(4))
            .unwrap();
        let evict_pool = Arc::clone(&pool);
        let evict_id = pack.content_id().to_owned();
        let evict_broker = Arc::clone(broker);
        let input = super::super::graph_host::admit_graph_host_copy(&features).unwrap();
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&cancel);
        let result = actor
            .call_mut_fallible(move |owner| {
                // Invalidate this checkout while the worker owns both arenas.
                // Eviction must not refund any live reservation or return an
                // invalidated actor to the idle pool after cancellation.
                evict_pool.evict(&evict_id);
                assert!(
                    evict_broker
                        .usage(&MemoryDomainKey::SystemMemory)
                        .committed_bytes
                        >= retained
                );
                crate::ggml_runtime::cancel_after_native_polls_for_test(4);
                owner.encode_offline(&input, frames, valid, limit)
            })
            .unwrap();
        assert!(result.is_err());
        assert!(cancel.load(std::sync::atomic::Ordering::Acquire));
        drop(actor);
        assert_eq!(pool.pool.usage_for_test(), (0, 0));
        assert_eq!(broker.usage(&domain), Default::default());
        drop(_guard);
        for cancel_second in [false, true] {
            use std::sync::atomic::{AtomicBool, Ordering};
            let low = make_services(10_000, u64::MAX);
            let low_broker = Arc::clone(low.memory_broker());
            let cancel = Arc::new(AtomicBool::new(false));
            let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&cancel);
            let reached = Arc::new(AtomicBool::new(false));
            let marker = Arc::clone(&reached);
            let actor = pool
                .checkout(&pack, &lane, lane.backend(), Some(4))
                .unwrap();
            let input = super::super::graph_host::admit_graph_host_copy(&features).unwrap();
            let result = actor
                .call_mut_fallible(move |owner| {
                    super::super::frame_execution::BEFORE_SECOND_HEAD.set(Some(Box::new(
                        move || {
                            marker.store(true, Ordering::Release);
                            if cancel_second {
                                cancel.store(true, Ordering::Release);
                                None
                            } else {
                                Some(install_native_execution_services(&low))
                            }
                        },
                    )));
                    owner.offline_dual(
                        &input,
                        frames,
                        valid,
                        limit,
                        super::super::decode::DualHeads { raw: (), e2e: () },
                        |_| -> Result<(), String> { panic!("failed dual head published output") },
                    )
                })
                .unwrap();
            assert!(
                reached.load(Ordering::Acquire),
                "encoder or first head failed: {result:?}"
            );
            let error = result.unwrap_err();
            if cancel_second {
                assert!(error.contains("canceled"), "{error}");
            } else {
                assert!(
                    error.contains("memory") || error.contains("capacity"),
                    "{error}"
                );
            }
            drop(actor);
            assert_eq!(pool.pool.usage_for_test(), (0, 0));
            assert_eq!(broker.usage(&domain), Default::default());
            assert_eq!(low_broker.usage(&domain), Default::default());
            eprintln!(
                "second head rejected after real encoder and raw head; no publication or leases: {error}"
            );
        }
    }
}
