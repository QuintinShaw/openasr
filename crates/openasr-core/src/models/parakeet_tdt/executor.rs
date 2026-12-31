//! parakeet-tdt transcription core: frontend -> encoder graph (with in-graph
//! joint encoder projection) -> TDT greedy control -> detokenize. Qualified
//! offline CPU sessions, accelerated routes and explicit selection traces use
//! persistent predictor/joint graphs. Other CPU requests keep the scalar head.

use crate::models::fastconformer::parakeet::encoder_memory_topology;
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::api::backend::WordTimestamp;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
};
use crate::models::fastconformer::parakeet_frontend::ParakeetFrontend;
use crate::models::fastconformer::parakeet_tokenizer::ParakeetTokenizer;
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT, build_seq2seq_streaming_session,
};
use crate::models::model_executor::{ModelExecutor, ModelSession, ModelStages};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionError, SessionPoolLimits, SessionRequest,
    acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::parakeet_runtime_memory::{
    FastConformerSystemMemoryPlan, checked_sum, element_bytes, named_tensor_quote_bytes,
    plan_fastconformer_system_memory, tokenizer_quote_bytes,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::{NativeAsrSession, PARAKEET_TDT_GGML_ADAPTER_ID};

use super::device_decoder_graph::planned_retained_system_memory_bytes as device_decoder_quote_bytes;
use super::encoder_graph::ParakeetTdtEncoderGraph;
use super::encoder_weights::{
    ParakeetTdtLstmLayerWeights, load_parakeet_tdt_encoder_weights,
    load_parakeet_tdt_joint_weights, load_parakeet_tdt_predictor_weights,
};
use super::graph_config::{
    TdtHeadPlan, has_q8_encoder, parakeet_tdt_encoder_graph_config, supports_cpu_graph,
};
use super::greedy::{
    ParakeetTdtJoint, tdt_greedy_decode_with_backend, tdt_greedy_decode_with_progress,
};
use super::predictor::ParakeetTdtPredictor;
use super::runtime_contract::{
    ParakeetTdtExecutionMetadata, parse_parakeet_tdt_execution_metadata,
};

const PARAKEET_TDT_STREAMING_EXECUTOR_ID: &str = "parakeet-tdt-ggml-redecode-streaming-executor-v1";
const CPU_SESSIONS: usize = 2;

struct ParakeetTdtPreparedRuntime {
    graph: ParakeetTdtEncoderGraph,
    decoder: ParakeetTdtDecoderRuntime,
    retained: u64,
}

struct TdtModel {
    metadata: ParakeetTdtExecutionMetadata,
    tokenizer: ParakeetTokenizer,
    _residency: Option<PackWeightResidencyHandle>,
}

enum ParakeetTdtDecoderRuntime {
    Host(Box<ParakeetTdtHostDecoderRuntime>),
    Device,
}

struct ParakeetTdtHostDecoderRuntime {
    predictor: ParakeetTdtPredictor,
    joint: ParakeetTdtJoint,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParakeetTdtTranscription {
    pub text: String,
    pub words: Vec<WordTimestamp>,
}

fn encoder_memory_plan(
    tensor_index: &crate::GgufTensorIndex,
    metadata: ParakeetTdtExecutionMetadata,
) -> Result<FastConformerSystemMemoryPlan, SystemMemoryOwnerError> {
    plan_fastconformer_system_memory(
        tensor_index,
        encoder_memory_topology(metadata.n_layers, metadata.hidden_size),
    )
}

fn host_decoder_quote(
    tensor_index: &crate::GgufTensorIndex,
    metadata: ParakeetTdtExecutionMetadata,
) -> Result<(u64, u64), SystemMemoryOwnerError> {
    let predictor = parakeet_tdt_predictor_quote_bytes(tensor_index, metadata.pred_layers)?;
    let joint = checked_sum(
        [
            named_tensor_quote_bytes(tensor_index, "joint.pred.weight", true)?,
            named_tensor_quote_bytes(tensor_index, "joint.pred.bias", true)?,
            named_tensor_quote_bytes(tensor_index, "joint.out.weight", true)?,
            named_tensor_quote_bytes(tensor_index, "joint.out.bias", true)?,
        ],
        "parakeet-tdt quoted joint bytes",
    )?;
    Ok((predictor, joint))
}

fn parakeet_tdt_runtime_system_memory_quote(
    preflight: &GgufRuntimeSourcePreflight,
    metadata: ParakeetTdtExecutionMetadata,
    head: TdtHeadPlan,
) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
    let index = preflight.tensor_index();
    let plan = encoder_memory_plan(index, metadata)?;
    let (head_bytes, concurrent_bytes) = match head {
        TdtHeadPlan::Host => {
            let (predictor, joint) = host_decoder_quote(index, metadata)?;
            (
                checked_sum([predictor, joint], "parakeet-tdt host head")?,
                0,
            )
        }
        TdtHeadPlan::Graph { resident, .. } => {
            let bytes = device_decoder_quote_bytes(metadata, resident).map_err(|reason| {
                SystemMemoryOwnerError::capacity_failure(
                    "parakeet_tdt_device_decoder_quote",
                    reason,
                )
            })?;
            (bytes, bytes)
        }
    };
    let retained = checked_sum(
        [plan.graph_retained_bytes, head_bytes],
        "parakeet-tdt retained runtime",
    )?;
    let peak = checked_sum(
        [plan.build_peak_bytes, concurrent_bytes],
        "parakeet-tdt peak runtime",
    )?
    .max(retained);
    SystemMemoryAllocationQuote::new(
        format!(
            "parakeet-tdt-runtime:{}",
            preflight.runtime_source().content_id()
        ),
        peak,
        retained,
    )
}

fn parakeet_tdt_predictor_quote_bytes(
    tensor_index: &crate::GgufTensorIndex,
    pred_layers: usize,
) -> Result<u64, SystemMemoryOwnerError> {
    let mut values = vec![named_tensor_quote_bytes(
        tensor_index,
        "dec.embed.weight",
        true,
    )?];
    values.push(element_bytes::<ParakeetTdtLstmLayerWeights>(
        pred_layers,
        "parakeet-tdt predictor layer descriptors",
    )?);
    for layer in 0..pred_layers {
        for suffix in ["w_ih", "w_hh", "b_ih", "b_hh"] {
            values.push(named_tensor_quote_bytes(
                tensor_index,
                &format!("dec.lstm.{layer}.{suffix}"),
                true,
            )?);
        }
    }
    checked_sum(values, "parakeet-tdt quoted predictor bytes")
}

impl ParakeetTdtPreparedRuntime {
    fn transcribe(
        &mut self,
        model: &TdtModel,
        samples: &[f32],
        word_timestamps: bool,
        is_canceled: &dyn Fn() -> bool,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    ) -> Result<ParakeetTdtTranscription, String> {
        let frontend = ParakeetFrontend::with_n_mels(model.metadata.n_mels);
        let features = frontend
            .features_from_samples(samples)
            .map_err(|e| e.to_string())?;
        let output = self.graph.encode(&features).map_err(|e| e.to_string())?;
        drop(features); // Release the mel buffer before predictor/joint execution.
        if output.joint_hidden != model.metadata.joint_hidden {
            return Err(format!(
                "parakeet-tdt encoder emitted joint width {}, metadata declares {}",
                output.joint_hidden, model.metadata.joint_hidden
            ));
        }
        let emitted = match &self.decoder {
            ParakeetTdtDecoderRuntime::Host(host) => tdt_greedy_decode_with_progress(
                &output.features,
                output.frame_count,
                &model.metadata,
                &host.predictor,
                &host.joint,
                is_canceled,
                decode_work_progress,
            )?,
            ParakeetTdtDecoderRuntime::Device => {
                let decoder = self.graph.device_decoder_mut().ok_or_else(|| {
                    "parakeet-tdt accelerated runtime lost its device decoder".to_string()
                })?;
                tdt_greedy_decode_with_backend(
                    &output.features,
                    output.frame_count,
                    &model.metadata,
                    decoder,
                    is_canceled,
                    decode_work_progress,
                )?
            }
        };
        let token_ids: Vec<u32> = emitted.iter().map(|token| token.token_id).collect();
        let text = model.tokenizer.decode(&token_ids)?;
        let words = if word_timestamps {
            model.tokenizer.word_timestamps_from_emitted(
                &emitted,
                samples.len() as f32 / 16_000.0_f32,
                output.frame_count,
            )?
        } else {
            Vec::new()
        };
        Ok(ParakeetTdtTranscription { text, words })
    }
}

impl HostNeutralPreparedRuntime for LoadedModel<TdtModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity =
            |reason: String| SystemMemoryOwnerError::capacity_failure("parakeet_tdt_model", reason);
        let retained = checked_sum(
            [
                Self::binding_bytes(context.metadata, context.tensor_index, content_id)
                    .map_err(capacity)?,
                tokenizer_quote_bytes(context.metadata, "parakeet-tdt")?,
            ],
            "parakeet-tdt model",
        )?;
        SystemMemoryAllocationQuote::new(
            format!("parakeet-tdt-model:{content_id}"),
            retained,
            retained,
        )
    }
}

impl SystemMemoryMaterialization for LoadedModel<TdtModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let preflight = &self.preflight;
        checked_sum(
            [
                Self::binding_bytes(
                    &preflight.metadata,
                    &preflight.tensor_index,
                    preflight.runtime_source.content_id(),
                )?,
                self.tokenizer.retained_system_memory_bytes()?,
            ],
            "parakeet-tdt measured model",
        )
        .map_err(|error| error.to_string())
    }
}

#[derive(Debug, thiserror::Error)]
enum TdtError {
    #[error("{0}")]
    Runtime(String),
    #[error(transparent)]
    Session(#[from] SessionError),
}

impl From<String> for TdtError {
    fn from(reason: String) -> Self {
        Self::Runtime(reason)
    }
}

struct ParakeetStages {
    config: GgmlCpuGraphConfig,
    metadata: ParakeetTdtExecutionMetadata,
    head: TdtHeadPlan,
    f16_glu: bool,
}

impl ParakeetStages {
    fn new(
        proof: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, String> {
        let config = parakeet_tdt_encoder_graph_config(backend);
        let metadata =
            parse_parakeet_tdt_execution_metadata(proof.metadata()).map_err(|e| e.to_string())?;
        let mut head = TdtHeadPlan::for_request(config, has_q8_encoder(proof.tensor_index()))?;
        let f16_glu = head == TdtHeadPlan::Host
            && config.use_scheduler
            && supports_cpu_graph(proof.tensor_index());
        if f16_glu {
            // Keep the qualified CPU file graph for both file and live snapshots.
            head = TdtHeadPlan::Graph {
                resident: false,
                trace: false,
            };
        }
        Ok(Self {
            config,
            metadata,
            head,
            f16_glu,
        })
    }

    fn cpu(&self, resolved: ResolvedFamilyRuntimeInput) -> Option<[GgmlCpuGraphConfig; 2]> {
        SessionRequest::cpu_stages(
            resolved.backend(),
            self.config,
            self.config,
            resolved.reuse_mode(),
        )
    }
}

impl ModelStages for ParakeetStages {
    type ModelData = TdtModel;
    type Encoder = ParakeetTdtPreparedRuntime;
    type Decoder = ();
    type Error = TdtError;

    fn max_sessions(&self) -> usize {
        if self.config.backend == GgmlCpuGraphBackend::Cpu {
            CPU_SESSIONS
        } else {
            4
        }
    }

    fn graph_variant(&self) -> u8 {
        match self.head {
            TdtHeadPlan::Host => 0,
            TdtHeadPlan::Graph { resident, trace } => {
                1 + u8::from(resident) + 2 * u8::from(trace) + 4 * u8::from(self.f16_glu)
            }
        }
    }

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: GgmlCpuGraphBackend,
    ) -> Result<TdtModel, TdtError> {
        let source = proof.runtime_source();
        Ok(TdtModel {
            metadata: parse_parakeet_tdt_execution_metadata(proof.metadata())
                .map_err(|e| e.to_string())?,
            tokenizer: ParakeetTokenizer::from_metadata(proof.metadata())?,
            _residency: is_sealed_store_source(source)
                .then(|| {
                    acquire_sealed_pack_weight_residency(source, "parakeet_tdt_weight_residency")
                })
                .transpose()?,
        })
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, TdtError> {
        let proof = &model.preflight;
        let reader =
            build_runtime_tensor_reader_from_preflight(proof).map_err(|e| e.to_string())?;
        let metadata = self.metadata;
        let weights =
            load_parakeet_tdt_encoder_weights(&reader, &metadata).map_err(|e| e.to_string())?;
        let weights_bytes = weights.retained_system_memory_bytes()?;
        let mut graph =
            ParakeetTdtEncoderGraph::new(&weights, metadata, proof, self.config, self.head)
                .map_err(|e| e.to_string())?;
        let graph_bytes = graph.retained_system_memory_bytes()?;
        let build_peak = checked_sum(
            [weights_bytes, graph_bytes],
            "parakeet encoder construction",
        )
        .map_err(|e| e.to_string())?;
        if build_peak > self.encoder_quote(model)?.peak_bytes {
            return Err(
                "parakeet-tdt encoder construction exceeded its admitted quote"
                    .to_owned()
                    .into(),
            );
        }
        drop(weights);
        if self.f16_glu {
            graph = graph.with_f16_glu();
        }
        let (decoder, decoder_bytes) = if self.head == TdtHeadPlan::Host {
            let predictor = load_parakeet_tdt_predictor_weights(&reader, &metadata)
                .map_err(|e| e.to_string())?;
            let joint =
                load_parakeet_tdt_joint_weights(&reader, &metadata).map_err(|e| e.to_string())?;
            let bytes = checked_sum(
                [
                    predictor.retained_system_memory_bytes()?,
                    joint.retained_system_memory_bytes()?,
                ],
                "parakeet-tdt host head",
            )
            .map_err(|e| e.to_string())?;
            (
                ParakeetTdtDecoderRuntime::Host(Box::new(ParakeetTdtHostDecoderRuntime {
                    predictor: ParakeetTdtPredictor::new(
                        predictor,
                        metadata.pred_hidden,
                        metadata.vocab_size,
                    ),
                    joint: ParakeetTdtJoint::new(joint, metadata.joint_hidden),
                })),
                bytes,
            )
        } else {
            if graph.device_decoder_mut().is_none() {
                return Err("parakeet-tdt graph runtime lost its device decoder"
                    .to_owned()
                    .into());
            }
            (ParakeetTdtDecoderRuntime::Device, 0)
        };
        let retained = checked_sum(
            [graph_bytes, decoder_bytes],
            "parakeet-tdt retained runtime",
        )
        .map_err(|e| e.to_string())?;
        Ok(ParakeetTdtPreparedRuntime {
            graph,
            decoder,
            retained,
        })
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, TdtError> {
        let proof = &model.preflight;
        Ok(
            parakeet_tdt_runtime_system_memory_quote(proof, self.metadata, self.head)
                .map_err(|e| e.to_string())?,
        )
    }

    fn encoder_bytes(runtime: &Self::Encoder) -> Result<u64, String> {
        Ok(runtime.retained)
    }

    fn build_decoder(&self, _: &LoadedModel<Self::ModelData>) -> Result<(), TdtError> {
        Ok(())
    }

    fn decoder_quote(
        &self,
        _: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, TdtError> {
        Ok(SystemMemoryAllocationQuote::new("unit decoder", 0, 0).map_err(|e| e.to_string())?)
    }

    fn decoder_bytes(_: &()) -> Result<u64, String> {
        Ok(0)
    }
}

type ParakeetSession = ModelSession<ParakeetStages>;

pub(crate) struct ParakeetTdtGgmlExecutor {
    executor: Arc<ModelExecutor<ParakeetStages>>,
}

impl fmt::Debug for ParakeetTdtGgmlExecutor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParakeetTdtGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for ParakeetTdtGgmlExecutor {
    fn default() -> Self {
        let budget = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self {
            executor: Arc::new(ModelExecutor::new(
                "openasr-parakeet-tdt-runtime-owner",
                SessionPoolLimits::new(4, budget, 4),
            )),
        }
    }
}

impl ParakeetTdtGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.executor.evict(pack_content_id);
    }
}

fn transcribe(
    session: &ParakeetSession,
    request: &GgmlAsrExecutionViewRequest,
) -> Result<GgmlAsrExecutionResult, TdtError> {
    let samples = request.prepared_audio.samples_f32.to_vec();
    let duration = samples.len() as f32 / 16_000.0;
    let timestamps = request.request_options.word_timestamps;
    let control = Arc::clone(&request.execution_context.control);
    let progress = request
        .execution_context
        .decode_work_progress_observer()
        .cloned();
    let output = session.run_encoder(move |runtime, model| {
        Ok(runtime.transcribe(
            model,
            &samples,
            timestamps,
            &|| control.is_canceled() || crate::ggml_runtime::thread_job_cancel_requested(),
            progress.as_ref(),
        )?)
    })?;
    Ok(GgmlAsrExecutionResult {
        transcription: crate::api::backend::Transcription::segment_if_nonempty(
            output.text,
            duration,
            output.words,
            None,
        ),
        carry_context: None,
        decode_truncation: None,
    })
}

impl GgmlAsrViewExecutor for ParakeetTdtGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        ParakeetTdtGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        crate::arch::PARAKEET_TDT_EXECUTOR_COMPONENT_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        // The TDT greedy loop does not apply vocab-logit boosts yet (the
        // xasr transducer precedent); keep the capability honest.
        false
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<
        crate::models::ggml_asr_executor::GgmlAsrExecutionResult,
        crate::models::ggml_asr_executor::GgmlAsrExecutionError,
    > {
        let fail = request.executor_error(crate::arch::PARAKEET_TDT_EXECUTOR_COMPONENT_ID);
        let resolved = request.resolved_runtime;
        let stages = ParakeetStages::new(request.runtime_source_preflight(), resolved.backend())
            .map_err(&fail)?;
        let cpu = (resolved.backend() == GgmlCpuGraphBackend::Cpu).then_some([stages.config; 2]);
        let demand = cpu.is_some().then(CpuSessionDemand::preparing);
        let session = self
            .executor
            .checkout_file(request, stages, cpu)
            .map_err(|e| fail(e.to_string()))?;
        drop(demand);
        transcribe(&session, request).map_err(|e| fail(e.to_string()))
    }

    fn unload_idle_state(&self) {
        self.executor.clear();
    }
}

impl GgmlAsrStreamingExecutor for ParakeetTdtGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        PARAKEET_TDT_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        let fail = |reason| {
            GgmlAsrExecutionError::executor_failed(
                PARAKEET_TDT_STREAMING_EXECUTOR_ID,
                request.selected_family.adapter_id,
                reason,
            )
        };
        if request.selected_family.adapter_id != PARAKEET_TDT_GGML_ADAPTER_ID {
            return Err(fail("unexpected parakeet-tdt streaming adapter".to_owned()));
        }
        ParakeetStages::new(
            request.runtime_source_preflight(),
            request.resolved_runtime.backend(),
        )
        .map_err(fail)?;
        let sealed = is_sealed_store_source(request.runtime_source_preflight().runtime_source());
        // A loose pack is retained only inside this stream and loaded lazily.
        let state = (
            Arc::clone(&self.executor),
            Arc::new(Mutex::new(None)),
            sealed,
        );
        build_seq2seq_streaming_session(
            state,
            PARAKEET_TDT_STREAMING_EXECUTOR_ID,
            PARAKEET_TDT_GGML_ADAPTER_ID,
            "parakeet-tdt",
            request,
            STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT,
            |(executor, local, sealed), request| {
                let fail = request.executor_error(PARAKEET_TDT_STREAMING_EXECUTOR_ID);
                let checkout = || {
                    let stages = ParakeetStages::new(
                        request.runtime_source_preflight(),
                        request.resolved_runtime.backend(),
                    )
                    .map_err(&fail)?;
                    // Operation admission can start even while file CPU permits are full.
                    let cpu = stages.cpu(request.resolved_runtime);
                    executor
                        .checkout(
                            &request.verified_pack,
                            request.resolved_runtime,
                            stages,
                            cpu,
                            Arc::clone(&request.execution_context.control),
                        )
                        .map_err(|e| fail(e.to_string()))
                };
                if *sealed {
                    let session = checkout()?;
                    transcribe(&session, request).map_err(|e| fail(e.to_string()))
                } else {
                    let mut session = local
                        .lock()
                        .map_err(|_| fail("parakeet-tdt session lock poisoned".to_owned()))?;
                    if session.is_none() {
                        *session = Some(checkout()?);
                    }
                    transcribe(session.as_ref().expect("initialized"), request)
                        .map_err(|e| fail(e.to_string()))
                }
            },
        )
    }

    fn unload_idle_state(&self) {
        GgmlAsrViewExecutor::unload_idle_state(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source;
    use std::path::Path;

    #[test]
    fn snapshot_stream_shares_sealed_owner_without_pinning_it() {
        use crate::models::native_execution_services::{
            install_native_execution_services, test_native_execution_services,
        };
        use crate::models::runtime_receipts::RuntimeReceiptEvent;
        use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
        use std::fs;

        const CHILD: &str = "OPENASR_TEST_PARAKEET_SNAPSHOT";
        if std::env::var_os(CHILD).is_none() {
            let home = tempfile::tempdir().unwrap();
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        std::thread::current().name().unwrap(),
                        "--nocapture"
                    ])
                    .env("OPENASR_HOME", home.path())
                    .env_remove("OPENASR_MODELS_DIR")
                    .env(CHILD, "1")
                    .status()
                    .unwrap()
                    .success()
            );
            return;
        }
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let cohort = crate::models::native_execution_services::ActivationReservationContext::mint();
        let _cohort =
            crate::models::native_execution_services::install_activation_reservation_context(Some(
                cohort,
            ));
        let dir = tempfile::tempdir().unwrap();
        let loose = dir.path().join("fixture.oasr");
        let spec = TinyGgufFixtureSpec::parakeet_tdt_oasr_v1_runtime_ready("snapshot-fixture")
            .with_string_array_metadata(
                "tokenizer.ggml.tokens",
                (0..12).map(|i| format!("token{i}")),
            );
        write_tiny_gguf_runtime_source(&loose, &spec).unwrap();
        let pack = |path: &std::path::Path| {
            let source = crate::validate_ggml_runtime_source_path(path).unwrap();
            crate::models::pack_verifier::VerifiedPack::from_unverified_preflight_for_test(
                GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap(),
                crate::PARAKEET_TDT_GGML_ARCHITECTURE_ID,
            )
        };
        let loose_pack = pack(&loose);
        let models = crate::content_store::default_models_root().unwrap();
        let object = crate::content_store::object_path(
            &models,
            loose_pack.content_id().strip_prefix("sha256:").unwrap(),
        )
        .unwrap();
        fs::create_dir_all(object.parent().unwrap()).unwrap();
        fs::copy(&loose, &object).unwrap();
        crate::content_store::seal_object(&object).unwrap();
        let verified_pack = pack(&object);
        let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::Never,
        );
        let mut request = GgmlAsrStreamingSessionRequest {
            execution_services: Arc::clone(&services),
            decoder_state: crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            verified_pack: verified_pack.clone(),
            selected_family: crate::arch::builtin_adapter_descriptor(
                crate::PARAKEET_TDT_GGML_ARCHITECTURE_ID,
            ),
            request_options: Default::default(),
            configured_diarize: false,
            backend_preference: crate::models::ggml_asr_executor::GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime,
            execution_lane: crate::models::native_execution_services::current_execution_lane_key(
                resolved_runtime.backend(),
            ),
            final_text_processor: None,
            session_context: crate::NativeAsrSessionContext::new("parakeet-snapshot-test"),
            session_config: crate::NativeAsrStreamingSessionConfig::new()
                .with_partial_results(true)
                .into(),
        };
        let executor = ParakeetTdtGgmlExecutor {
            executor: Arc::new(ModelExecutor::new(
                "parakeet-snapshot-test-owner",
                SessionPoolLimits::new(1, u64::MAX, 1),
            )),
        };
        let mut stream = executor.start_streaming_session(&request).unwrap();
        let collector = services.runtime_receipts();
        let desc = collector
            .owner_descriptor(
                "pinned-runtime-actor",
                None,
                Some("parakeet-snapshot-test-owner"),
                None,
            )
            .unwrap();
        let owners = |snapshot: &crate::models::runtime_receipts::RuntimeReceiptSnapshot| {
            snapshot
                .live_owners
                .iter()
                .filter(|owner| {
                    owner.descriptor.component == desc.component
                        && owner.descriptor.source == desc.source
                })
                .map(|owner| owner.id)
                .collect::<Vec<_>>()
        };
        assert!(
            owners(&collector.snapshot()).is_empty(),
            "opening a stream must not build an owner"
        );
        stream.warm_up().unwrap();
        let first = collector.snapshot();
        let first_owners = owners(&first);
        assert_eq!(first_owners.len(), 1);
        // A real file request must borrow the only owner while the stream is idle.
        let control = Arc::new(crate::TranscriptionControl::new());
        let file_request = GgmlAsrExecutionViewRequest {
            execution_services: Arc::clone(&services),
            decoder_state: request.decoder_state.clone(),
            verified_pack: verified_pack.clone(),
            selected_family: request.selected_family.clone(),
            prepared_audio: crate::models::ggml_asr_executor::GgmlAsrPreparedAudioView::mono_16khz(
                vec![0.0; 16_000],
            ),
            request_options: Default::default(),
            backend_preference: request.backend_preference,
            resolved_runtime,
            execution_context: Arc::new(crate::RequestExecutionContext::new(
                None,
                Arc::clone(&control),
            )),
        };
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let executor = &executor;
            let services = &services;
            let lane = request.execution_lane.clone();
            scope.spawn(move || {
                let _root = install_native_execution_services(services);
                let _lane = crate::models::native_execution_services::install_resolved_execution_lane(lane);
                let _cohort = crate::models::native_execution_services::install_activation_reservation_context(
                    Some(crate::models::native_execution_services::ActivationReservationContext::files(1)),
                );
                tx.send(executor.execute_view(&file_request).map(|_| ())).unwrap();
            });
            let result = rx.recv_timeout(std::time::Duration::from_secs(30));
            if result.is_err() {
                control.request_cancel();
            }
            result
                .expect("idle stream blocked file request")
                .expect("file request failed");
        });
        stream.warm_up().unwrap();
        let second = collector.snapshot();
        assert_eq!(owners(&second), first_owners);
        assert!(second.events.iter().any(|event| matches!(event, RuntimeReceiptEvent::OwnerReused { owner_id, .. } if *owner_id == first_owners[0])));
        // Hold the only file slot and its CPU permit while the next snapshot
        // runs. The previous implementation used an independent snapshot actor.
        let control = Arc::new(crate::TranscriptionControl::new());
        let held_request = GgmlAsrExecutionViewRequest {
            execution_services: Arc::clone(&services),
            decoder_state: request.decoder_state.clone(),
            verified_pack: verified_pack.clone(),
            selected_family: request.selected_family.clone(),
            prepared_audio: crate::models::ggml_asr_executor::GgmlAsrPreparedAudioView::mono_16khz(
                vec![0.0; 16_000],
            ),
            request_options: Default::default(),
            backend_preference: request.backend_preference,
            resolved_runtime,
            execution_context: Arc::new(crate::RequestExecutionContext::new(None, control)),
        };
        let _lane = crate::models::native_execution_services::install_resolved_execution_lane(
            request.execution_lane.clone(),
        );
        let stages = ParakeetStages::new(
            held_request.runtime_source_preflight(),
            resolved_runtime.backend(),
        )
        .unwrap();
        let cpu = stages.cpu(resolved_runtime);
        let held_file = executor
            .executor
            .checkout_file(&held_request, stages, cpu)
            .unwrap();
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let stream = &mut stream;
            scope.spawn(move || {
                let _cohort = crate::models::native_execution_services::install_activation_reservation_context(Some(cohort));
                tx.send(stream.warm_up()).unwrap();
            });
            let result = rx.recv_timeout(std::time::Duration::from_secs(30));
            drop(held_file);
            result
                .expect("snapshot blocked by occupied file CPU slot")
                .unwrap();
        });
        drop(stream);
        request.verified_pack = loose_pack;
        let before_loose = owners(&collector.snapshot());
        let mut loose_stream = executor.start_streaming_session(&request).unwrap();
        assert_eq!(owners(&collector.snapshot()), before_loose);
        loose_stream.warm_up().unwrap();
        let loose_owners = owners(&collector.snapshot());
        assert_eq!(loose_owners.len(), before_loose.len() + 1);
        loose_stream.warm_up().unwrap();
        assert_eq!(owners(&collector.snapshot()), loose_owners);
        drop(loose_stream);
        assert_eq!(owners(&collector.snapshot()), before_loose);
        let mut new_stream = executor.start_streaming_session(&request).unwrap();
        assert_eq!(owners(&collector.snapshot()), before_loose);
        new_stream.warm_up().unwrap();
        let new_owners = owners(&collector.snapshot());
        assert_eq!(new_owners.len(), before_loose.len() + 1);
        assert_ne!(
            new_owners, loose_owners,
            "loose owners must not survive their stream"
        );
    }

    fn transcribe_fixture(
        pack: &crate::models::pack_verifier::VerifiedPack,
        samples: &[f32],
        backend: GgmlCpuGraphBackend,
    ) -> ParakeetTdtTranscription {
        use crate::models::native_execution_services::{
            current_execution_lane, current_native_execution_context,
            install_native_execution_services, test_native_execution_services,
        };
        let services = test_native_execution_services();
        let _root = current_native_execution_context()
            .is_none()
            .then(|| install_native_execution_services(&services));
        let resolved = ResolvedFamilyRuntimeInput::resolve(
            Some(if backend == GgmlCpuGraphBackend::Cpu {
                crate::ggml_runtime::RequestBackendPreference::CpuOnly
            } else {
                crate::ggml_runtime::RequestBackendPreference::Accelerated
            }),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        assert_eq!(
            resolved.backend(),
            backend,
            "test fixture resolved the wrong backend (lane: {:?})",
            current_execution_lane()
        );
        let mut stages = ParakeetStages::new(pack.preflight(), backend).unwrap();
        if stages.f16_glu {
            stages.head = TdtHeadPlan::Host;
            stages.f16_glu = false;
        }
        let source = ParakeetTdtGgmlExecutor::default();
        let session = source
            .executor
            .checkout(pack, resolved, stages, None, Arc::default())
            .unwrap();
        let pcm = samples.to_vec();
        session
            .run_encoder(move |runtime, model| {
                Ok(runtime.transcribe(model, &pcm, true, &|| false, None)?)
            })
            .unwrap()
    }

    fn read_wav_mono_16k(path: &Path) -> Option<Vec<f32>> {
        let bytes = std::fs::read(path).ok()?;
        let mut i = 12;
        while i + 8 <= bytes.len() {
            let id = &bytes[i..i + 4];
            let size = u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]])
                as usize;
            if id == b"data" {
                let start = i + 8;
                let end = (start + size).min(bytes.len());
                return Some(
                    bytes[start..end]
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                        .collect(),
                );
            }
            i += 8 + size + (size & 1);
        }
        None
    }

    /// The exit-signal gate: parakeet-tdt-0.6b-v3 transcribes the bundled JFK
    /// clip coherently, with native word timestamps in order. Skipped when
    /// the pack is absent (tmp/ is host-local).
    #[test]
    fn parakeet_tdt_transcribes_jfk_clip_when_pack_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let pack = root
            .join("tmp/models/parakeet-tdt-0.6b-v3-source/openasr/parakeet-tdt-0.6b-v3-fp16.oasr");
        let clip = root.join("fixtures/jfk.wav");
        if !pack.exists() || !clip.exists() {
            eprintln!("skipping: parakeet-tdt pack or jfk clip absent");
            return;
        }
        let samples = read_wav_mono_16k(&clip).expect("wav");
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&pack).expect("validate runtime source");
        let preflight = load_runtime_source_metadata_and_tensor_index_from_source(&runtime_source)
            .expect("preflight");
        let pack = crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
            preflight,
            crate::arch::PARAKEET_TDT_GGML_ARCHITECTURE_ID,
        );
        let output = transcribe_fixture(&pack, &samples, GgmlCpuGraphBackend::Cpu);
        eprintln!("parakeet-tdt hypothesis: {:?}", output.text);
        eprintln!("parakeet-tdt words: {:?}", output.words);
        let lowered = output.text.to_lowercase();
        assert!(
            lowered.contains("ask not what your country can do for you"),
            "unexpected transcript: {:?}",
            output.text
        );
        assert!(!output.words.is_empty(), "native word timestamps expected");
        for pair in output.words.windows(2) {
            assert!(
                pair[0].start <= pair[1].start,
                "word starts must be monotonic: {:?}",
                output.words
            );
        }
    }

    /// Product-level acceptance for the predictor/joint migration: CPU keeps
    /// the scalar oracle while explicit Metal uses the device LSTM and joint
    /// graphs. The transcript must remain exact and every observed graph node
    /// in the accelerated route must execute on Metal.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "host-local: needs OPENASR_PARAKEET_TDT_PACK and Metal"]
    fn explicit_metal_predictor_joint_matches_cpu_transcript_and_uses_only_metal() {
        let Some(pack) =
            std::env::var_os("OPENASR_PARAKEET_TDT_PACK").map(std::path::PathBuf::from)
        else {
            eprintln!("skipping: OPENASR_PARAKEET_TDT_PACK is not set");
            return;
        };
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let clip = root.join("fixtures/jfk.wav");
        let samples = read_wav_mono_16k(&clip).expect("wav");
        let verified = crate::PackVerifier
            .verify_candidate(crate::PackCandidate::new(pack))
            .expect("verified Parakeet TDT pack");
        let _activation_pack =
            crate::models::native_execution_services::install_candidate_activation_pack(
                verified.clone(),
            );
        let transcribe = |backend| transcribe_fixture(&verified, &samples, backend);
        let cpu = transcribe(GgmlCpuGraphBackend::Cpu);
        let placement = crate::GgmlExecutionTelemetryCollector::new();
        let _placement_guard = placement.install();
        let services = crate::models::native_execution_services::test_native_execution_services();
        let candidate = crate::device::execution_policy::ExecutionCandidate {
            device: crate::device::execution_policy::ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute {
                    provider: crate::device::execution_route::ExecutionProvider::Metal,
                    stable_id: "MTL0".to_string(),
                    registry_ordinal: 0,
                    kind: crate::device::execution_route::RouteDeviceKind::Accelerated,
                    addressability:
                        crate::device::execution_route::DeviceAddressability::NotExactlyAddressable {
                            reason: "Metal uses the system default device",
                        },
                },
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Gpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: crate::device::execution_policy::ExecutionPlacement::FullDevice,
        };
        let attempt = crate::models::native_execution_services::run_execution_candidate_attempt(
            services.as_ref(),
            &candidate,
            || Ok::<_, String>(transcribe(GgmlCpuGraphBackend::Metal)),
        );
        assert!(
            attempt.candidate_failure.is_none(),
            "explicit Metal attempt failed placement: {:?}",
            attempt.candidate_failure
        );
        let metal = attempt.result.expect("Metal candidate operation");
        let observed = placement.snapshot();
        assert_eq!(metal.text, cpu.text);
        assert_eq!(metal.words.len(), cpu.words.len());
        let mut max_confidence_drift = 0.0_f32;
        for (metal_word, cpu_word) in metal.words.iter().zip(&cpu.words) {
            assert_eq!(metal_word.word, cpu_word.word);
            assert_eq!(metal_word.start, cpu_word.start);
            assert_eq!(metal_word.end, cpu_word.end);
            match (metal_word.confidence, cpu_word.confidence) {
                (Some(metal), Some(cpu)) => {
                    max_confidence_drift = max_confidence_drift.max((metal - cpu).abs());
                }
                (None, None) => {}
                pair => panic!("CPU/Metal confidence presence drifted: {pair:?}"),
            }
        }
        assert!(
            max_confidence_drift <= 0.01,
            "CPU/Metal confidence drift {max_confidence_drift} exceeded 0.01"
        );
        assert!(
            !observed.observed_compute_nodes_by_backend.is_empty()
                && observed
                    .observed_compute_nodes_by_backend
                    .keys()
                    .all(|backend| {
                        let backend = backend.to_ascii_lowercase();
                        backend.starts_with("mtl") || backend.contains("metal")
                    }),
            "explicit Metal Parakeet-TDT observed non-Metal compute: {:?}",
            observed.observed_compute_nodes_by_backend
        );
        drop(_placement_guard);

        // Matching token IDs alone does not prove the independent TDT
        // duration head. Check the native word boundaries on both trace
        // routes against the uninstrumented scalar CPU result.
        let cpu_candidate = crate::device::execution_policy::ExecutionCandidate {
            device: crate::device::execution_policy::ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute::cpu(),
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Cpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: crate::device::execution_policy::ExecutionPlacement::CpuOnly,
        };
        let traced = |backend, route: &crate::device::execution_policy::ExecutionCandidate| {
            let receipt = crate::NativeExecutionReceiptCollector::new();
            receipt.enable_full_graph_trace();
            let _guard =
                crate::models::native_execution_services::install_execution_receipt_collector(
                    Some(receipt.clone()),
                );
            let attempt = crate::models::native_execution_services::run_execution_candidate_attempt(
                services.as_ref(),
                route,
                || Ok::<_, String>(transcribe(backend)),
            );
            assert!(
                attempt.candidate_failure.is_none(),
                "{:?}",
                attempt.candidate_failure
            );
            let result = attempt.result.expect("traced operation");
            assert_eq!(result.text, cpu.text);
            assert!(!result.words.is_empty());
            assert_eq!(result.words.len(), cpu.words.len());
            for (actual, expected) in result.words.iter().zip(&cpu.words) {
                assert_eq!(actual.word, expected.word);
                assert_eq!((actual.start, actual.end), (expected.start, expected.end));
            }
            let snapshot = receipt.snapshot();
            assert!(!snapshot.trace.invalid_binding && !snapshot.trace.overflowed);
            assert!(!snapshot.token_steps.is_empty());
            eprintln!(
                "{backend:?} trace matched {} word spans and recorded {} selections",
                result.words.len(),
                snapshot.token_steps.len()
            );
            snapshot
                .token_steps
                .into_iter()
                .map(|step| step.token_id)
                .collect::<Vec<_>>()
        };
        let cpu_steps = traced(GgmlCpuGraphBackend::Cpu, &cpu_candidate);
        let placement = crate::GgmlExecutionTelemetryCollector::new();
        let _placement_guard = placement.install();
        let metal_steps = traced(GgmlCpuGraphBackend::Metal, &candidate);
        assert_eq!(cpu_steps, metal_steps);
        let metadata =
            parse_parakeet_tdt_execution_metadata(&verified.preflight().metadata).unwrap();
        assert!(metal_steps.contains(&metadata.blank_token_id));
        let observed = placement.snapshot();
        assert_eq!(observed.scheduler_graph_computes, 0);
        assert_eq!(
            observed.direct_graph_computes,
            1 + metal_steps.len() as u64,
            "one encoder submission plus one joint submission per selection, including blanks"
        );
    }
}
