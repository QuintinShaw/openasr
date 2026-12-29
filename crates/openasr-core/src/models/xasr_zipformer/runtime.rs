#[cfg(test)]
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgufMetadata, GgufRuntimeSourcePreflight, GgufTensorDataReader,
    build_runtime_tensor_reader_from_preflight,
};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout,
};
use crate::models::native_execution_services::{ExecutionLaneKey, install_resolved_execution_lane};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryOwner, SystemMemoryOwnerError,
};

use super::decoder::XasrDecoder;
use super::device_head_graph::XasrDeviceHead;
use super::encoder_graph::{
    XasrEncoderChunkState, XasrEncoderFeatureInput, XasrEncoderGraphError,
    XasrZipformerEncoderGraph,
};
use super::encoder_weights::{XasrEncoderWeights, load_xasr_encoder_weights};
use super::frontend::{XASR_FINAL_FLUSH_TAIL_PAD_SAMPLES, XasrFbankFeatures, XasrFbankFrontend};
use super::graph_config::{
    xasr_zipformer_encoder_graph_config, xasr_zipformer_speculative_blank_batch,
};
use super::greedy::{
    DEFAULT_MAX_SYMBOLS_PER_FRAME, DecodeError, XasrGreedyDecodeResult,
    greedy_decode_frames_incremental, greedy_decode_frames_incremental_with_backend,
};
use super::joiner::XasrJoiner;
use super::runtime_contract::{
    XasrZipformerExecutionMetadata, parse_xasr_zipformer_execution_metadata,
};
use super::tokenizer::XasrZipformerTokenizer;
use super::weights::{load_xasr_decoder_weights, load_xasr_joiner_weights};

const XASR_ZIPFORMER_STREAMING_WARMUP_FRAMES: usize = 13;
const XASR_PROFILE_ENV: &str = "OPENASR_XASR_PROFILE";
const XASR_RUNTIME_ACTOR_CACHE_MAX_IDLE_ENTRIES: usize = 4;
const XASR_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize = 4;

/// The CPU host joiner has no ggml output read to bind to a token. Strict
/// trace requests must execute the graph on the same CPU, never relabel a
/// host decision or borrow a cached host runtime.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum XasrHeadPlan {
    Host,
    Graph { speculative_blank_batch: bool },
}

impl XasrHeadPlan {
    fn for_request(backend: GgmlCpuGraphBackend, speculative_blank_batch: bool) -> Self {
        if backend == GgmlCpuGraphBackend::Cpu
            && !crate::models::native_execution_services::selection_evidence_requested()
        {
            Self::Host
        } else {
            Self::Graph {
                speculative_blank_batch,
            }
        }
    }
}

/// Freeze both the pack content and the exact joiner before admission.
pub(super) type XasrRuntimeActorKey = (
    PackContentKey,
    ExecutionLaneKey,
    XasrHeadPlan,
    crate::StrongFileIdentity,
);
pub(super) type XasrRuntimeActorPool =
    AdmittedPinnedRuntimeActorCheckoutPool<XasrRuntimeActorKey, XasrZipformerPreparedRuntime>;
pub(super) type XasrRuntimeActor =
    PinnedRuntimeActorCheckout<XasrRuntimeActorKey, XasrZipformerPreparedRuntime>;

enum XasrPreparedDecodeBackend {
    Host(Arc<XasrHostDecodeBackend>),
    Device(Box<XasrDeviceHead>),
}

struct XasrHostDecodeBackend {
    decoder: XasrDecoder,
    joiner: XasrJoiner,
}

// These model-lifetime values are immutable even while two CPU actors decode.
pub(super) struct XasrCpuWeights {
    metadata: Arc<XasrZipformerExecutionMetadata>,
    tokenizer: Arc<XasrZipformerTokenizer>,
    encoder: Arc<XasrEncoderWeights>,
    head: Arc<XasrHostDecodeBackend>,
    pub(super) retained_system_memory_bytes: u64,
}

impl XasrCpuWeights {
    pub(super) fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let reader = build_runtime_tensor_reader_from_preflight(preflight)
            .map_err(|error| error.to_string())?;
        let metadata = parse_xasr_zipformer_execution_metadata(preflight.metadata())
            .map_err(|error| error.to_string())?;
        let tokenizer =
            XasrZipformerTokenizer::from_metadata(preflight.metadata(), metadata.blank_id)?;
        let encoder =
            load_xasr_encoder_weights(&reader, &metadata).map_err(|error| error.to_string())?;
        let (head, head_bytes) = XasrHostDecodeBackend::load(&reader, &metadata)?;
        let mut retained = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        retained.add(metadata.retained_system_memory_bytes()?, "xasr metadata")?;
        retained.add(tokenizer.retained_system_memory_bytes()?, "xasr tokenizer")?;
        retained.add(
            encoder.retained_system_memory_bytes()?,
            "xasr encoder weights",
        )?;
        retained.add(head_bytes, "xasr host head weights")?;
        Ok(Self {
            metadata: Arc::new(metadata),
            tokenizer: Arc::new(tokenizer),
            encoder: Arc::new(encoder),
            head: Arc::new(head),
            retained_system_memory_bytes: retained.finish(),
        })
    }
}

impl XasrHostDecodeBackend {
    fn load(
        reader: &GgufTensorDataReader,
        metadata: &XasrZipformerExecutionMetadata,
    ) -> Result<(Self, u64), String> {
        let decoder_weights =
            load_xasr_decoder_weights(reader, metadata).map_err(|e| e.to_string())?;
        let joiner_weights =
            load_xasr_joiner_weights(reader, metadata).map_err(|e| e.to_string())?;
        let bytes = decoder_weights
            .retained_system_memory_bytes()?
            .checked_add(joiner_weights.retained_system_memory_bytes()?)
            .ok_or_else(|| "xasr host head byte count overflowed".to_string())?;
        Ok((
            Self {
                decoder: XasrDecoder::new(
                    decoder_weights,
                    metadata.decoder_context_size,
                    metadata.blank_id,
                ),
                joiner: XasrJoiner::new(joiner_weights),
            },
            bytes,
        ))
    }
}

pub(super) struct XasrZipformerPreparedRuntime {
    metadata: Arc<XasrZipformerExecutionMetadata>,
    tokenizer: Arc<XasrZipformerTokenizer>,
    encoder: XasrZipformerEncoderGraph,
    decode_backend: XasrPreparedDecodeBackend,
    retained_system_memory_bytes: u64,
}

impl std::fmt::Debug for XasrZipformerPreparedRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("XasrZipformerPreparedRuntime")
            .field("metadata", &self.metadata)
            .field(
                "decode_backend",
                &match &self.decode_backend {
                    XasrPreparedDecodeBackend::Host(_) => "host",
                    XasrPreparedDecodeBackend::Device(_) => "device",
                },
            )
            .field(
                "retained_system_memory_bytes",
                &self.retained_system_memory_bytes,
            )
            .finish_non_exhaustive()
    }
}

/// Result of decoding a single streaming hop via
/// [`XasrZipformerPreparedRuntime::decode_next_chunk`].
pub(super) struct HopDecodeOutcome {
    /// Non-blank tokens the greedy step appended to `state.emitted` for this
    /// hop.
    pub new_tokens: usize,
    /// False once the loop's break conditions are met and no hop was decoded;
    /// callers stop iterating when this is false.
    pub processed: bool,
    /// This hop's greedy decode time, so the multi-hop
    /// [`XasrZipformerPreparedRuntime::decode_available_chunks`] caller can keep
    /// logging the same aggregate `greedy` profile line it did before the loop
    /// body was split into this single-step entry point.
    greedy_elapsed: Duration,
}

impl HopDecodeOutcome {
    fn skipped() -> Self {
        Self {
            new_tokens: 0,
            processed: false,
            greedy_elapsed: Duration::ZERO,
        }
    }
}

#[derive(Debug)]
pub(super) struct XasrChunkedDecodeState {
    feature_cursor: usize,
    first_chunk: bool,
    encoder_state: Option<XasrEncoderChunkState>,
    context: Vec<u32>,
    emitted: Vec<u32>,
    /// Absolute encoder frame of each emission, parallel to `emitted`.
    emitted_frames: Vec<usize>,
    /// Joiner softmax probability of each emission, parallel to `emitted`.
    emitted_probabilities: Vec<f32>,
    encoder_frames: usize,
    chunk_index: usize,
}

impl XasrChunkedDecodeState {
    fn new(context: Vec<u32>) -> Self {
        Self {
            feature_cursor: 0,
            first_chunk: true,
            encoder_state: None,
            context,
            emitted: Vec::new(),
            emitted_frames: Vec::new(),
            emitted_probabilities: Vec::new(),
            encoder_frames: 0,
            chunk_index: 0,
        }
    }

    pub(super) fn emitted_token_ids(&self) -> &[u32] {
        &self.emitted
    }

    pub(super) fn emitted_history_len(&self) -> usize {
        self.emitted.len()
    }

    /// Drops already-returned emission history while retaining a token-level
    /// left-context suffix. The caller supplies how many leading entries are
    /// stable/decoded; entries after that point are never dropped.
    pub(super) fn rebase_decoded_emitted_history(
        &mut self,
        decoded_tokens: usize,
        retain_tokens: usize,
    ) -> usize {
        let stable_tokens = decoded_tokens.min(self.emitted.len());
        let retained_stable_tokens = stable_tokens.min(retain_tokens);
        let drop_tokens = stable_tokens - retained_stable_tokens;
        if drop_tokens == 0 {
            return 0;
        }
        self.emitted.drain(..drop_tokens);
        self.emitted_frames.drain(..drop_tokens);
        self.emitted_probabilities.drain(..drop_tokens);
        debug_assert_eq!(self.emitted.len(), self.emitted_frames.len());
        debug_assert_eq!(self.emitted.len(), self.emitted_probabilities.len());
        drop_tokens
    }

    /// Feature frames the chunk loop has fully consumed (it never re-reads
    /// rows before the cursor), i.e. how many leading rows the caller may
    /// drain from its feature cache.
    pub(super) fn consumed_feature_frames(&self) -> usize {
        self.feature_cursor
    }

    /// Shifts the cursor after the caller drained `dropped_frames` leading
    /// rows from the feature cache the cursor indexes into.
    pub(super) fn rebase_feature_frames(&mut self, dropped_frames: usize) {
        debug_assert!(dropped_frames <= self.feature_cursor);
        self.feature_cursor = self.feature_cursor.saturating_sub(dropped_frames);
    }
}

#[cfg(test)]
pub(super) fn new_runtime_actor_pool() -> XasrRuntimeActorPool {
    runtime_actor_pool(true)
}

pub(super) fn runtime_actor_pool(retain_idle: bool) -> XasrRuntimeActorPool {
    let max_committed_requested_bytes =
        crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
    AdmittedPinnedRuntimeActorCheckoutPool::new(
        "openasr-xasr-runtime-owner",
        AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
            if retain_idle {
                XASR_RUNTIME_ACTOR_CACHE_MAX_IDLE_ENTRIES
            } else {
                0
            },
            max_committed_requested_bytes,
            XASR_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
        ),
    )
}

struct XasrRuntimeCheckoutPlan {
    key: XasrRuntimeActorKey,
    graph_config: crate::ggml_runtime::GgmlCpuGraphConfig,
}

fn plan_prepared_runtime_checkout(
    preflight: &GgufRuntimeSourcePreflight,
    resolved_backend: GgmlCpuGraphBackend,
    execution_lane: &ExecutionLaneKey,
) -> Result<XasrRuntimeCheckoutPlan, String> {
    if execution_lane.backend() != resolved_backend {
        return Err("xasr runtime lane disagrees with the resolved backend".to_string());
    }
    let _lane = install_resolved_execution_lane(execution_lane.clone());
    let graph_config = xasr_zipformer_encoder_graph_config(resolved_backend);
    let backend = graph_config.backend;
    if backend != resolved_backend {
        return Err("xasr graph configuration changed the candidate-resolved backend".to_string());
    }
    let stage_lane = execution_lane.for_stage(backend, execution_lane.placement());
    let speculative_blank_batch = xasr_zipformer_speculative_blank_batch(backend);
    Ok(XasrRuntimeCheckoutPlan {
        key: (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            stage_lane,
            XasrHeadPlan::for_request(backend, speculative_blank_batch),
            preflight.runtime_source().strong_file_identity(),
        ),
        graph_config,
    })
}

pub(super) fn checkout_prepared_runtime(
    pool: &XasrRuntimeActorPool,
    preflight: &GgufRuntimeSourcePreflight,
    resolved_backend: GgmlCpuGraphBackend,
    execution_lane: &ExecutionLaneKey,
) -> Result<XasrRuntimeActor, String> {
    let plan = plan_prepared_runtime_checkout(preflight, resolved_backend, execution_lane)?;
    let _lane = install_resolved_execution_lane(execution_lane.clone());
    let head = plan.key.2;
    let graph_config = plan.graph_config;
    let preflight = preflight.clone();
    let pack_content_id = preflight.runtime_source.content_id().to_string();
    let checkout_profile = xasr_profile_start();
    let result = pool.checkout_or_try_build_with(
        plan.key,
        move || {
            let reader = build_runtime_tensor_reader_from_preflight(&preflight)
                .map_err(|error| error.to_string())?;
            let quote = xasr_runtime_system_memory_quote(
                &preflight.metadata,
                reader.tensor_index(),
                &pack_content_id,
                head,
            )
            .map_err(|error| error.to_string())?;
            Ok((
                quote.retained_bytes,
                (preflight, reader, quote, graph_config, head),
            ))
        },
        |(preflight, reader, quote, graph_config, head)| {
            match SystemMemoryOwner::try_allocate_transaction(quote, || {
                let runtime = XasrZipformerPreparedRuntime::from_reader_metadata_with_graph_config(
                    &reader,
                    &preflight.metadata,
                    graph_config,
                    head,
                )?;
                let retained = runtime.retained_system_memory_bytes;
                Ok(SystemMemoryAllocationOutcome::new(
                    runtime, retained, retained,
                ))
            }) {
                Ok(owner) => Ok(owner),
                Err(SystemMemoryAllocationTransactionError::Allocation(reason)) => Err(reason),
                Err(SystemMemoryAllocationTransactionError::Capacity(error)) => {
                    Err(error.to_string())
                }
            }
        },
        |error| error.to_string(),
    );
    xasr_profile_log("runtime_checkout", checkout_profile, format_args!(""));
    result
}

pub(super) fn xasr_runtime_system_memory_quote(
    gguf_metadata: &GgufMetadata,
    tensor_index: &crate::GgufTensorIndex,
    pack_content_id: &str,
    head: XasrHeadPlan,
) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
    use crate::models::prepared_runtime_cache::PreparedRuntimeQuoteBuilder;

    let metadata = parse_xasr_zipformer_execution_metadata(gguf_metadata).map_err(|error| {
        SystemMemoryOwnerError::capacity_failure("xasr_runtime_quote", error.to_string())
    })?;
    let mut quote =
        PreparedRuntimeQuoteBuilder::new::<XasrZipformerPreparedRuntime>(pack_content_id);
    for values in [
        &metadata.num_encoder_layers,
        &metadata.encoder_dims,
        &metadata.query_head_dims,
        &metadata.value_head_dims,
        &metadata.num_heads,
        &metadata.cnn_module_kernels,
        &metadata.left_context_len,
        &metadata.downsampling_factors,
    ] {
        quote.add_owned_elements::<usize>(
            u64::try_from(values.len()).map_err(|_| {
                SystemMemoryOwnerError::capacity_failure(
                    "xasr_runtime_quote",
                    "xasr metadata vector length does not fit u64",
                )
            })?,
            "xasr metadata vectors",
        )?;
    }

    let tokens = gguf_metadata
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or_else(|| {
            SystemMemoryOwnerError::capacity_failure(
                "xasr_runtime_quote",
                "xasr tokenizer metadata is missing",
            )
        })?;
    quote.add_owned_elements::<String>(
        u64::try_from(tokens.len()).map_err(|_| {
            SystemMemoryOwnerError::capacity_failure(
                "xasr_runtime_quote",
                "xasr tokenizer token count does not fit u64",
            )
        })?,
        "xasr tokenizer descriptors",
    )?;
    for token in tokens {
        quote.add_owned_bytes(
            u64::try_from(token.capacity()).map_err(|_| {
                SystemMemoryOwnerError::capacity_failure(
                    "xasr_runtime_quote",
                    "xasr tokenizer token capacity does not fit u64",
                )
            })?,
            "xasr tokenizer token text",
        )?;
    }

    quote.add_owned_elements::<super::encoder_weights::XasrEncoderStackWeights>(
        u64::try_from(metadata.num_stacks).map_err(|_| {
            SystemMemoryOwnerError::capacity_failure(
                "xasr_runtime_quote",
                "xasr stack count does not fit u64",
            )
        })?,
        "xasr encoder stack descriptors",
    )?;
    quote.add_owned_elements::<super::encoder_weights::XasrEncoderLayerWeights>(
        u64::try_from(metadata.total_encoder_layers()).map_err(|_| {
            SystemMemoryOwnerError::capacity_failure(
                "xasr_runtime_quote",
                "xasr layer count does not fit u64",
            )
        })?,
        "xasr encoder layer descriptors",
    )?;

    for tensor in tensor_index.tensors() {
        let device_head_tensor = matches!(head, XasrHeadPlan::Graph { .. })
            && (tensor.name.starts_with("decoder.") || tensor.name.starts_with("joiner."));
        if device_head_tensor {
            // The graph head keeps these tensors only in its native
            // WEIGHTS arena. The shared ggml layer admits that buffer and its
            // metadata contexts independently; no host-f32 copy survives load.
            continue;
        }
        let native_encoder_linear = tensor.rank() == 2
            && tensor.name.ends_with(".weight")
            && !tensor.name.starts_with("decoder.")
            && !tensor.name.starts_with("joiner.");
        if native_encoder_linear {
            // StoredLinear name + owned-payload metadata name/type/dims +
            // payload's platform-sized dims. Mmap bytes remain zero-copy.
            quote.add_owned_bytes(
                u64::try_from(tensor.name.capacity())
                    .ok()
                    .and_then(|bytes| bytes.checked_mul(2))
                    .ok_or_else(|| {
                        SystemMemoryOwnerError::capacity_failure(
                            "xasr_runtime_quote",
                            "xasr native tensor name bytes overflowed",
                        )
                    })?,
                "xasr native tensor names",
            )?;
            quote.add_owned_bytes(
                u64::try_from(tensor.type_name.capacity()).map_err(|_| {
                    SystemMemoryOwnerError::capacity_failure(
                        "xasr_runtime_quote",
                        "xasr native tensor type-name bytes do not fit u64",
                    )
                })?,
                "xasr native tensor type name",
            )?;
            let rank = u64::try_from(tensor.dims.capacity()).map_err(|_| {
                SystemMemoryOwnerError::capacity_failure(
                    "xasr_runtime_quote",
                    "xasr native tensor rank does not fit u64",
                )
            })?;
            quote.add_owned_elements::<u64>(rank, "xasr native metadata dims")?;
            quote.add_owned_elements::<usize>(rank, "xasr native payload dims")?;
            continue;
        }

        quote.add_tensor_f32(tensor_index, &tensor.name)?;
        if tensor.rank() >= 2 {
            quote.add_owned_bytes(
                u64::try_from(tensor.name.capacity()).map_err(|_| {
                    SystemMemoryOwnerError::capacity_failure(
                        "xasr_runtime_quote",
                        "xasr f32 tensor name bytes do not fit u64",
                    )
                })?,
                "xasr f32 tensor name",
            )?;
        }
        if tensor.rank() >= 3 {
            quote.add_owned_elements::<usize>(
                u64::try_from(tensor.dims.capacity()).map_err(|_| {
                    SystemMemoryOwnerError::capacity_failure(
                        "xasr_runtime_quote",
                        "xasr f32 tensor rank does not fit u64",
                    )
                })?,
                "xasr f32 tensor dims",
            )?;
        }
    }
    quote.finish()
}

impl XasrZipformerPreparedRuntime {
    pub(super) fn from_reader_metadata(
        reader: &GgufTensorDataReader,
        gguf_metadata: &GgufMetadata,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, String> {
        let speculative_blank_batch = xasr_zipformer_speculative_blank_batch(backend);
        Self::from_reader_metadata_with_speculation(
            reader,
            gguf_metadata,
            backend,
            speculative_blank_batch,
        )
    }

    fn from_reader_metadata_with_speculation(
        reader: &GgufTensorDataReader,
        gguf_metadata: &GgufMetadata,
        backend: GgmlCpuGraphBackend,
        speculative_blank_batch: bool,
    ) -> Result<Self, String> {
        let graph_config = xasr_zipformer_encoder_graph_config(backend);
        Self::from_reader_metadata_with_graph_config(
            reader,
            gguf_metadata,
            graph_config,
            XasrHeadPlan::for_request(backend, speculative_blank_batch),
        )
    }

    pub(super) fn from_cpu_weights(
        weights: &XasrCpuWeights,
        graph_config: crate::ggml_runtime::GgmlCpuGraphConfig,
    ) -> Result<Self, String> {
        let encoder = XasrZipformerEncoderGraph::new_ggml_cpu_full_encoder(
            Arc::clone(&weights.metadata),
            Arc::clone(&weights.encoder),
            graph_config,
        )
        .map_err(|error| error.to_string())?;
        Ok(Self {
            metadata: Arc::clone(&weights.metadata),
            tokenizer: Arc::clone(&weights.tokenizer),
            encoder,
            decode_backend: XasrPreparedDecodeBackend::Host(Arc::clone(&weights.head)),
            // Shared model data and lazy native graph allocations have separate leases.
            retained_system_memory_bytes: 0,
        })
    }

    fn from_reader_metadata_with_graph_config(
        reader: &GgufTensorDataReader,
        gguf_metadata: &GgufMetadata,
        graph_config: crate::ggml_runtime::GgmlCpuGraphConfig,
        head: XasrHeadPlan,
    ) -> Result<Self, String> {
        let metadata =
            parse_xasr_zipformer_execution_metadata(gguf_metadata).map_err(|e| e.to_string())?;
        let tokenizer = XasrZipformerTokenizer::from_metadata(gguf_metadata, metadata.blank_id)?;
        let backend = graph_config.backend;
        let weights_profile = xasr_profile_start();
        let encoder_weights =
            load_xasr_encoder_weights(reader, &metadata).map_err(|e| e.to_string())?;
        xasr_profile_log("encoder_weights", weights_profile, format_args!(""));
        let mut retained = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        retained.add(metadata.retained_system_memory_bytes()?, "xasr metadata")?;
        retained.add(tokenizer.retained_system_memory_bytes()?, "xasr tokenizer")?;
        retained.add(
            encoder_weights.retained_system_memory_bytes()?,
            "xasr encoder weights",
        )?;
        let metadata = Arc::new(metadata);
        let encoder = XasrZipformerEncoderGraph::new_ggml_cpu_full_encoder(
            Arc::clone(&metadata),
            encoder_weights,
            graph_config,
        )
        .map_err(|e| e.to_string())?;
        let decode_backend = match head {
            XasrHeadPlan::Host => {
                let (host, bytes) = XasrHostDecodeBackend::load(reader, &metadata)?;
                retained.add(bytes, "xasr host head weights")?;
                XasrPreparedDecodeBackend::Host(Arc::new(host))
            }
            XasrHeadPlan::Graph {
                speculative_blank_batch,
            } => {
                let head_profile = xasr_profile_start();
                let device =
                    XasrDeviceHead::new(reader, &metadata, backend, speculative_blank_batch)?;
                xasr_profile_log("device_head_init", head_profile, format_args!(""));
                retained.add(
                    device.retained_system_memory_bytes(),
                    "xasr device predictor and joiner",
                )?;
                XasrPreparedDecodeBackend::Device(Box::new(device))
            }
        };
        let retained_system_memory_bytes = retained.finish();
        Ok(Self {
            decode_backend,
            metadata,
            tokenizer: Arc::new(tokenizer),
            encoder,
            retained_system_memory_bytes,
        })
    }

    pub(super) fn transcribe(
        &mut self,
        samples: &[f32],
        is_canceled: &dyn Fn() -> bool,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    ) -> Result<XasrGreedyDecodeResult, String> {
        let features = Self::prepare_features(samples)?;
        self.transcribe_features(&features, is_canceled, decode_work_progress)
            .map_err(|e| e.to_string())
    }

    pub(super) fn prepare_features(samples: &[f32]) -> Result<XasrFbankFeatures, String> {
        let fbank_profile = xasr_profile_start();
        let frontend = XasrFbankFrontend::new();
        // Batch decode is one shot, so the whole input is the final flush:
        // append the tail padding here (the streaming path adds the same
        // padding in `XasrIncrementalDecoder::finish`).
        let padded;
        let samples = if samples.is_empty() {
            samples
        } else {
            let mut buffer = Vec::with_capacity(samples.len() + XASR_FINAL_FLUSH_TAIL_PAD_SAMPLES);
            buffer.extend_from_slice(samples);
            buffer.resize(samples.len() + XASR_FINAL_FLUSH_TAIL_PAD_SAMPLES, 0.0);
            padded = buffer;
            padded.as_slice()
        };
        let features = frontend
            .features_from_samples(samples)
            .map_err(|e| e.to_string())?;
        xasr_profile_log(
            "fbank",
            fbank_profile,
            format_args!("samples={} frames={}", samples.len(), features.n_frames),
        );

        Ok(features)
    }

    pub(super) fn transcribe_features(
        &mut self,
        features: &XasrFbankFeatures,
        is_canceled: &dyn Fn() -> bool,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    ) -> Result<XasrGreedyDecodeResult, DecodeError> {
        let total_profile = xasr_profile_start();
        let mut state = self.new_decode_state();
        self.decode_available_chunks(
            &mut state,
            features,
            true,
            is_canceled,
            decode_work_progress,
        )?;
        let text = self.decode_text(state.emitted_token_ids())?;
        xasr_profile_log(
            "decode_total",
            total_profile,
            format_args!(
                "chunks={} encoder_frames={}",
                state.chunk_index, state.encoder_frames
            ),
        );
        Ok(XasrGreedyDecodeResult {
            token_ids: state.emitted,
            emit_frames: state.emitted_frames,
            emit_probabilities: state.emitted_probabilities,
            encoder_frames: state.encoder_frames,
            text,
        })
    }

    pub(super) fn new_decode_state(&self) -> XasrChunkedDecodeState {
        let context = match &self.decode_backend {
            XasrPreparedDecodeBackend::Host(host) => host.decoder.initial_context(),
            XasrPreparedDecodeBackend::Device(device) => device.initial_context(),
        };
        XasrChunkedDecodeState::new(context)
    }

    /// Feature-frame count the very first streaming chunk needs before
    /// [`Self::decode_available_chunks`] will process it (`first_chunk` skips
    /// the steady-state `remaining <= WARMUP_FRAMES` early-out, but still
    /// requires the full `chunk_hop + WARMUP_FRAMES` window for a non-final
    /// push). Exposed so a driver can size a streaming warm-up's silence
    /// buffer to clear this threshold without duplicating the arithmetic
    /// here.
    pub(super) fn first_chunk_input_frames(&self) -> Result<usize, String> {
        self.metadata
            .decode_chunk_len
            .checked_add(XASR_ZIPFORMER_STREAMING_WARMUP_FRAMES)
            .ok_or_else(|| "xasr chunk frame count overflows".to_string())
    }

    /// Test-only: whether the full-encoder GGML runner (the lazily built,
    /// process-lifetime resident graph -- see `encoder_graph_runner_init` in
    /// `encoder_graph.rs`) has already been initialized. Lets a warm-up test
    /// assert the expensive first-encode cost already happened, instead of
    /// scraping `OPENASR_XASR_PROFILE` log lines.
    #[cfg(test)]
    pub(super) fn encoder_runner_is_initialized(&self) -> bool {
        self.encoder.full_encoder_runner_is_initialized()
    }

    pub(super) fn decode_available_chunks(
        &mut self,
        state: &mut XasrChunkedDecodeState,
        features: &XasrFbankFeatures,
        final_flush: bool,
        is_canceled: &dyn Fn() -> bool,
        decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    ) -> Result<usize, DecodeError> {
        let mut new_tokens = 0usize;
        let mut greedy_elapsed = Duration::ZERO;
        let mut processed_chunks = 0usize;

        loop {
            let outcome = self.decode_next_chunk(state, features, final_flush, is_canceled)?;
            if !outcome.processed {
                break;
            }
            new_tokens = new_tokens
                .checked_add(outcome.new_tokens)
                .ok_or_else(|| "xasr emitted token count overflows".to_string())?;
            greedy_elapsed += outcome.greedy_elapsed;
            processed_chunks = processed_chunks
                .checked_add(1)
                .ok_or_else(|| "xasr processed chunk count overflows".to_string())?;
            if let Some(observer) = decode_work_progress {
                observer.report(
                    state.feature_cursor.min(features.n_frames),
                    features.n_frames,
                );
            }
        }

        if processed_chunks > 0 {
            xasr_profile_log_duration(
                "greedy",
                greedy_elapsed,
                format_args!("chunks={processed_chunks} new_tokens={new_tokens}"),
            );
        }
        Ok(new_tokens)
    }

    /// Decodes exactly one streaming hop from `features` at the current
    /// `state.feature_cursor`, mirroring a single iteration of the loop
    /// [`Self::decode_available_chunks`] runs. Returns `processed = false` (a
    /// no-op that advances nothing) when the same break conditions that end
    /// that loop are met, so a caller can drive hops one at a time and inspect
    /// each hop's emissions between steps. That single-step control is what the
    /// final-flush early exit in `XasrIncrementalDecoder::finish` needs to stop
    /// padding once the model has settled, without duplicating the chunk
    /// geometry or the encoder/greedy plumbing. `decode_available_chunks` stays
    /// the batch / steady-state entry point and preserves its exact semantics by
    /// looping over this method.
    pub(super) fn decode_next_chunk(
        &mut self,
        state: &mut XasrChunkedDecodeState,
        features: &XasrFbankFeatures,
        final_flush: bool,
        is_canceled: &dyn Fn() -> bool,
    ) -> Result<HopDecodeOutcome, DecodeError> {
        if is_canceled() {
            return Err(DecodeError::Canceled);
        }
        let chunk_hop = self.metadata.decode_chunk_len;
        let chunk_input_frames = chunk_hop
            .checked_add(XASR_ZIPFORMER_STREAMING_WARMUP_FRAMES)
            .ok_or_else(|| "xasr chunk frame count overflows".to_string())?;

        if state.feature_cursor >= features.n_frames {
            return Ok(HopDecodeOutcome::skipped());
        }
        let remaining = features.n_frames - state.feature_cursor;
        if !state.first_chunk && remaining <= XASR_ZIPFORMER_STREAMING_WARMUP_FRAMES {
            return Ok(HopDecodeOutcome::skipped());
        }
        if !final_flush {
            let end_frame = state
                .feature_cursor
                .checked_add(chunk_input_frames)
                .ok_or_else(|| "xasr chunk end frame overflows".to_string())?;
            if end_frame > features.n_frames {
                return Ok(HopDecodeOutcome::skipped());
            }
        }

        let real_chunk_frames = if final_flush {
            remaining.min(chunk_input_frames)
        } else {
            chunk_input_frames
        };
        let input = XasrEncoderFeatureInput::new(
            chunk_input_frames,
            features.n_mels,
            feature_chunk_rows(
                features,
                state.feature_cursor,
                real_chunk_frames,
                chunk_input_frames,
            )?,
        )
        .map_err(|e| e.to_string())?;
        let chunk_profile = xasr_profile_start();
        let chunk = self
            .encoder
            .encode_streaming_chunk_from_features(&input, state.encoder_state.as_ref())
            .map_err(|e| match e {
                XasrEncoderGraphError::Ggml {
                    source: crate::ggml_runtime::GgmlCpuGraphError::Aborted,
                    ..
                } => DecodeError::Canceled,
                other => DecodeError::Failed(other.to_string()),
            })?;
        xasr_profile_log(
            "encoder_chunk",
            chunk_profile,
            format_args!(
                "chunk={} cursor={} real_frames={} padded_frames={} output_frames={}",
                state.chunk_index,
                state.feature_cursor,
                real_chunk_frames,
                chunk_input_frames,
                chunk.output.frames
            ),
        );

        // The chunk's emissions index encoder frames from the offset the
        // stream had before this chunk's output was appended.
        let chunk_frame_offset = state.encoder_frames;
        state.encoder_frames = state
            .encoder_frames
            .checked_add(chunk.output.frames)
            .ok_or_else(|| "xasr encoder frame count overflows".to_string())?;
        let greedy_profile = xasr_profile_start();
        let emitted = match &mut self.decode_backend {
            XasrPreparedDecodeBackend::Host(host) => greedy_decode_frames_incremental(
                &chunk.output.rows,
                chunk.output.frames,
                self.metadata.encoder_output_dim(),
                &host.decoder,
                &host.joiner,
                self.metadata.blank_id,
                DEFAULT_MAX_SYMBOLS_PER_FRAME,
                &mut state.context,
                &mut state.emitted,
                &mut state.emitted_frames,
                &mut state.emitted_probabilities,
                chunk_frame_offset,
                is_canceled,
            )?,
            XasrPreparedDecodeBackend::Device(device) => {
                greedy_decode_frames_incremental_with_backend(
                    &chunk.output.rows,
                    chunk.output.frames,
                    self.metadata.encoder_output_dim(),
                    device.as_mut(),
                    self.metadata.blank_id,
                    DEFAULT_MAX_SYMBOLS_PER_FRAME,
                    &mut state.context,
                    &mut state.emitted,
                    &mut state.emitted_frames,
                    &mut state.emitted_probabilities,
                    chunk_frame_offset,
                    is_canceled,
                )?
            }
        };
        let greedy_elapsed =
            greedy_profile.map_or(Duration::ZERO, |started_at| started_at.elapsed());
        state.encoder_state = Some(chunk.state);
        let advance = chunk_hop.min(remaining);
        state.feature_cursor = state
            .feature_cursor
            .checked_add(advance)
            .ok_or_else(|| "xasr chunk cursor overflows".to_string())?;
        state.first_chunk = false;
        state.chunk_index = state
            .chunk_index
            .checked_add(1)
            .ok_or_else(|| "xasr chunk index overflows".to_string())?;

        Ok(HopDecodeOutcome {
            new_tokens: emitted,
            processed: true,
            greedy_elapsed,
        })
    }

    pub(super) fn decode_text(&self, token_ids: &[u32]) -> Result<String, String> {
        self.tokenizer.decode(token_ids)
    }

    pub(super) fn tokenizer(&self) -> &XasrZipformerTokenizer {
        &self.tokenizer
    }
}

fn feature_chunk_rows(
    features: &XasrFbankFeatures,
    start_frame: usize,
    real_frames: usize,
    padded_frames: usize,
) -> Result<Vec<f32>, String> {
    if features.n_mels == 0 {
        return Err("xasr feature dimension must be non-zero".to_string());
    }
    if real_frames == 0 || real_frames > padded_frames {
        return Err(format!(
            "xasr invalid chunk shape real_frames={real_frames}, padded_frames={padded_frames}"
        ));
    }
    let expected = features
        .n_frames
        .checked_mul(features.n_mels)
        .ok_or_else(|| "xasr feature shape overflows".to_string())?;
    if features.data.len() != expected {
        return Err(format!(
            "xasr feature data has {} values, expected {expected}",
            features.data.len()
        ));
    }
    let end_frame = start_frame
        .checked_add(real_frames)
        .ok_or_else(|| "xasr chunk end frame overflows".to_string())?;
    if end_frame > features.n_frames {
        return Err(format!(
            "xasr chunk end frame {end_frame} exceeds feature frames {}",
            features.n_frames
        ));
    }

    let mut rows = Vec::with_capacity(
        padded_frames
            .checked_mul(features.n_mels)
            .ok_or_else(|| "xasr padded feature chunk shape overflows".to_string())?,
    );
    for frame_offset in 0..padded_frames {
        let source_frame = if frame_offset < real_frames {
            start_frame + frame_offset
        } else {
            end_frame - 1
        };
        let start = source_frame
            .checked_mul(features.n_mels)
            .ok_or_else(|| "xasr chunk source start overflows".to_string())?;
        let end = start
            .checked_add(features.n_mels)
            .ok_or_else(|| "xasr chunk source end overflows".to_string())?;
        rows.extend_from_slice(&features.data[start..end]);
    }
    Ok(rows)
}

fn xasr_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_truthy(XASR_PROFILE_ENV))
}

fn env_truthy(name: &str) -> bool {
    std::env::var_os(name)
        .and_then(|value| value.into_string().ok())
        .is_some_and(|value| {
            let value = value.trim();
            !value.is_empty()
                && !value.eq_ignore_ascii_case("0")
                && !value.eq_ignore_ascii_case("false")
        })
}

fn xasr_profile_start() -> Option<Instant> {
    xasr_profile_enabled().then(Instant::now)
}

fn xasr_profile_log(stage: &str, started_at: Option<Instant>, detail: std::fmt::Arguments<'_>) {
    if let Some(started_at) = started_at {
        xasr_profile_log_duration(stage, started_at.elapsed(), detail);
    }
}

fn xasr_profile_log_duration(stage: &str, elapsed: Duration, detail: std::fmt::Arguments<'_>) {
    if xasr_profile_enabled() {
        eprintln!(
            "openasr_xasr_profile stage={stage} elapsed_ms={:.3} {detail}",
            elapsed.as_secs_f64() * 1000.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_gpu_lane(
        provider: crate::device::execution_route::ExecutionProvider,
        stable_id: &str,
        physical_id: &str,
    ) -> ExecutionLaneKey {
        let candidate = crate::device::execution_policy::ExecutionCandidate {
            device: crate::device::execution_policy::ExecutionDeviceSnapshot {
                route: crate::device::execution_route::ResolvedExecutionRoute {
                    provider,
                    stable_id: stable_id.to_string(),
                    registry_ordinal: 0,
                    kind: crate::device::execution_route::RouteDeviceKind::Accelerated,
                    addressability:
                        crate::device::execution_route::DeviceAddressability::ExactlyAddressable {
                            physical_key: crate::device::execution_route::PhysicalResourceKey::new(
                                physical_id,
                            )
                            .expect("physical test id"),
                        },
                },
                ggml_kind: crate::ggml_runtime::GgmlBackendKind::Gpu,
                memory: None,
                buffer_alignment: None,
            },
            placement: crate::device::execution_policy::ExecutionPlacement::FullDevice,
        };
        ExecutionLaneKey::from_candidate(&candidate, GgmlCpuGraphBackend::Gpu)
            .expect("exact test lane")
    }

    #[test]
    fn checkout_plan_uses_request_lane_instead_of_ambient_tls_lane() {
        let requested = exact_gpu_lane(
            crate::device::execution_route::ExecutionProvider::Cuda,
            "CUDA1",
            "0000:02:00.0",
        );
        let ambient = exact_gpu_lane(
            crate::device::execution_route::ExecutionProvider::Vulkan,
            "Vulkan0",
            "0000:03:00.0",
        );
        let _ambient = install_resolved_execution_lane(ambient.clone());
        assert_eq!(
            crate::models::native_execution_services::current_execution_lane(),
            Some(ambient.clone())
        );

        let preflight = crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight();
        let plan = plan_prepared_runtime_checkout(&preflight, GgmlCpuGraphBackend::Gpu, &requested)
            .expect("request lane must plan without ambient re-resolution");

        assert_eq!(
            plan.key.1,
            requested.for_stage(
                GgmlCpuGraphBackend::Gpu,
                crate::device::execution_policy::ExecutionPlacement::FullDevice,
            )
        );
        assert_ne!(plan.key.1, ambient);
        assert_eq!(
            crate::models::native_execution_services::current_execution_lane(),
            Some(ambient)
        );
    }

    #[test]
    fn strict_cpu_trace_never_reuses_a_host_joiner() {
        use crate::models::native_execution_services::{
            current_execution_lane_key, install_execution_receipt_collector,
        };
        let preflight = crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight();
        let backend = GgmlCpuGraphBackend::Cpu;
        let lane = current_execution_lane_key(backend);
        let key = || {
            plan_prepared_runtime_checkout(&preflight, backend, &lane)
                .unwrap()
                .key
        };
        let normal = key();
        let receipt = crate::NativeExecutionReceiptCollector::new();
        let _scope = install_execution_receipt_collector(Some(receipt.clone()));
        assert_eq!(
            normal,
            key(),
            "ordinary execution telemetry keeps the host joiner"
        );
        receipt.enable_full_graph_trace();
        let traced = key();
        assert_ne!(traced, normal);
        assert!(!xasr_zipformer_encoder_graph_config(backend).use_scheduler);
        assert!(
            !super::super::graph_config::xasr_zipformer_device_head_graph_config(backend)
                .use_scheduler
        );
        receipt.enable_full_logits_trace();
        assert_eq!(traced, key());
        drop(_scope);
        assert_eq!(normal, key());
    }

    fn xasr_test_pack_or_skip(file_name: &str) -> Option<PathBuf> {
        let pack = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/xasr-test/out")
            .join(file_name);
        if pack.exists() {
            Some(pack)
        } else {
            eprintln!("skipping: xasr pack absent at {}", pack.display());
            None
        }
    }

    #[test]
    #[ignore = "host-local: requires the X-ASR fp16 pack under tmp/xasr-test/out"]
    fn idle_unload_clears_the_pool_and_the_next_checkout_rebuilds_cleanly() {
        let Some(pack) = xasr_test_pack_or_skip("xasr-zh-en-onnx-fp16.oasr") else {
            return;
        };

        let resolved_backend = crate::ggml_runtime::GgmlCpuGraphConfig::runtime_default().backend;
        let preflight = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack)
            .expect("runtime preflight");
        let pool = new_runtime_actor_pool();
        let execution_lane =
            crate::models::native_execution_services::current_execution_lane_key(resolved_backend);
        let runtime =
            checkout_prepared_runtime(&pool, &preflight, resolved_backend, &execution_lane)
                .expect("first checkout must build");
        drop(runtime);
        assert_eq!(pool.usage_for_test().0, 1);

        pool.clear();
        assert_eq!(pool.usage_for_test(), (0, 0));

        let rebuilt =
            checkout_prepared_runtime(&pool, &preflight, resolved_backend, &execution_lane)
                .expect("checkout after clear must rebuild");
        let samples = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.05)
            .collect::<Vec<_>>();
        let result = rebuilt
            .call_mut(move |runtime| runtime.transcribe(&samples, &|| false, None))
            .expect("rebuilt actor must remain live")
            .expect("rebuilt runtime must decode");
        assert!(result.text.is_char_boundary(result.text.len()));
    }

    #[test]
    fn feature_chunk_rows_pads_tail_with_last_frame() {
        let features = XasrFbankFeatures {
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            n_frames: 3,
            n_mels: 2,
        };

        let rows = feature_chunk_rows(&features, 1, 2, 4).expect("chunk rows");

        assert_eq!(rows, vec![3.0, 4.0, 5.0, 6.0, 5.0, 6.0, 5.0, 6.0]);
    }

    #[test]
    #[ignore = "host-local: requires OPENASR_XASR_RESIDENT_PACK and OPENASR_XASR_RESIDENT_PROVIDER=cuda|vulkan"]
    fn exact_device_resident_state_resets_between_reused_runtime_requests() {
        use crate::device::execution_route::ExecutionProvider;
        use crate::ggml_runtime::{
            RequestBackendPreference, install_request_backend_override,
            load_runtime_source_metadata_and_tensor_index,
        };

        let pack = std::env::var_os("OPENASR_XASR_RESIDENT_PACK")
            .map(PathBuf::from)
            .filter(|path| path.is_file())
            .expect("OPENASR_XASR_RESIDENT_PACK must identify a verified local pack");
        let provider_label = std::env::var("OPENASR_XASR_RESIDENT_PROVIDER")
            .expect("OPENASR_XASR_RESIDENT_PROVIDER must be cuda or vulkan")
            .trim()
            .to_ascii_lowercase();
        let provider = match provider_label.as_str() {
            "cuda" => ExecutionProvider::Cuda,
            "vulkan" => ExecutionProvider::Vulkan,
            _ => panic!("OPENASR_XASR_RESIDENT_PROVIDER must be cuda or vulkan"),
        };
        let route = crate::device::execution_route::enumerate_compute_devices_from_ggml(
            &crate::ggml_runtime::ggml_available_devices(),
        )
        .into_iter()
        .find(|device| device.provider == provider)
        .unwrap_or_else(|| panic!("requested X-ASR provider is unavailable"))
        .to_resolved_route();
        let stable_id = route.stable_id.clone();
        let _route = install_request_backend_override(Some(RequestBackendPreference::Exact(route)));

        let preflight = load_runtime_source_metadata_and_tensor_index(&pack)
            .expect("X-ASR resident pack preflight");
        let reader = build_runtime_tensor_reader_from_preflight(&preflight)
            .expect("X-ASR resident pack reader");
        let mut runtime = XasrZipformerPreparedRuntime::from_reader_metadata_with_speculation(
            &reader,
            &preflight.metadata,
            GgmlCpuGraphBackend::Gpu,
            true,
        )
        .expect("X-ASR exact resident runtime");
        let wav = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav");
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            wav,
            "xasr resident-state parity fixture",
            "xasr resident-state parity fixture",
        )
        .expect("JFK fixture should load");

        let first = runtime
            .transcribe(&samples, &|| false, None)
            .expect("first X-ASR resident request");
        let first_state = runtime
            .encoder
            .resident_state_for_test()
            .expect("first request must leave resident state");
        let resident_bytes = runtime
            .encoder
            .resident_allocation_for_test()
            .expect("resident graph allocations must be observable");
        let resident_node_counts = runtime
            .encoder
            .resident_native_node_counts_for_test()
            .expect("resident prepared graph node counts must be observable");
        let first_embed_graph = runtime
            .encoder
            .embed_persistent_graph_for_test()
            .expect("encoder-embed persistent graph must be observable");
        let second = runtime
            .transcribe(&samples, &|| false, None)
            .expect("second X-ASR resident request");
        let second_state = runtime
            .encoder
            .resident_state_for_test()
            .expect("second request must leave resident state");
        let second_embed_graph = runtime
            .encoder
            .embed_persistent_graph_for_test()
            .expect("encoder-embed persistent graph must remain observable");
        let device_head_node_counts = match &runtime.decode_backend {
            XasrPreparedDecodeBackend::Device(device) => device
                .persistent_graph_node_counts_for_test()
                .into_iter()
                .map(|count| count.expect("device-head graph must be prepared"))
                .collect::<Vec<_>>(),
            XasrPreparedDecodeBackend::Host(_) => {
                panic!("exact accelerated X-ASR runtime must use the device head")
            }
        };

        assert_eq!(first.text, second.text);
        assert_eq!(first.token_ids, second.token_ids);
        assert_eq!(first.emit_frames, second.emit_frames);
        assert_eq!(first.encoder_frames, second.encoder_frames);
        assert!(
            first_state.1 > 0,
            "first request must advance resident hops"
        );
        assert!(
            resident_bytes.0 > 0 && resident_bytes.1 > 0 && resident_bytes.2 > 0,
            "resident graph and cache allocations must be non-zero"
        );
        assert_eq!(
            resident_node_counts.0, resident_node_counts.1,
            "both resident bank directions must use the same prepared topology"
        );
        assert!(
            resident_node_counts.0 > 0,
            "resident prepared graph must contain native nodes"
        );
        // Fused Swoosh leaves 4,214 nodes on both prepared bank directions.
        // Keep bounded maintenance headroom while ensuring that the former
        // 4,594-node composed-Swoosh topology cannot return unnoticed.
        assert!(
            resident_node_counts.0 <= 4_450,
            "resident prepared graph exceeded the X-ASR native-node budget: {}",
            resident_node_counts.0
        );
        assert_eq!(first_state.1, second_state.1);
        assert_eq!(
            second_state.2,
            usize::try_from(second_state.1 % 2).expect("resident bank parity fits usize"),
            "active bank must alternate once per successful hop"
        );
        assert!(
            second_state.0 > first_state.0,
            "second request must claim a fresh resident generation"
        );
        assert_eq!(
            first_embed_graph, second_embed_graph,
            "fixed encoder-embed geometry must reuse one prepared graph across requests"
        );
        assert_eq!(
            second_embed_graph.0, 1,
            "fixed encoder-embed geometry must be built exactly once"
        );
        assert!(
            second_embed_graph.1 > 0,
            "encoder-embed prepared graph must contain native nodes"
        );
        assert!(
            second_embed_graph.1 <= 256,
            "encoder-embed prepared graph exceeded its native-node budget: {}",
            second_embed_graph.1
        );
        assert_eq!(
            device_head_node_counts.len(),
            3,
            "Exact CUDA/Vulkan X-ASR must keep projection, joint, and speculative-blank graphs"
        );
        assert!(
            device_head_node_counts.iter().all(|&count| count > 0),
            "all X-ASR device-head graphs must contain native nodes: {device_head_node_counts:?}"
        );
        assert!(
            device_head_node_counts.iter().all(|&count| count <= 16),
            "X-ASR device-head graph exceeded its native-node budget: {device_head_node_counts:?}"
        );
        eprintln!(
            "XASR_RESIDENT_RESET provider={provider_label} stable_id={stable_id} requests=2 hops={} final_bank={} native_nodes_per_session={} embed_graph_builds={} embed_native_nodes={} device_head_native_nodes={device_head_node_counts:?} session0_bytes={} session1_bytes={} cache_bytes={} text_sha256={}",
            second_state.1,
            second_state.2,
            resident_node_counts.0,
            second_embed_graph.0,
            second_embed_graph.1,
            resident_bytes.0,
            resident_bytes.1,
            resident_bytes.2,
            crate::testing::benchmark_sha256_bytes([second.text.as_bytes()]),
        );
    }

    #[test]
    fn decoded_emitted_history_rebase_stays_bounded_across_many_soft_splits() {
        const CAP: usize = 8;
        let mut state = XasrChunkedDecodeState::new(vec![0, 0]);

        for split in 0..100usize {
            for offset in 0..23usize {
                let token = 1 + ((split + offset) % 7) as u32;
                state.emitted.push(token);
                state.emitted_frames.push(split * 100 + offset);
                state.emitted_probabilities.push(0.9);
            }
            let mut decoded_tokens = state.emitted_history_len();

            let dropped = state.rebase_decoded_emitted_history(decoded_tokens, CAP);
            decoded_tokens -= dropped;

            assert!(
                state.emitted_history_len() <= CAP,
                "split {split} kept {} tokens above cap {CAP}",
                state.emitted_history_len()
            );
            assert_eq!(decoded_tokens, state.emitted_history_len());
            assert_eq!(state.emitted_frames.len(), state.emitted_history_len());
            assert_eq!(
                state.emitted_probabilities.len(),
                state.emitted_history_len()
            );
        }
    }
}
