use crate::models::tensor_binding::render_shape;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

use crate::ggml_runtime::{
    GgmlComputeOutput, GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphError,
    GgmlCpuGraphRunner, GgmlCpuTensor, GgmlGraphRebuildReason, GgmlPersistentGraphSession,
    GgmlSelectionEvidenceRef, GgmlStaticTensor, GgmlStaticTensorArena,
    GgufOwnedWeightTensorPayload, GgufTensorDataReadError, GgufTensorDataReader,
    env_toggle_with_raw,
};

use super::LlmWeightHandle;
use super::config::{qwen_decoder_graph_config, qwen_runtime_graph_config};
const OUTPUT_NORM_WEIGHT_TENSOR_NAME: &str = "output_norm.weight";
const OUTPUT_WEIGHT_TENSOR_NAME: &str = "output.weight";
use crate::ggml_runtime::GgmlLoadedWeightContext;
pub(crate) const DEFAULT_RMS_NORM_EPSILON: f32 = 1e-6;
// The longest graph is input -> RMS norm -> affine -> projection -> first-max
// argmax. Keep a small structural margin for metadata-only views without
// coupling this helper to the whole decoder's much larger graph budget.
const QWEN3_LLM_LOGITS_GRAPH_NODE_CAPACITY: usize = 64;
const QWEN3_LLM_LOGITS_STATIC_TENSOR_COUNT: usize = 2;
const OPENASR_QWEN3_LLM_LOGITS_GGML_ENV: &str = "OPENASR_QWEN3_LLM_LOGITS_GGML";
static NEXT_LOGITS_HEAD_RUNTIME_IDENTITY: AtomicU64 = AtomicU64::new(1);

fn next_logits_head_runtime_identity() -> u64 {
    NEXT_LOGITS_HEAD_RUNTIME_IDENTITY
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .expect("qwen logits-head runtime identity space exhausted")
}

#[derive(Debug, Clone)]
pub(crate) struct Qwen3AsrLlmLogitsHead {
    runtime_identity: u64,
    d_model: usize,
    vocab_size: usize,
    rms_norm_epsilon: f32,
    output_norm_weight: Vec<f32>,
    output_weight_tensor_name: &'static str,
    output_weight_values: Option<Vec<f32>>,
    output_weight_layout: OutputWeightLayout,
    ggml_output_weight: Option<OwnedGgmlLogitsWeight>,
}

/// Mutable native logits graph owned by the decoder runtime that consumes it.
/// Prepared weights remain host-neutral and shareable, while this graph runner
/// and its static arena are pinned to one concrete execution lane and follow
/// that decoder owner's eviction lifetime.
pub(crate) struct Qwen3AsrLlmLogitsHeadRuntime {
    head_runtime_identity: u64,
    executor: Option<Qwen3AsrLlmLogitsHeadGraphExecutor>,
    last_compute_evidence: Option<GgmlSelectionEvidenceRef>,
}

impl fmt::Debug for Qwen3AsrLlmLogitsHeadRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Qwen3AsrLlmLogitsHeadRuntime")
            .field("head_runtime_identity", &self.head_runtime_identity)
            .field("native_executor", &self.executor.is_some())
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputWeightLayout {
    HiddenVocab,
    VocabHidden,
}

#[derive(Debug, Error)]
pub(crate) enum Qwen3AsrLlmLogitsHeadError {
    #[error("qwen3-asr llm logits head tensor read failed: {reason}")]
    TensorReadFailed { reason: String },
    #[error("qwen3-asr llm logits head tensor '{tensor_name}' has invalid shape {shape}: {reason}")]
    InvalidTensorShape {
        tensor_name: &'static str,
        shape: String,
        reason: String,
    },
    #[error(
        "qwen3-asr llm logits head hidden state has invalid shape: got {got}, expected hidden_size={expected}"
    )]
    InvalidHiddenStateShape { got: usize, expected: usize },
    #[error(
        "qwen3-asr llm logits head hidden rows have invalid shape: got {got} values for {row_count} row(s) of hidden_size={hidden_size}"
    )]
    InvalidHiddenRowsShape {
        got: usize,
        row_count: usize,
        hidden_size: usize,
    },
    #[error(
        "qwen3-asr llm logits head output rows have invalid shape: got {got} values for {row_count} row(s) of vocab_size={vocab_size}"
    )]
    InvalidLogitsRowsShape {
        got: usize,
        row_count: usize,
        vocab_size: usize,
    },
    #[error("qwen3-asr llm logits head inputs contain non-finite values")]
    NonFiniteInputs,
    #[error("qwen3-asr llm logits head outputs contain non-finite values")]
    NonFiniteOutputs,
    #[error("qwen3-asr llm logits head fallback values are unavailable")]
    OutputWeightValuesUnavailable,
    #[error("qwen3-asr llm logits runtime was paired with a different prepared head")]
    RuntimeHeadMismatch,
    #[error("qwen3-asr llm logits head internal allocation overflowed")]
    AllocationOverflow,
    #[cfg(test)]
    #[error(
        "qwen3-asr llm logits head top-1 token id {token_id} is outside vocab size {vocab_size}"
    )]
    InvalidTop1Token { token_id: i32, vocab_size: usize },
    #[error("qwen3-asr llm logits head ggml graph failed: {reason}")]
    GgmlGraphFailed { reason: String },
}

#[derive(Debug, Clone)]
struct OwnedGgmlLogitsWeight {
    ggml_type: i32,
    dims: Vec<usize>,
    payload: LogitsWeightPayload,
}

#[derive(Debug, Clone)]
enum LogitsWeightPayload {
    Mapped(GgufOwnedWeightTensorPayload),
    #[cfg(test)]
    TestBytes(Vec<u8>),
}

impl LogitsWeightPayload {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Mapped(payload) => payload.bytes(),
            #[cfg(test)]
            Self::TestBytes(bytes) => bytes,
        }
    }

    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        match self {
            Self::Mapped(payload) => payload.retained_system_memory_bytes(),
            #[cfg(test)]
            Self::TestBytes(bytes) => {
                let mut capacity =
                    crate::models::system_memory_owner::SystemMemoryCapacity::default();
                capacity.add_vec(bytes, "qwen test logits payload")?;
                Ok(capacity.finish())
            }
        }
    }
}

pub(crate) struct Qwen3AsrLlmFusedLogitsHeadSpec<'a> {
    pub(crate) d_model: usize,
    pub(crate) vocab_size: usize,
    pub(crate) rms_norm_epsilon: f32,
    pub(crate) output_norm_weight: &'a [f32],
    pub(super) can_bind_token_embedding: bool,
    pub(crate) output_weight_tensor_name: &'static str,
    pub(crate) output_weight_ggml_type: i32,
    pub(crate) output_weight_dims: &'a [usize],
    pub(crate) output_weight_bytes: &'a [u8],
}

impl Qwen3AsrLlmLogitsHead {
    /// Quotes the exact host representation branch used by the logits loader.
    /// A directly executable canonical output matrix remains mmap-backed;
    /// otherwise the loader retains one dequantized f32 matrix. The native
    /// graph arena is quoted independently by the backend allocator.
    pub(crate) fn quoted_system_memory_bytes_from_reader(
        reader: &GgufTensorDataReader,
        output_weight_tensor_name: &'static str,
        d_model: usize,
        vocab_size: usize,
        backend: GgmlCpuGraphBackend,
    ) -> Result<(u64, u64), String> {
        let output = reader
            .tensor_index()
            .get(output_weight_tensor_name)
            .ok_or_else(|| format!("required tensor '{output_weight_tensor_name}' is missing"))?;
        resolve_output_weight_layout(&output.dims, d_model, vocab_size)
            .map_err(|error| error.to_string())?;

        let mut retained = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        let norm_bytes = d_model
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "logits output norm quote overflowed".to_string())?;
        retained.add_usize(norm_bytes, "logits output norm quote")?;

        let direct_mapped =
            logits_head_ggml_enabled(backend) && output.dims == [d_model as u64, vocab_size as u64];
        if direct_mapped {
            retained.add(
                GgufOwnedWeightTensorPayload::quoted_retained_system_memory_bytes(output)?,
                "mapped logits payload metadata quote",
            )?;
            retained.add_usize(
                output
                    .dims
                    .len()
                    .checked_mul(std::mem::size_of::<usize>())
                    .ok_or_else(|| "mapped logits raw dims quote overflowed".to_string())?,
                "mapped logits raw dims quote",
            )?;
        } else {
            let matrix_bytes = d_model
                .checked_mul(vocab_size)
                .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| "logits output matrix quote overflowed".to_string())?;
            retained.add_usize(matrix_bytes, "logits output matrix quote")?;
        }
        let retained = retained.finish();
        Ok((retained, retained))
    }

    pub(crate) fn new_runtime(
        &self,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Qwen3AsrLlmLogitsHeadRuntime, Qwen3AsrLlmLogitsHeadError> {
        self.new_runtime_with_graph_config(qwen_decoder_graph_config(backend))
    }

    pub(crate) fn supports_native_runtime(&self) -> bool {
        self.ggml_output_weight.is_some()
    }

    pub(crate) fn new_runtime_with_graph_config(
        &self,
        graph_config: GgmlCpuGraphConfig,
    ) -> Result<Qwen3AsrLlmLogitsHeadRuntime, Qwen3AsrLlmLogitsHeadError> {
        self.build_runtime(graph_config, None)
    }

    // Only the canonical GGUF token root is eligible outside shared CPU sessions.
    fn can_bind_token_embedding(&self) -> bool {
        self.output_weight_tensor_name == "token_embd.weight"
    }

    pub(crate) fn new_decoder_runtime(
        &self,
        backend: GgmlCpuGraphBackend,
        loaded: Option<&GgmlLoadedWeightContext>,
        share_output: bool,
    ) -> Result<Qwen3AsrLlmLogitsHeadRuntime, Qwen3AsrLlmLogitsHeadError> {
        // The CPU session binds the same admitted pack on one owner thread.
        // Copying an untied vocabulary matrix here would overlap the encoder's
        // transient working set even when fused decode never calls this head.
        let binding = loaded.filter(|_| share_output || self.can_bind_token_embedding());
        self.build_runtime(qwen_decoder_graph_config(backend), binding)
    }

    fn build_runtime(
        &self,
        graph_config: GgmlCpuGraphConfig,
        binding: Option<&GgmlLoadedWeightContext>,
    ) -> Result<Qwen3AsrLlmLogitsHeadRuntime, Qwen3AsrLlmLogitsHeadError> {
        let executor = self
            .ggml_output_weight
            .as_ref()
            .map(|output_weight| {
                Qwen3AsrLlmLogitsHeadGraphExecutor::new(
                    self.d_model,
                    self.vocab_size,
                    self.rms_norm_epsilon,
                    &self.output_norm_weight,
                    output_weight,
                    graph_config,
                    binding.map(|owner| (owner, self.output_weight_tensor_name)),
                )
            })
            .transpose()
            .map_err(|source| Qwen3AsrLlmLogitsHeadError::GgmlGraphFailed {
                reason: source.to_string(),
            })?;
        Ok(Qwen3AsrLlmLogitsHeadRuntime {
            head_runtime_identity: self.runtime_identity,
            executor,
            last_compute_evidence: None,
        })
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_vec(&self.output_norm_weight, "qwen logits output norm")?;
        if let Some(values) = &self.output_weight_values {
            bytes.add_vec(values, "qwen logits output weight f32")?;
        }
        if let Some(weight) = &self.ggml_output_weight {
            bytes.add_vec(&weight.dims, "qwen logits raw dims")?;
            bytes.add(
                weight.payload.retained_system_memory_bytes()?,
                "qwen logits mapped payload metadata",
            )?;
        }
        Ok(bytes.finish())
    }

    pub(crate) fn fused_top1_spec(&self) -> Option<Qwen3AsrLlmFusedLogitsHeadSpec<'_>> {
        let output_weight = self.ggml_output_weight.as_ref()?;
        Some(Qwen3AsrLlmFusedLogitsHeadSpec {
            d_model: self.d_model,
            vocab_size: self.vocab_size,
            rms_norm_epsilon: self.rms_norm_epsilon,
            output_norm_weight: &self.output_norm_weight,
            can_bind_token_embedding: self.can_bind_token_embedding(),
            output_weight_tensor_name: self.output_weight_tensor_name,
            output_weight_ggml_type: output_weight.ggml_type,
            output_weight_dims: &output_weight.dims,
            output_weight_bytes: output_weight.payload.bytes(),
        })
    }

    pub fn compute_logits_for_last_hidden(
        &self,
        hidden: &[f32],
    ) -> Result<Vec<f32>, Qwen3AsrLlmLogitsHeadError> {
        if hidden.len() != self.d_model {
            return Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenStateShape {
                got: hidden.len(),
                expected: self.d_model,
            });
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
        }

        let normed = rms_norm_with_weight(hidden, &self.output_norm_weight, self.rms_norm_epsilon)?;
        let output_weight_values = self
            .output_weight_values
            .as_ref()
            .ok_or(Qwen3AsrLlmLogitsHeadError::OutputWeightValuesUnavailable)?;
        let mut logits = vec![0.0_f32; self.vocab_size];
        match self.output_weight_layout {
            OutputWeightLayout::HiddenVocab => {
                for (hidden_idx, hidden_value) in normed.iter().copied().enumerate() {
                    let row_start = hidden_idx
                        .checked_mul(self.vocab_size)
                        .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
                    let row = &output_weight_values[row_start..row_start + self.vocab_size];
                    for (vocab_idx, weight) in row.iter().copied().enumerate() {
                        logits[vocab_idx] += hidden_value * weight;
                    }
                }
            }
            OutputWeightLayout::VocabHidden => {
                for (vocab_idx, out) in logits.iter_mut().enumerate() {
                    let row_start = vocab_idx
                        .checked_mul(self.d_model)
                        .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
                    let row = &output_weight_values[row_start..row_start + self.d_model];
                    let mut acc = 0.0_f32;
                    for (hidden_idx, weight) in row.iter().copied().enumerate() {
                        acc += normed[hidden_idx] * weight;
                    }
                    *out = acc;
                }
            }
        }
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteOutputs);
        }
        Ok(logits)
    }

    fn compute_logits_for_hidden_rows(
        &self,
        hidden: &[f32],
        row_count: usize,
    ) -> Result<Vec<f32>, Qwen3AsrLlmLogitsHeadError> {
        let expected = self
            .d_model
            .checked_mul(row_count)
            .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
        if row_count == 0 || hidden.len() != expected {
            return Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenRowsShape {
                got: hidden.len(),
                row_count,
                hidden_size: self.d_model,
            });
        }
        let output_len = self
            .vocab_size
            .checked_mul(row_count)
            .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
        let mut logits = Vec::with_capacity(output_len);
        for row in hidden.chunks_exact(self.d_model) {
            logits.extend(self.compute_logits_for_last_hidden(row)?);
        }
        Ok(logits)
    }
}

impl Qwen3AsrLlmLogitsHeadRuntime {
    pub(crate) fn graph_lane(&self) -> Option<(GgmlCpuGraphBackend, bool)> {
        self.executor.as_ref().map(|executor| {
            (
                executor.runner.backend_kind(),
                executor.runner.uses_scheduler(),
            )
        })
    }

    /// Drops the persistent logits graph after a request so a cached decoder
    /// actor does not keep its compute buffers across the next encode.
    pub(crate) fn release_request_compute_residency(&mut self) {
        let Some(executor) = self.executor.as_mut() else {
            return;
        };
        executor.reuse = None;
        let _ = executor.runner.release_request_compute_residency();
    }

    pub(crate) fn compute_logits_for_hidden_rows(
        &mut self,
        head: &Qwen3AsrLlmLogitsHead,
        hidden: &[f32],
        row_count: usize,
    ) -> Result<Vec<f32>, Qwen3AsrLlmLogitsHeadError> {
        self.last_compute_evidence = None;
        self.validate_head(head)?;
        let expected_hidden = head
            .d_model
            .checked_mul(row_count)
            .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
        if row_count == 0 || hidden.len() != expected_hidden {
            return Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenRowsShape {
                got: hidden.len(),
                row_count,
                hidden_size: head.d_model,
            });
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
        }
        let logits = if let Some(executor) = self.executor.as_mut() {
            let output = executor.compute_rows(hidden, row_count).map_err(|source| {
                Qwen3AsrLlmLogitsHeadError::GgmlGraphFailed {
                    reason: source.to_string(),
                }
            })?;
            let (logits, evidence) = output.into_parts();
            self.last_compute_evidence = evidence;
            logits
        } else {
            head.compute_logits_for_hidden_rows(hidden, row_count)?
        };
        validate_logits_rows(logits, row_count, head.vocab_size)
    }

    pub(crate) fn compute_logits_for_last_hidden(
        &mut self,
        head: &Qwen3AsrLlmLogitsHead,
        hidden: &[f32],
    ) -> Result<Vec<f32>, Qwen3AsrLlmLogitsHeadError> {
        self.last_compute_evidence = None;
        self.validate_head(head)?;
        if let Some(executor) = self.executor.as_mut() {
            if hidden.len() != head.d_model {
                return Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenStateShape {
                    got: hidden.len(),
                    expected: head.d_model,
                });
            }
            if hidden.iter().any(|value| !value.is_finite()) {
                return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
            }
            let output = executor.compute(hidden).map_err(|source| {
                Qwen3AsrLlmLogitsHeadError::GgmlGraphFailed {
                    reason: source.to_string(),
                }
            })?;
            let (logits, evidence) = output.into_parts();
            self.last_compute_evidence = evidence;
            return validate_logits_rows(logits, 1, head.vocab_size);
        }
        head.compute_logits_for_last_hidden(hidden)
    }

    pub(crate) fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.last_compute_evidence.take()
    }

    fn validate_head(
        &self,
        head: &Qwen3AsrLlmLogitsHead,
    ) -> Result<(), Qwen3AsrLlmLogitsHeadError> {
        if self.head_runtime_identity == head.runtime_identity {
            Ok(())
        } else {
            Err(Qwen3AsrLlmLogitsHeadError::RuntimeHeadMismatch)
        }
    }
}

fn validate_logits_rows(
    logits: Vec<f32>,
    row_count: usize,
    vocab_size: usize,
) -> Result<Vec<f32>, Qwen3AsrLlmLogitsHeadError> {
    let expected = vocab_size
        .checked_mul(row_count)
        .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
    if logits.len() != expected {
        return Err(Qwen3AsrLlmLogitsHeadError::InvalidLogitsRowsShape {
            got: logits.len(),
            row_count,
            vocab_size,
        });
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteOutputs);
    }
    Ok(logits)
}

/// Load the logits head using the bound family tensor names.
///
/// Prefer [`super::load_qwen_decoder_tail_from_contract`] at production family
/// call sites so final-norm / logits / embedding shapes stay projected from the
/// shared decoder-tail descriptors rather than a second hand-written geometry.
pub(crate) fn load_llm_logits_head_from_reader_with_tensor_names(
    reader: &GgufTensorDataReader,
    d_model: usize,
    vocab_size: usize,
    output_norm_weight_tensor_name: &'static str,
    output_weight_tensor_name: &'static str,
    rms_norm_epsilon: f32,
    backend: GgmlCpuGraphBackend,
) -> Result<Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadError> {
    if !rms_norm_epsilon.is_finite() || rms_norm_epsilon <= 0.0 {
        return Err(Qwen3AsrLlmLogitsHeadError::InvalidTensorShape {
            tensor_name: output_norm_weight_tensor_name,
            shape: "[]".to_string(),
            reason: format!("rms_norm_epsilon={rms_norm_epsilon} must be finite and positive"),
        });
    }
    let output_weight_tensor = reader
        .tensor_index()
        .get(output_weight_tensor_name)
        .ok_or_else(|| Qwen3AsrLlmLogitsHeadError::InvalidTensorShape {
            tensor_name: output_weight_tensor_name,
            shape: "[]".to_string(),
            reason: "tensor is missing from GGUF tensor index".to_string(),
        })?;
    let output_weight_dims = output_weight_tensor.dims.clone();
    if output_weight_dims.len() != 2 {
        return Err(Qwen3AsrLlmLogitsHeadError::InvalidTensorShape {
            tensor_name: output_weight_tensor_name,
            shape: render_shape(&output_weight_dims),
            reason: "expected rank-2 matrix".to_string(),
        });
    }
    let output_weight_layout =
        resolve_output_weight_layout(&output_weight_dims, d_model, vocab_size)?;
    let output_norm_weight = reader
        .host_tensor_f32_copy_dequantized_by_name(output_norm_weight_tensor_name, &[d_model as u64])
        .map_err(map_tensor_read_error)?;
    if output_norm_weight.iter().any(|value| !value.is_finite()) {
        return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
    }
    let raw_output_weight = if logits_head_ggml_enabled(backend) {
        load_direct_output_weight_payload(
            reader,
            output_weight_tensor_name,
            &output_weight_dims,
            d_model,
            vocab_size,
        )?
    } else {
        None
    };
    let output_weight_values = if raw_output_weight.is_some() {
        None
    } else {
        let values = reader
            .host_tensor_f32_copy_dequantized_by_name(
                output_weight_tensor_name,
                &output_weight_dims,
            )
            .map_err(map_tensor_read_error)?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
        }
        Some(values)
    };
    Ok(Qwen3AsrLlmLogitsHead {
        runtime_identity: next_logits_head_runtime_identity(),
        d_model,
        vocab_size,
        rms_norm_epsilon,
        output_norm_weight,
        output_weight_tensor_name,
        output_weight_values,
        output_weight_layout,
        ggml_output_weight: raw_output_weight,
    })
}

fn load_direct_output_weight_payload(
    reader: &GgufTensorDataReader,
    output_weight_tensor_name: &'static str,
    dims: &[u64],
    d_model: usize,
    vocab_size: usize,
) -> Result<Option<OwnedGgmlLogitsWeight>, Qwen3AsrLlmLogitsHeadError> {
    if dims != [d_model as u64, vocab_size as u64] {
        return Ok(None);
    }
    let payload = reader
        .owned_weight_tensor_payload_by_name(output_weight_tensor_name)
        .map_err(map_tensor_read_error)?;
    if payload.dims.as_slice() != [d_model, vocab_size] {
        return Ok(None);
    }
    Ok(Some(OwnedGgmlLogitsWeight {
        ggml_type: payload.element_type.ggml_type(),
        dims: payload.dims.clone(),
        payload: LogitsWeightPayload::Mapped(payload),
    }))
}

struct QwenReusableLogitsGraph {
    hidden: GgmlCpuTensor<'static>,
    logits: GgmlCpuTensor<'static>,
    row_count: usize,
    session: GgmlPersistentGraphSession,
}

struct Qwen3AsrLlmLogitsHeadGraphExecutor {
    d_model: usize,
    vocab_size: usize,
    rms_norm_epsilon: f32,
    // `reuse` holds raw graph/scheduler pointers into `runner` and `arena`,
    // so it MUST drop first. Rust drops fields in declaration order.
    reuse: Option<QwenReusableLogitsGraph>,
    arena: GgmlStaticTensorArena,
    output_norm_weight: GgmlStaticTensor,
    output_weight: LlmWeightHandle,
    // Keep the native tensor alive independently of the decoder's drop order.
    _loaded: Option<GgmlLoadedWeightContext>,
    runner: GgmlCpuGraphRunner,
}

impl fmt::Debug for Qwen3AsrLlmLogitsHeadGraphExecutor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen3AsrLlmLogitsHeadGraphExecutor")
            .field("d_model", &self.d_model)
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

impl Qwen3AsrLlmLogitsHeadGraphExecutor {
    fn new(
        d_model: usize,
        vocab_size: usize,
        rms_norm_epsilon: f32,
        output_norm_weight: &[f32],
        output_weight: &OwnedGgmlLogitsWeight,
        graph_config: GgmlCpuGraphConfig,
        binding: Option<(&GgmlLoadedWeightContext, &'static str)>,
    ) -> Result<Self, GgmlCpuGraphError> {
        if !rms_norm_epsilon.is_finite() || rms_norm_epsilon <= 0.0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "logits head rms norm epsilon must be finite and positive",
            });
        }
        if output_norm_weight.len() != d_model {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "logits head norm weight width mismatch",
            });
        }
        if output_weight.dims.as_slice() != [d_model, vocab_size] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "logits head output weight shape mismatch",
            });
        }

        // The regular autoregressive path projects one row per call, while
        // forced alignment projects every timestamp row in one matrix. Both
        // use the decoder execution tier because they share the same output
        // matrix and execution lane; the batched form amortizes graph setup
        // and GPU submission without introducing a second runtime owner.
        let mut config = graph_config;
        config.set_graph_node_capacity(QWEN3_LLM_LOGITS_GRAPH_NODE_CAPACITY);
        let runner = GgmlCpuGraphRunner::new(config)?;
        let mut arena = runner.start_static_tensor_arena(
            GgmlCpuGraphConfig::metadata_context_bytes(QWEN3_LLM_LOGITS_STATIC_TENSOR_COUNT),
        )?;
        let norm = arena.new_tensor_2d_f32(d_model, 1, "qwen_llm_logits_output_norm_weight")?;
        let weight = if let Some((owner, name)) = binding {
            let tensor = owner
                .tensor_with_layout(
                    name,
                    output_weight.ggml_type,
                    &[d_model as u64, vocab_size as u64],
                )
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "logits weight was not bound",
                })?;
            LlmWeightHandle::Loaded(tensor)
        } else {
            LlmWeightHandle::Arena(arena.new_matmul_weight_2d_typed(
                d_model,
                vocab_size,
                output_weight.ggml_type,
                "qwen_llm_logits_output_weight",
            )?)
        };
        arena.set_f32_slice(
            norm,
            output_norm_weight,
            "qwen_llm_logits_output_norm_weight",
        )?;
        if let LlmWeightHandle::Arena(handle) = weight {
            arena.set_bytes_slice(
                handle,
                output_weight.payload.bytes(),
                "qwen_llm_logits_output_weight",
            )?;
        }
        Ok(Self {
            d_model,
            vocab_size,
            rms_norm_epsilon,
            reuse: None,
            arena,
            output_norm_weight: norm,
            output_weight: weight,
            _loaded: binding.map(|(owner, _)| owner.clone()),
            runner,
        })
    }

    fn compute(
        &mut self,
        hidden: &[f32],
    ) -> Result<GgmlComputeOutput<Vec<f32>>, GgmlCpuGraphError> {
        self.compute_rows(hidden, 1)
    }

    fn ensure_reusable_graph(&mut self, row_count: usize) -> Result<(), GgmlCpuGraphError> {
        let rebuild_reason = match self.reuse.as_ref() {
            None => None,
            Some(reuse) if reuse.row_count == row_count && !reuse.session.is_poisoned() => {
                return Ok(());
            }
            Some(reuse) if reuse.session.is_poisoned() => {
                Some(GgmlGraphRebuildReason::PoisonRecovery)
            }
            Some(_) => Some(GgmlGraphRebuildReason::TopologyChanged),
        };
        self.reuse = None;
        self.reuse = Some(self.build_reusable_graph(row_count, rebuild_reason)?);
        Ok(())
    }

    fn build_reusable_graph(
        &mut self,
        row_count: usize,
        rebuild_reason: Option<GgmlGraphRebuildReason>,
    ) -> Result<QwenReusableLogitsGraph, GgmlCpuGraphError> {
        let context_bytes =
            GgmlCpuGraphConfig::metadata_context_bytes(QWEN3_LLM_LOGITS_GRAPH_NODE_CAPACITY);
        let mut session = match rebuild_reason {
            Some(reason) => self
                .runner
                .rebuild_persistent_graph_session(context_bytes, reason)?,
            None => self
                .runner
                .start_persistent_graph_session_with_node_capacity(
                    QWEN3_LLM_LOGITS_GRAPH_NODE_CAPACITY,
                )?,
        };
        let graph = session.builder();
        let hidden_tensor =
            graph.new_tensor_2d_f32(self.d_model, row_count, "qwen_llm_logits_hidden_rows")?;
        graph.set_input(hidden_tensor)?;
        let normed = graph.rms_norm(hidden_tensor, self.rms_norm_epsilon)?;
        let normed = graph.mul(normed, self.arena.graph_tensor(self.output_norm_weight))?;
        let logits = graph.mul_mat(self.output_weight.as_graph_tensor(&self.arena), normed)?;
        graph.set_output(logits)?;
        graph.prepare_outputs_for_upload(&[logits])?;
        Ok(QwenReusableLogitsGraph {
            hidden: hidden_tensor,
            logits,
            row_count,
            session,
        })
    }

    fn compute_rows(
        &mut self,
        hidden: &[f32],
        row_count: usize,
    ) -> Result<GgmlComputeOutput<Vec<f32>>, GgmlCpuGraphError> {
        let expected_hidden =
            self.d_model
                .checked_mul(row_count)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "logits head hidden rows shape overflow",
                })?;
        if row_count == 0 || hidden.len() != expected_hidden {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "logits head hidden rows shape mismatch",
            });
        }
        let output_len =
            self.vocab_size
                .checked_mul(row_count)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "logits head output rows shape overflow",
                })?;
        self.ensure_reusable_graph(row_count)?;
        let reuse = self
            .reuse
            .as_mut()
            .expect("reusable logits graph built above");
        let hidden_tensor = reuse.hidden;
        let logits = reuse.logits;
        let graph = reuse.session.builder();
        graph.set_f32_slice(hidden_tensor, hidden, "qwen_llm_logits_hidden_rows")?;
        graph.compute_output_f32_with_evidence(logits, output_len)
    }
}

fn rms_norm_with_weight(
    hidden: &[f32],
    weight: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, Qwen3AsrLlmLogitsHeadError> {
    if hidden.len() != weight.len() {
        return Err(Qwen3AsrLlmLogitsHeadError::InvalidTensorShape {
            tensor_name: OUTPUT_NORM_WEIGHT_TENSOR_NAME,
            shape: format!("[{}]", weight.len()),
            reason: format!(
                "must match hidden_size={}, got {}",
                hidden.len(),
                weight.len()
            ),
        });
    }
    let mut ss = 0.0_f32;
    for value in hidden {
        ss += value * value;
    }
    let inv_rms = (ss / hidden.len() as f32 + epsilon).sqrt().recip();
    let mut out = vec![0.0_f32; hidden.len()];
    for idx in 0..hidden.len() {
        out[idx] = hidden[idx] * inv_rms * weight[idx];
    }
    Ok(out)
}

fn map_tensor_read_error(error: GgufTensorDataReadError) -> Qwen3AsrLlmLogitsHeadError {
    Qwen3AsrLlmLogitsHeadError::TensorReadFailed {
        reason: error.to_string(),
    }
}

pub(crate) fn logits_head_ggml_enabled(backend: GgmlCpuGraphBackend) -> bool {
    parse_env_flag(
        std::env::var(OPENASR_QWEN3_LLM_LOGITS_GGML_ENV)
            .ok()
            .as_deref(),
        logits_head_ggml_default_enabled(backend),
    )
}

fn logits_head_ggml_default_enabled(backend: GgmlCpuGraphBackend) -> bool {
    logits_head_ggml_default_enabled_for_backend(qwen_runtime_graph_config(backend).backend)
}

fn logits_head_ggml_default_enabled_for_backend(backend: GgmlCpuGraphBackend) -> bool {
    // Keep the large hidden x vocab projection in the runtime graph whenever
    // the output-weight layout can be loaded directly. Even on CPU, ggml's
    // matmul path avoids the scalar host fallback becoming the autoregressive
    // loop bottleneck.
    matches!(
        backend,
        GgmlCpuGraphBackend::Cpu | GgmlCpuGraphBackend::Metal | GgmlCpuGraphBackend::Gpu
    )
}

fn parse_env_flag(raw: Option<&str>, default: bool) -> bool {
    env_toggle_with_raw(None, raw, default)
}

fn resolve_output_weight_layout(
    output_weight_dims: &[u64],
    d_model: usize,
    vocab_size: usize,
) -> Result<OutputWeightLayout, Qwen3AsrLlmLogitsHeadError> {
    if output_weight_dims[0] == d_model as u64 && output_weight_dims[1] == vocab_size as u64 {
        return Ok(OutputWeightLayout::VocabHidden);
    }
    if output_weight_dims[0] == vocab_size as u64 && output_weight_dims[1] == d_model as u64 {
        return Ok(OutputWeightLayout::HiddenVocab);
    }
    Err(Qwen3AsrLlmLogitsHeadError::InvalidTensorShape {
        tensor_name: OUTPUT_WEIGHT_TENSOR_NAME,
        shape: render_shape(output_weight_dims),
        reason: format!("expected [{d_model} x {vocab_size}] or [{vocab_size} x {d_model}]"),
    })
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
