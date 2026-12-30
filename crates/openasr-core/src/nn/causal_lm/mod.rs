//! Shared Qwen2/Qwen3-shaped causal decoders. Families supply a bound tensor contract, prompt and execution policy.
pub(crate) mod audio_decoder;
mod compile;
mod config;
mod contract;
mod kv;
mod kv_seed;
mod logits;
mod plan;
mod prefill;
mod prompt;
mod step;
mod tail;
#[cfg(test)]
pub(crate) mod test_support;

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlCpuTensor,
    GgmlDecodeOutputPlan, GgmlFlashAttentionPrecision, GgmlLoadedTensor, GgmlRopeExtParams,
    GgmlSelectionEvidenceRef, GgmlStaticTensor, GgmlStaticTensorArena, ResolvedFamilyRuntimeInput,
};
use crate::models::lora_adapter::LoraSlot;
use crate::nn::decoder::{
    LlmDecoderStackConfig, LlmKvCachePolicy, LlmKvCacheSpec, LlmLayerWeights, LlmQkvWeights,
    LlmReusableDecodeGraph,
};
#[cfg(test)]
pub(crate) use compile::compile_qwen_whole_decoder_graph_from_prepared_plan_with_config;
pub(crate) use compile::{
    compile_qwen_whole_decoder_graph_from_prepared_plan,
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa,
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_native_gqa,
};
pub(crate) use config::{
    qwen_decoder_graph_config, qwen_host_kv_mode_for_resolved_runtime,
    qwen_llm_effective_native_gqa_capability, qwen_llm_uses_resident_kv_graph,
    qwen_runtime_graph_config, resolve_qwen_family_production_kv_cache_policy,
};
pub(crate) use contract::{
    QWEN_DECODER_MAX_D_MODEL, QWEN_DECODER_MAX_FFN_DIM, QWEN_DECODER_MAX_HEAD_DIM,
    QWEN_DECODER_MAX_LAYERS, QWEN_DECODER_MAX_N_HEADS, QWEN_DECODER_MAX_VOCAB_SIZE,
    QwenDecoderContract, QwenDecoderContractGeometry, QwenDecoderTailTensorNames,
    QwenDecoderVariant, QwenFamilyDecoderProfile, QwenFamilyLlmLayerTensorNames,
};
pub(crate) use kv::{
    Qwen3AsrHostKvCacheOwner, Qwen3AsrHostKvMode, Qwen3AsrKvCacheCapacity,
    Qwen3AsrKvCacheCapacityError, Qwen3AsrLayerKvCacheState,
};
pub(crate) use logits::{
    DEFAULT_RMS_NORM_EPSILON, Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadError,
    Qwen3AsrLlmLogitsHeadRuntime, load_llm_logits_head_from_reader_with_tensor_names,
};
pub(crate) use plan::{
    QwenPreparedDecoderGraphCompileRequest, QwenWholeDecoderPlan,
    add_qwen_decoder_prepared_runtime_quote, quoted_qwen_decoder_system_memory_bytes,
};
pub(crate) use prefill::even_prefill_chunk_len;
pub(crate) use prompt::{
    Qwen3AsrDecodePrompt, Qwen3AsrPromptEmbeddingError, Qwen3AsrPromptEmbeddings,
    Qwen3AsrPromptTokenInput, build_qwen3_prompt_embeddings_with_audio_positions,
    build_qwen3_prompt_embeddings_with_audio_splice,
};
use std::fmt;
pub(crate) use tail::{
    QwenDecoderTail, QwenDecoderTailLoadError, load_qwen_decoder_tail_from_contract,
};
#[cfg(test)]
pub(crate) use test_support::{
    Qwen3AsrLlmLayerAttentionProjection, Qwen3AsrLlmLayerAttentionProjectionGeneric,
    load_qwen_family_llm_layer_attention_projection_generic,
};
use thiserror::Error;

// The whole-step decoder already enforces this cgraph node limit. Size the
// no-alloc metadata contexts from that same topology contract instead of the
// former 768 MiB byte guess: ggml reserves the full context address range even
// though tensor payloads live in separate backend buffers.
const QWEN3_LLM_WHOLE_DECODE_GRAPH_SIZE: usize = 1usize << 12;

fn qwen_llm_graph_context_bytes() -> usize {
    GgmlCpuGraphConfig::metadata_context_bytes(QWEN3_LLM_WHOLE_DECODE_GRAPH_SIZE)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseProjectionLayout {
    #[allow(dead_code)]
    InputByOutput,
    OutputByInput,
}

#[derive(Debug, Error)]
pub(crate) enum Qwen3AsrLlmTransformerError {
    #[cfg(test)]
    #[error("qwen3-asr llm transformer tensor read failed: {reason}")]
    TensorReadFailed { reason: String },
    #[error("qwen3-asr llm transformer tensor '{tensor_name}' has invalid shape {shape}: {reason}")]
    InvalidTensorShape {
        tensor_name: String,
        shape: String,
        reason: String,
    },
    #[cfg(test)]
    #[error(
        "qwen3-asr llm transformer hidden state has invalid shape: got {got}, expected hidden_size={expected}"
    )]
    InvalidHiddenStateShape { got: usize, expected: usize },
    #[cfg(test)]
    #[error("qwen3-asr llm transformer tensor '{tensor_name}' contains non-finite values")]
    NonFiniteTensorValues { tensor_name: String },
    #[cfg(test)]
    #[error(
        "qwen3-asr llm transformer projection values are unavailable for tensor '{tensor_name}'"
    )]
    ProjectionValuesUnavailable { tensor_name: String },
    #[cfg(test)]
    #[error("qwen3-asr llm transformer tensor '{tensor_name}' projection overflowed allocation")]
    AllocationOverflow { tensor_name: String },
    #[error(
        "qwen3-asr llm transformer q/k norm width mismatch: vector_width={vector_width}, norm_width={norm_width}"
    )]
    #[cfg(test)]
    QkNormWidthMismatch {
        vector_width: usize,
        norm_width: usize,
    },
    #[error(
        "qwen3-asr llm transformer ffn projection width mismatch: gate_width={gate_width}, up_width={up_width}"
    )]
    #[cfg(test)]
    FfnProjectionWidthMismatch { gate_width: usize, up_width: usize },
}

/// The resident arena contains exactly one QKV representation per layer.
/// Per-projection LoRA requires split leaves; otherwise compatible native
/// rows are concatenated directly into one fused tensor during upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QkvStorageMode {
    Fused { ggml_type: i32 },
    Split,
}

/// A decode-layer 2D projection weight: either an arena tensor (f32-uploaded) or
/// a zero-copy leaf bound to the mmap'd pack (native q8/f16, no host copy). The
/// goals 7+8 LLM lever binds `output`/`gate`/`up`/`down` as `Loaded` to drop
/// their resident host bytes + per-encode arena copy; QKV/q/k/v stay `Arena`
/// (the fused-QKV synthetic tensor has no on-disk counterpart).
#[derive(Clone, Copy)]
enum LlmWeightHandle {
    Arena(GgmlStaticTensor),
    Loaded(crate::ggml_runtime::GgmlLoadedTensor),
}

impl LlmWeightHandle {
    fn as_graph_tensor<'a>(self, arena: &GgmlStaticTensorArena) -> GgmlCpuTensor<'a> {
        match self {
            Self::Arena(handle) => arena.graph_tensor(handle),
            Self::Loaded(tensor) => tensor.as_graph_tensor(),
        }
    }
    fn arena_handle(self) -> Option<GgmlStaticTensor> {
        match self {
            Self::Arena(handle) => Some(handle),
            Self::Loaded(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum QwenQkvExecutionMode {
    FusedArena,
    SplitLoaded,
}

/// Resident weight handles for one decode layer, allocated into a shared arena.
#[derive(Clone, Copy)]
enum QwenQkvWeightHandles {
    Fused(GgmlStaticTensor),
    FusedQvSplitK {
        qv: GgmlStaticTensor,
        k: LlmWeightHandle,
    },
    Split {
        q: LlmWeightHandle,
        k: LlmWeightHandle,
        v: LlmWeightHandle,
    },
}

struct Qwen3AsrLlmLayerWeightHandles {
    attn_norm_weight: GgmlStaticTensor,
    qkv: QwenQkvWeightHandles,
    /// `Some` only for a Qwen2-shaped projection (attention bias); Qwen3-ASR
    /// leaves these `None`.
    q_bias: Option<GgmlStaticTensor>,
    k_bias: Option<GgmlStaticTensor>,
    v_bias: Option<GgmlStaticTensor>,
    output_weight: LlmWeightHandle,
    /// `None` only for a Qwen2-shaped projection (no QK-norm); Qwen3-ASR
    /// always populates these.
    q_norm_weight: Option<GgmlStaticTensor>,
    k_norm_weight: Option<GgmlStaticTensor>,
    ffn_norm_weight: GgmlStaticTensor,
    gate_weight: LlmWeightHandle,
    up_weight: LlmWeightHandle,
    down_weight: LlmWeightHandle,
    /// Optional LoRA side-path slots (all `None` when no adapter is active).
    lora: QwenLayerLoraSlots,
}

struct Qwen3AsrLlmFusedLogitsHeadHandles {
    vocab_size: usize,
    rms_norm_epsilon: f32,
    output_norm_weight: GgmlStaticTensor,
    output_weight: LlmWeightHandle,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Qwen3AsrLlmDecodeDims {
    d_model: usize,
    q_width: usize,
    k_width: usize,
    v_width: usize,
    head_dim: usize,
    q_heads: usize,
    kv_heads: usize,
}

fn qwen_llm_stack_config(
    dims: Qwen3AsrLlmDecodeDims,
    rope: GgmlRopeExtParams,
    use_native_gqa: bool,
    rms_norm_epsilon: f32,
    token_count: usize,
    n_seq: usize,
    use_flash_attention: bool,
    flash_attention_precision: GgmlFlashAttentionPrecision,
    kv_cache_spec: LlmKvCacheSpec,
    materialize_kv_outputs: bool,
) -> LlmDecoderStackConfig {
    LlmDecoderStackConfig {
        d_model: dims.d_model,
        head_dim: dims.head_dim,
        q_heads: dims.q_heads,
        kv_heads: dims.kv_heads,
        q_width: dims.q_width,
        k_width: dims.k_width,
        v_width: dims.v_width,
        token_count,
        n_seq,
        rms_norm_epsilon,
        rope,
        // Multi-sequence callers are validated before graph composition. Never
        // turn native GQA on here: doing so bypasses the typed provider gate and
        // corrupts output on HIP/RDNA4.
        use_native_gqa,
        use_flash_attention,
        flash_attention_precision,
        kv_cache_spec,
        materialize_kv_outputs,
    }
}

fn qwen_llm_layer_weights<'a>(
    layer: &Qwen3AsrLlmLayerWeightHandles,
    arena: &GgmlStaticTensorArena,
) -> LlmLayerWeights<'a> {
    qwen_llm_layer_weights_with_lora(layer, arena)
}

fn qwen_llm_layer_weights_with_lora<'a>(
    layer: &Qwen3AsrLlmLayerWeightHandles,
    arena: &GgmlStaticTensorArena,
) -> LlmLayerWeights<'a> {
    use crate::nn::decoder::LlmLoraSlot;
    // Helper: convert an arena-resident QwenLoraSlot to a graph-level LlmLoraSlot.
    let to_graph = |s: LoraSlot| -> LlmLoraSlot<'a> {
        LlmLoraSlot {
            a: arena.graph_tensor(s.a),
            b_scaled: arena.graph_tensor(s.b_scaled),
        }
    };
    LlmLayerWeights {
        attn_norm_weight: arena.graph_tensor(layer.attn_norm_weight),
        qkv: match layer.qkv {
            QwenQkvWeightHandles::Fused(weight) => LlmQkvWeights::Fused(weight.as_graph_tensor()),
            QwenQkvWeightHandles::FusedQvSplitK { qv, k } => LlmQkvWeights::FusedQvSplitK {
                qv: qv.as_graph_tensor(),
                k: k.as_graph_tensor(arena),
            },
            QwenQkvWeightHandles::Split { q, k, v } => LlmQkvWeights::Split {
                q: q.as_graph_tensor(arena),
                k: k.as_graph_tensor(arena),
                v: v.as_graph_tensor(arena),
            },
        },
        q_bias: layer.q_bias.map(|t| arena.graph_tensor(t)),
        k_bias: layer.k_bias.map(|t| arena.graph_tensor(t)),
        v_bias: layer.v_bias.map(|t| arena.graph_tensor(t)),
        q_norm_weight: layer.q_norm_weight.map(|t| arena.graph_tensor(t)),
        k_norm_weight: layer.k_norm_weight.map(|t| arena.graph_tensor(t)),
        output_weight: layer.output_weight.as_graph_tensor(arena),
        ffn_norm_weight: arena.graph_tensor(layer.ffn_norm_weight),
        ffn_gate_weight: layer.gate_weight.as_graph_tensor(arena),
        ffn_up_weight: layer.up_weight.as_graph_tensor(arena),
        ffn_down_weight: layer.down_weight.as_graph_tensor(arena),
        q_lora: layer.lora.attn_q.map(to_graph),
        k_lora: layer.lora.attn_k.map(to_graph),
        v_lora: layer.lora.attn_v.map(to_graph),
        output_lora: layer.lora.attn_output.map(to_graph),
        ffn_gate_lora: layer.lora.ffn_gate.map(to_graph),
        ffn_up_lora: layer.lora.ffn_up.map(to_graph),
        ffn_down_lora: layer.lora.ffn_down.map(to_graph),
    }
}

pub(crate) struct Qwen3AsrLlmWholeStepOutput {
    pub hidden: Vec<f32>,
    /// Full-vocab logits produced by the same reusable decode compute when the
    /// fused lm-head is resident. `None` means the caller must run the separate
    /// logits-head graph.
    pub fused_logits: Option<Vec<f32>>,
    pub layer_kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// Microseconds spent building the graph (start_graph + appending all layer
    /// ops + KV uploads) vs the single compute/dispatch — for decode profiling.
    pub build_micros: u128,
    pub compute_micros: u128,
}

pub(crate) struct Qwen3AsrLlmWholeStepTop1Output {
    pub token_id: u32,
}

/// Builds the entire decode step (all layers) into ONE ggml graph per token,
/// mirroring whisper's whole-decoder graph, to collapse N graph builds + N
/// dispatches per token to 1+1. One runner, one arena holding all layers'
/// resident weights, one compute requesting the final hidden plus every layer's
/// projected K/V.
pub(crate) struct Qwen3AsrLlmWholeDecoderGraphExecutor {
    // The graph borrows all three owners. Arena descriptors can alias `loaded`,
    // and both weight owners need the runner's backend to outlive them.
    reuse: Option<LlmReusableDecodeGraph>,
    arena: GgmlStaticTensorArena,
    device_token_embedding: Option<QwenDeviceTokenEmbedding>,
    // Holds the mmap behind bound tensors until after reuse and arena teardown.
    loaded: Option<crate::ggml_runtime::GgmlLoadedWeightContext>,
    runner: GgmlCpuGraphRunner,
    layers: Vec<Qwen3AsrLlmLayerWeightHandles>,
    fused_logits_head: Option<Qwen3AsrLlmFusedLogitsHeadHandles>,
    resolved_runtime: ResolvedFamilyRuntimeInput,
    cpu_prefill: CpuPrefill,
    dims: Qwen3AsrLlmDecodeDims,
    use_native_gqa: bool,
    rms_norm_epsilon: f32,
    kv_cache_spec: LlmKvCacheSpec,
    flash_attention_precision: GgmlFlashAttentionPrecision,
    last_fused_compute_evidence: Option<GgmlSelectionEvidenceRef>,
    #[cfg(test)]
    test_native_output_enabled: bool,
    #[cfg(test)]
    materialization_peak_staging_bytes: usize,
}

// Each graph boundary commits reference-rounded KV rows for the next graph.
// Changing those boundaries can change tokens even at the same KV precision.
#[derive(Debug, Clone, Copy)]
enum CpuPrefill {
    Chunked,
    SinglePrompt,
}

#[derive(Debug, Clone, Copy)]
struct QwenDeviceTokenEmbedding {
    tensor: GgmlLoadedTensor,
    vocab_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QwenReusableDecodeInputKind {
    Hidden,
    TokenIds,
}

#[derive(Clone, Copy)]
enum QwenReusableDecodeInput<'a> {
    Hidden(&'a [f32]),
    TokenIds(&'a [u32]),
}

impl QwenReusableDecodeInput<'_> {
    fn kind(&self) -> QwenReusableDecodeInputKind {
        match self {
            Self::Hidden(_) => QwenReusableDecodeInputKind::Hidden,
            Self::TokenIds(_) => QwenReusableDecodeInputKind::TokenIds,
        }
    }
}

impl fmt::Debug for Qwen3AsrLlmWholeDecoderGraphExecutor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen3AsrLlmWholeDecoderGraphExecutor")
            .field("layers", &self.layers.len())
            .field("d_model", &self.dims.d_model)
            .field("q_heads", &self.dims.q_heads)
            .field("kv_heads", &self.dims.kv_heads)
            .finish_non_exhaustive()
    }
}

impl Qwen3AsrLlmWholeDecoderGraphExecutor {
    fn require_native_gqa_for_multi_sequence(&self, n_seq: usize) -> Result<(), GgmlCpuGraphError> {
        if n_seq > 1 && !self.use_native_gqa {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder multi-sequence execution requires a validated native GQA lane",
            });
        }
        Ok(())
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn kv_cache_spec(&self) -> LlmKvCacheSpec {
        self.kv_cache_spec
    }

    /// Set the host/resident KV element-type policy for this decoder.
    ///
    /// Production constructors already call this once via
    /// [`resolve_qwen_family_production_kv_cache_policy`]. Remaining call sites
    /// are explicit overrides (golden/parity harnesses that pin F32, or tests).
    /// Validates geometry against the decoder `head_dim`; backend/GQA/flash
    /// checks still happen when the graph is composed for a concrete path.
    pub(crate) fn set_kv_cache_policy(
        &mut self,
        policy: LlmKvCachePolicy,
    ) -> Result<(), GgmlCpuGraphError> {
        let spec = policy.to_spec();
        if let Err(_reason) = spec.validate_geometry(self.dims.head_dim) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "llm KV cache policy is incompatible with decoder head_dim",
            });
        }
        // Drop any resident reuse graph built under the previous element type.
        self.reuse = None;
        self.kv_cache_spec = spec;
        Ok(())
    }

    /// Select the precision contract used by fused self-attention graphs.
    ///
    /// This is an invocation-local graph policy, not a pack or backend global.
    /// Changing it discards a reusable graph so no session can retain kernels
    /// compiled under the previous precision contract.
    pub(crate) fn set_flash_attention_precision(&mut self, precision: GgmlFlashAttentionPrecision) {
        self.reuse = None;
        self.flash_attention_precision = precision;
    }

    /// Ends a decode session/slice: discards any reusable graph poisoned by an
    /// incomplete compute, then releases the CPU per-token grow-to-fit step
    /// buffer. Healthy reusable graphs stay resident so the next request can
    /// re-run without a rebuild. Uploaded weights stay.
    pub(crate) fn take_fused_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.last_fused_compute_evidence.take()
    }

    pub(crate) fn release_session_scoped_buffers(&mut self) {
        if self
            .reuse
            .as_ref()
            .is_some_and(LlmReusableDecodeGraph::is_poisoned)
        {
            self.reuse = None;
        }
        self.last_fused_compute_evidence = None;
        self.runner.release_cpu_step_buffer_pool();
    }

    /// Human-readable provider identity for diagnostics only. Executable
    /// policy in this family consumes the runner's typed backend kind or
    /// capabilities; callers must not parse this label.
    pub(crate) fn backend_label(&self) -> String {
        self.runner.backend_label()
    }

    /// Graph reuse is authorized only by the immutable planner reuse_mode.
    /// Backend placement alone is not proof of reusable execution.
    pub(crate) fn supports_graph_reuse(&self) -> bool {
        qwen_llm_uses_resident_kv_graph(self.resolved_runtime)
    }

    fn serial_cpu_resident_kv(&self) -> bool {
        self.resolved_runtime.backend() == GgmlCpuGraphBackend::Cpu && self.supports_graph_reuse()
    }

    /// Called under exclusive owner access, before prefill. Never discard a
    /// populated prefix mid-request or duplicate weights to change readback.
    pub(crate) fn select_request_output(&mut self, runtime: ResolvedFamilyRuntimeInput) {
        if self.resolved_runtime.output_plan() != runtime.output_plan() {
            self.reuse = None;
            self.resolved_runtime = runtime;
        }
    }

    pub(crate) fn supports_fused_top1(&self) -> bool {
        #[cfg(test)]
        if self.test_native_output_enabled {
            return self.fused_logits_head.is_some();
        }
        self.resolved_runtime.backend().is_gpu_class()
            && self.resolved_runtime.output_plan() == GgmlDecodeOutputPlan::NativeFirstMaxToken
            && self.supports_device_token_embedding()
            && self.fused_logits_head.is_some()
            && self
                .runner
                .backend_capabilities()
                .supports_native_argmax_first_op()
    }

    pub(crate) fn supports_device_token_embedding(&self) -> bool {
        self.device_token_embedding.is_some() && self.supports_graph_reuse()
    }

    fn reused_graph_matches_input(
        &self,
        n_seq: usize,
        max_positions: usize,
        input_kind: QwenReusableDecodeInputKind,
    ) -> bool {
        self.reuse
            .as_ref()
            .map(|reuse| {
                !reuse.is_poisoned()
                    && reuse.n_seq == n_seq
                    && reuse.max_positions == max_positions
                    && reuse.uses_token_ids()
                        == matches!(input_kind, QwenReusableDecodeInputKind::TokenIds)
            })
            .unwrap_or(false)
    }
}

/// Optional LoRA slots for one LLM decoder layer. All `None` = no adapter.
#[derive(Default, Clone, Copy)]
struct QwenLayerLoraSlots {
    attn_q: Option<LoraSlot>,
    attn_k: Option<LoraSlot>,
    attn_v: Option<LoraSlot>,
    attn_output: Option<LoraSlot>,
    ffn_gate: Option<LoraSlot>,
    ffn_up: Option<LoraSlot>,
    ffn_down: Option<LoraSlot>,
}
