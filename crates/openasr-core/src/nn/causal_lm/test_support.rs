//! Reference host materialization and assertions for comparing prepared plans against the legacy oracle.
use super::compile::{
    allocate_fused_logits_head_tensors, allocate_layer_lora_slots, projection_values_for_ggml,
    qwen_llm_weight_arena_context_bytes, upload_fused_logits_head_weights, upload_layer_lora_slots,
};
use super::config::{
    qwen_llm_native_gqa_default_for_backend, qwen_llm_native_gqa_enabled,
    qwen_llm_resolve_use_native_gqa,
};
use super::kv_seed::{
    qwen_batched_seed_written_prefix_lengths, seed_qwen_batched_resident_kv_arena,
    seed_qwen_batched_resident_kv_slot,
};
use super::logits::Qwen3AsrLlmFusedLogitsHeadSpec;
use super::prefill::{
    qwen_llm_prefill_uses_flash_attention_for_backend,
    qwen_llm_safe_gpu_prefill_query_tokens_for_backend,
};
use super::step::{build_fused_logits_top1, validate_fused_top1_token_id};
use super::{
    CpuPrefill, DEFAULT_RMS_NORM_EPSILON, DenseProjectionLayout, LlmWeightHandle,
    QWEN3_LLM_WHOLE_DECODE_GRAPH_SIZE, QkvStorageMode, Qwen3AsrHostKvMode,
    Qwen3AsrLayerKvCacheState, Qwen3AsrLlmDecodeDims, Qwen3AsrLlmLayerWeightHandles,
    Qwen3AsrLlmTransformerError, Qwen3AsrLlmWholeDecoderGraphExecutor, Qwen3AsrLlmWholeStepOutput,
    QwenDecoderContract, QwenDecoderContractGeometry, QwenFamilyLlmLayerTensorNames,
    QwenLayerLoraSlots, QwenPreparedDecoderGraphCompileRequest, QwenQkvExecutionMode,
    QwenQkvWeightHandles, QwenWholeDecoderPlan,
    compile_qwen_whole_decoder_graph_from_prepared_plan, even_prefill_chunk_len,
    quoted_qwen_decoder_system_memory_bytes, qwen_decoder_graph_config,
    qwen_host_kv_mode_for_resolved_runtime, qwen_llm_effective_native_gqa_capability,
    qwen_llm_graph_context_bytes, qwen_llm_stack_config, qwen_llm_uses_resident_kv_graph,
    resolve_qwen_family_production_kv_cache_policy,
};
use crate::GgmlRuntimeSource;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlDecodeOutputPlan,
    GgmlFlashAttentionPrecision, GgmlNativeGqaCapability, GgmlRopeExtParams, GgmlStaticTensor,
    GgmlStaticTensorArena, GgufTensorDataReadError, GgufTensorDataReader,
    ResolvedFamilyRuntimeInput,
};
use crate::models::lora_adapter::ResolvedLoraAdapter;
use crate::models::tensor_binding::render_shape;
use crate::nn::decoder::{
    LlmKvCacheSpec, LlmReusableDecodeGraph, allocate_zeroed_llm_resident_kv_arena,
    build_fixed_kv_attention_mask_bits_for_query_rows,
};
use crate::nn::half::f32_slice_to_f16_bits;

#[derive(Debug, Clone)]
struct DenseProjectionWeight {
    input_width: usize,
    output_width: usize,
    values: Vec<f32>,
    layout: DenseProjectionLayout,
    raw_ggml: Option<OwnedGgmlProjectionWeight>,
}

#[derive(Debug, Clone)]
struct OwnedGgmlProjectionWeight {
    ggml_type: i32,
    dims: Vec<usize>,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
struct FusedQkvProjectionWeight {
    input_width: usize,
    output_width: usize,
    raw_ggml: Option<OwnedGgmlProjectionWeight>,
    values: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub(crate) enum Qwen3AsrLlmLayerAttentionProjection {
    Generic(Qwen3AsrLlmLayerAttentionProjectionGeneric),
}

#[derive(Debug, Clone)]
pub(crate) struct Qwen3AsrLlmLayerAttentionProjectionGeneric {
    /// Explicit head width, since it can no longer always be inferred from
    /// `q_norm_weight.len()` (Qwen2-shaped projections have none).
    head_dim: usize,
    attn_q_name: String,
    attn_k_name: String,
    attn_v_name: String,
    attn_output_name: String,
    /// Native (zero-copy-bindable) pack names for gate/up/down, needed at
    /// `Qwen3AsrLlmWholeDecoderGraphExecutor` construction time to re-bind
    /// these tensors zero-copy from a freshly-reopened `GgmlLoadedWeightContext`
    /// (see `bind_or_arena_llm`). Their host payload is dropped after load
    /// (`dropped_projection_payload`), so the pack name is the ONLY way to
    /// find them again -- callers must not fall back to a family-fixed
    /// naming scheme (e.g. qwen3-asr's own `blk.N.*`) here, or a differently-
    /// named family's pack (e.g. firered-llm's `llm.blk.N.*`) fails to bind.
    ffn_gate_name: String,
    ffn_up_name: String,
    ffn_down_name: String,
    attn_norm_weight: Vec<f32>,
    q_weight: DenseProjectionWeight,
    k_weight: DenseProjectionWeight,
    v_weight: DenseProjectionWeight,
    attn_output_weight: DenseProjectionWeight,
    ffn_norm_weight: Vec<f32>,
    ffn_gate_weight: DenseProjectionWeight,
    ffn_up_weight: DenseProjectionWeight,
    ffn_down_weight: DenseProjectionWeight,
    /// Empty ⇒ no QK-norm (Qwen2's shape); non-empty (== `head_dim`) ⇒
    /// QK-norm applied (Qwen3's shape). Both must agree (both empty or both
    /// `head_dim`-wide) -- validated at load time.
    q_norm_weight: Vec<f32>,
    k_norm_weight: Vec<f32>,
    /// Empty ⇒ no attention bias (Qwen3's shape); non-empty ⇒ bias applied
    /// (Qwen2's shape). Independent of the QK-norm flag above -- the two
    /// axes happen to be inverted between Qwen2 and Qwen3 but are not
    /// coupled in the representation.
    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
}

impl DenseProjectionWeight {
    fn from_tensor(
        tensor_name: &str,
        dims: &[u64],
        values: Vec<f32>,
        expected_input_width: usize,
    ) -> Result<Self, Qwen3AsrLlmTransformerError> {
        if dims.len() != 2 {
            return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
                tensor_name: tensor_name.to_string(),
                shape: render_shape(dims),
                reason: "expected rank-2 matrix".to_string(),
            });
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmTransformerError::NonFiniteTensorValues {
                tensor_name: tensor_name.to_string(),
            });
        }

        let dim0 = dims[0] as usize;
        let dim1 = dims[1] as usize;
        if dim0 == expected_input_width {
            return Self::new(
                tensor_name,
                expected_input_width,
                dim1,
                values,
                DenseProjectionLayout::OutputByInput,
                None,
            );
        }
        if dim1 == expected_input_width {
            return Self::new(
                tensor_name,
                expected_input_width,
                dim0,
                values,
                DenseProjectionLayout::InputByOutput,
                None,
            );
        }
        Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: render_shape(dims),
            reason: format!("expected one dimension to equal hidden_size={expected_input_width}"),
        })
    }

    fn new(
        tensor_name: &str,
        input_width: usize,
        output_width: usize,
        values: Vec<f32>,
        layout: DenseProjectionLayout,
        raw_ggml: Option<OwnedGgmlProjectionWeight>,
    ) -> Result<Self, Qwen3AsrLlmTransformerError> {
        if !values.is_empty() && values.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmTransformerError::NonFiniteTensorValues {
                tensor_name: tensor_name.to_string(),
            });
        }
        Ok(Self {
            input_width,
            output_width,
            values,
            layout,
            raw_ggml,
        })
    }

    fn project_row(
        &self,
        input: &[f32],
        tensor_name: &str,
    ) -> Result<Vec<f32>, Qwen3AsrLlmTransformerError> {
        if input.len() != self.input_width {
            return Err(Qwen3AsrLlmTransformerError::InvalidHiddenStateShape {
                got: input.len(),
                expected: self.input_width,
            });
        }
        self.project_row_rust(input, tensor_name)
    }

    fn project_row_rust(
        &self,
        input: &[f32],
        tensor_name: &str,
    ) -> Result<Vec<f32>, Qwen3AsrLlmTransformerError> {
        let expected_values_len = self.input_width.checked_mul(self.output_width).ok_or(
            Qwen3AsrLlmTransformerError::AllocationOverflow {
                tensor_name: tensor_name.to_string(),
            },
        )?;
        if self.values.len() != expected_values_len {
            return Err(Qwen3AsrLlmTransformerError::ProjectionValuesUnavailable {
                tensor_name: tensor_name.to_string(),
            });
        }
        let mut out = vec![0.0_f32; self.output_width];
        match self.layout {
            DenseProjectionLayout::InputByOutput => {
                for (input_idx, input_value) in input.iter().copied().enumerate() {
                    let row_start = input_idx.checked_mul(self.output_width).ok_or(
                        Qwen3AsrLlmTransformerError::AllocationOverflow {
                            tensor_name: tensor_name.to_string(),
                        },
                    )?;
                    let row = &self.values[row_start..row_start + self.output_width];
                    for (out_idx, weight) in row.iter().copied().enumerate() {
                        out[out_idx] += input_value * weight;
                    }
                }
            }
            DenseProjectionLayout::OutputByInput => {
                for (out_idx, out_value) in out.iter_mut().enumerate() {
                    let row_start = out_idx.checked_mul(self.input_width).ok_or(
                        Qwen3AsrLlmTransformerError::AllocationOverflow {
                            tensor_name: tensor_name.to_string(),
                        },
                    )?;
                    let row = &self.values[row_start..row_start + self.input_width];
                    let mut acc = 0.0_f32;
                    for (input_idx, weight) in row.iter().copied().enumerate() {
                        acc += input[input_idx] * weight;
                    }
                    *out_value = acc;
                }
            }
        }
        Ok(out)
    }
}

impl FusedQkvProjectionWeight {
    fn new(
        q_weight: &DenseProjectionWeight,
        k_weight: &DenseProjectionWeight,
        v_weight: &DenseProjectionWeight,
    ) -> Result<Option<Self>, GgmlCpuGraphError> {
        if q_weight.input_width != k_weight.input_width
            || q_weight.input_width != v_weight.input_width
        {
            return Ok(None);
        }

        let input_width = q_weight.input_width;
        let output_width = q_weight
            .output_width
            .checked_add(k_weight.output_width)
            .and_then(|value| value.checked_add(v_weight.output_width))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "fused qkv projection width overflow",
            })?;

        if let Some(raw_ggml) = fuse_raw_qkv_projection_weights(q_weight, k_weight, v_weight)? {
            return Ok(Some(Self {
                input_width,
                output_width,
                raw_ggml: Some(raw_ggml),
                values: None,
            }));
        }

        // Dense f32 fallback: every contributing projection must carry
        // materialized values. Fail closed rather than concatenating a
        // short buffer if any weight is raw-only (e.g. a mixed raw/dense state).
        if q_weight.values.is_empty() || k_weight.values.is_empty() || v_weight.values.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "fused qkv dense fallback requires materialized q/k/v values",
            });
        }

        let q_values = projection_values_for_ggml(
            q_weight.input_width,
            q_weight.output_width,
            &q_weight.values,
            q_weight.layout,
        )?;
        let k_values = projection_values_for_ggml(
            k_weight.input_width,
            k_weight.output_width,
            &k_weight.values,
            k_weight.layout,
        )?;
        let v_values = projection_values_for_ggml(
            v_weight.input_width,
            v_weight.output_width,
            &v_weight.values,
            v_weight.layout,
        )?;
        let mut values = Vec::with_capacity(output_width * input_width);
        values.extend_from_slice(&q_values);
        values.extend_from_slice(&k_values);
        values.extend_from_slice(&v_values);
        Ok(Some(Self {
            input_width,
            output_width,
            raw_ggml: None,
            values: Some(values),
        }))
    }
}

/// Validate and ALLOCATE (but do not upload) one decode layer's weight tensors
/// into `arena`. All layers must be allocated before ANY upload, because the
/// first upload freezes the arena's backend buffer (no further new_tensor). The
/// returned FusedQkvProjectionWeight is carried to the upload phase.
#[allow(clippy::too_many_arguments)]
fn allocate_decode_layer_tensors(
    arena: &mut GgmlStaticTensorArena,
    loaded: Option<&crate::ggml_runtime::GgmlLoadedWeightContext>,
    attn_norm_weight: &[f32],
    q_weight: &DenseProjectionWeight,
    k_weight: &DenseProjectionWeight,
    v_weight: &DenseProjectionWeight,
    // Empty ⇒ no bias (Qwen3's shape); non-empty ⇒ bias applied (Qwen2's shape).
    q_bias: &[f32],
    k_bias: &[f32],
    v_bias: &[f32],
    output_weight: &DenseProjectionWeight,
    // Empty ⇒ no QK-norm (Qwen2's shape); non-empty ⇒ QK-norm applied
    // (Qwen3's shape). `head_dim` is always required explicitly since it can
    // no longer be inferred from `q_norm_weight.len()` when norm is disabled.
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    head_dim: usize,
    ffn_norm_weight: &[f32],
    ffn_gate_weight: &DenseProjectionWeight,
    ffn_up_weight: &DenseProjectionWeight,
    ffn_down_weight: &DenseProjectionWeight,
    // Native (zero-copy-bindable) tensor names for output/gate/up/down --
    // callers own their family's tensor-naming scheme (qwen's `blk.N.*` vs
    // firered-llm's `llm.blk.N.*`), this function stays name-agnostic.
    output_weight_tensor_name: &str,
    ffn_gate_tensor_name: &str,
    ffn_up_tensor_name: &str,
    ffn_down_tensor_name: &str,
    force_split_qkv: bool,
) -> Result<
    (
        Qwen3AsrLlmLayerWeightHandles,
        Qwen3AsrLlmDecodeDims,
        Option<FusedQkvProjectionWeight>,
    ),
    GgmlCpuGraphError,
> {
    let d_model = attn_norm_weight.len();
    if d_model == 0 || ffn_norm_weight.len() != d_model {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer norm weight width mismatch",
        });
    }
    let has_qk_norm = !q_norm_weight.is_empty() || !k_norm_weight.is_empty();
    if has_qk_norm && (q_norm_weight.len() != head_dim || k_norm_weight.len() != head_dim) {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer q/k norm width mismatch",
        });
    }
    if head_dim == 0 {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer head_dim must be positive",
        });
    }
    if q_weight.input_width != d_model
        || k_weight.input_width != d_model
        || v_weight.input_width != d_model
        || ffn_gate_weight.input_width != d_model
        || ffn_up_weight.input_width != d_model
    {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer input width mismatch",
        });
    }
    if !q_weight.output_width.is_multiple_of(head_dim)
        || !k_weight.output_width.is_multiple_of(head_dim)
        || !v_weight.output_width.is_multiple_of(head_dim)
        || k_weight.output_width != v_weight.output_width
    {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer q/k/v head shape mismatch",
        });
    }
    let has_qkv_bias = !q_bias.is_empty() || !k_bias.is_empty() || !v_bias.is_empty();
    if has_qkv_bias
        && (q_bias.len() != q_weight.output_width
            || k_bias.len() != k_weight.output_width
            || v_bias.len() != v_weight.output_width)
    {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer q/k/v bias width mismatch",
        });
    }
    if output_weight.input_width != q_weight.output_width
        || output_weight.output_width != d_model
        || ffn_gate_weight.output_width != ffn_up_weight.output_width
        || ffn_down_weight.input_width != ffn_gate_weight.output_width
        || ffn_down_weight.output_width != d_model
    {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer output projection shape mismatch",
        });
    }
    let q_heads = q_weight.output_width / head_dim;
    let kv_heads = k_weight.output_width / head_dim;
    if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "decode layer q/kv head ratio mismatch",
        });
    }
    // QKV bias no longer forces the split path: the fused `[q|k|v]` matmul
    // produces the same per-projection columns, and the bias is added on the
    // (ggml-contiguous) per-projection view/copy downstream in `nn::decoder`
    // -- identical arithmetic to the split path, so Qwen2-shaped packs (bias,
    // e.g. funasr/mimo) get the single-matmul decode speedup too.
    let allow_fused_qkv = true;

    let attn_norm = arena.new_tensor_2d_f32(d_model, 1, "qwen_llm_decode_attn_norm_weight")?;
    let q_norm = has_qk_norm
        .then(|| arena.new_tensor_2d_f32(head_dim, 1, "qwen_llm_decode_q_norm_weight"))
        .transpose()?;
    let k_norm = has_qk_norm
        .then(|| arena.new_tensor_2d_f32(head_dim, 1, "qwen_llm_decode_k_norm_weight"))
        .transpose()?;
    let q_bias_tensor = has_qkv_bias
        .then(|| arena.new_tensor_2d_f32(q_weight.output_width, 1, "qwen_llm_decode_q_bias"))
        .transpose()?;
    let k_bias_tensor = has_qkv_bias
        .then(|| arena.new_tensor_2d_f32(k_weight.output_width, 1, "qwen_llm_decode_k_bias"))
        .transpose()?;
    let v_bias_tensor = has_qkv_bias
        .then(|| arena.new_tensor_2d_f32(v_weight.output_width, 1, "qwen_llm_decode_v_bias"))
        .transpose()?;
    let ffn_norm = arena.new_tensor_2d_f32(d_model, 1, "qwen_llm_decode_ffn_norm_weight")?;
    let fused_qkv_weight = if allow_fused_qkv && !force_split_qkv {
        FusedQkvProjectionWeight::new(q_weight, k_weight, v_weight)?
    } else {
        None
    };
    let qkv = match fused_qkv_weight.as_ref() {
        Some(weight) => QwenQkvWeightHandles::Fused(new_fused_qkv_tensor_in_arena(
            arena,
            weight,
            "qwen_llm_decode_qkv_weight",
        )?),
        None => QwenQkvWeightHandles::Split {
            q: LlmWeightHandle::Arena(new_projection_tensor_in_arena(
                arena,
                q_weight,
                "qwen_llm_decode_q_weight",
            )?),
            k: LlmWeightHandle::Arena(new_projection_tensor_in_arena(
                arena,
                k_weight,
                "qwen_llm_decode_k_weight",
            )?),
            v: LlmWeightHandle::Arena(new_projection_tensor_in_arena(
                arena,
                v_weight,
                "qwen_llm_decode_v_weight",
            )?),
        },
    };
    // Bind output/gate/up/down zero-copy from the mmap'd pack when present
    // (native q8/f16, no arena copy); else allocate an arena tensor. These four
    // are unentangled with the fused-QKV path. q/k/v stay arena (they feed the
    // fused-QKV synthetic tensor, which has no on-disk counterpart).
    let output_weight_tensor = bind_or_arena_llm(
        arena,
        loaded,
        output_weight,
        output_weight_tensor_name,
        "qwen_llm_decode_output_weight",
    )?;
    let gate_weight_tensor = bind_or_arena_llm(
        arena,
        loaded,
        ffn_gate_weight,
        ffn_gate_tensor_name,
        "qwen_llm_decode_gate_weight",
    )?;
    let up_weight_tensor = bind_or_arena_llm(
        arena,
        loaded,
        ffn_up_weight,
        ffn_up_tensor_name,
        "qwen_llm_decode_up_weight",
    )?;
    let down_weight_tensor = bind_or_arena_llm(
        arena,
        loaded,
        ffn_down_weight,
        ffn_down_tensor_name,
        "qwen_llm_decode_down_weight",
    )?;

    Ok((
        Qwen3AsrLlmLayerWeightHandles {
            attn_norm_weight: attn_norm,
            qkv,
            q_bias: q_bias_tensor,
            k_bias: k_bias_tensor,
            v_bias: v_bias_tensor,
            output_weight: output_weight_tensor,
            q_norm_weight: q_norm,
            k_norm_weight: k_norm,
            ffn_norm_weight: ffn_norm,
            gate_weight: gate_weight_tensor,
            up_weight: up_weight_tensor,
            down_weight: down_weight_tensor,
            // LoRA slots are populated by the caller after this returns.
            lora: QwenLayerLoraSlots::default(),
        },
        Qwen3AsrLlmDecodeDims {
            d_model,
            q_width: q_weight.output_width,
            k_width: k_weight.output_width,
            v_width: v_weight.output_width,
            head_dim,
            q_heads,
            kv_heads,
        },
        fused_qkv_weight,
    ))
}

/// Bind a decode 2D projection zero-copy from `loaded` (mmap'd pack, native
/// type) when present; else allocate an arena tensor. A `Loaded` handle carries
/// its mmap'd data already (no upload); an `Arena` handle is uploaded later.
fn bind_or_arena_llm(
    arena: &GgmlStaticTensorArena,
    loaded: Option<&crate::ggml_runtime::GgmlLoadedWeightContext>,
    weight: &DenseProjectionWeight,
    tensor_pack_name: &str,
    tensor_name: &'static str,
) -> Result<LlmWeightHandle, GgmlCpuGraphError> {
    // Only weights stored as native [in,out] (raw_ggml present — the loader
    // validated this orientation) are safe to bind zero-copy: the mmap'd dims
    // match what `mul_mat` expects. f32-fallback weights may sit [out,in] on
    // disk and depend on the arena path's transpose, so are NEVER bound.
    if weight.raw_ggml.is_some() {
        return match loaded.and_then(|context| context.tensor(tensor_pack_name)) {
            Some(tensor) => Ok(LlmWeightHandle::Loaded(tensor)),
            None => Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "decode native 2D weight could not be bound zero-copy (host payload was dropped)",
            }),
        };
    }
    Ok(LlmWeightHandle::Arena(new_projection_tensor_in_arena(
        arena,
        weight,
        tensor_name,
    )?))
}

/// Upload one decode layer's weight data into the previously-allocated arena
/// handles. Must run AFTER all layers' tensors are allocated (the first upload
/// freezes the arena's backend buffer).
#[allow(clippy::too_many_arguments)]
fn upload_decode_layer_weights(
    arena: &mut GgmlStaticTensorArena,
    handles: &Qwen3AsrLlmLayerWeightHandles,
    fused_qkv_weight: Option<&FusedQkvProjectionWeight>,
    attn_norm_weight: &[f32],
    q_weight: &DenseProjectionWeight,
    k_weight: &DenseProjectionWeight,
    v_weight: &DenseProjectionWeight,
    q_bias: &[f32],
    k_bias: &[f32],
    v_bias: &[f32],
    output_weight: &DenseProjectionWeight,
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    ffn_norm_weight: &[f32],
    ffn_gate_weight: &DenseProjectionWeight,
    ffn_up_weight: &DenseProjectionWeight,
    ffn_down_weight: &DenseProjectionWeight,
) -> Result<(), GgmlCpuGraphError> {
    arena.set_f32_slice(
        handles.attn_norm_weight,
        attn_norm_weight,
        "qwen_llm_decode_attn_norm_weight",
    )?;
    if let Some(tensor) = handles.q_norm_weight {
        arena.set_f32_slice(tensor, q_norm_weight, "qwen_llm_decode_q_norm_weight")?;
    }
    if let Some(tensor) = handles.k_norm_weight {
        arena.set_f32_slice(tensor, k_norm_weight, "qwen_llm_decode_k_norm_weight")?;
    }
    if let Some(tensor) = handles.q_bias {
        arena.set_f32_slice(tensor, q_bias, "qwen_llm_decode_q_bias")?;
    }
    if let Some(tensor) = handles.k_bias {
        arena.set_f32_slice(tensor, k_bias, "qwen_llm_decode_k_bias")?;
    }
    if let Some(tensor) = handles.v_bias {
        arena.set_f32_slice(tensor, v_bias, "qwen_llm_decode_v_bias")?;
    }
    arena.set_f32_slice(
        handles.ffn_norm_weight,
        ffn_norm_weight,
        "qwen_llm_decode_ffn_norm_weight",
    )?;
    match (&handles.qkv, fused_qkv_weight) {
        (QwenQkvWeightHandles::Fused(tensor), Some(weight)) => {
            upload_fused_qkv_weight_to_arena(arena, *tensor, weight, "qwen_llm_decode_qkv_weight")?;
        }
        (QwenQkvWeightHandles::Split { q, k, v }, None) => {
            for (handle, weight, name) in [
                (q.arena_handle(), q_weight, "qwen_llm_decode_q_weight"),
                (k.arena_handle(), k_weight, "qwen_llm_decode_k_weight"),
                (v.arena_handle(), v_weight, "qwen_llm_decode_v_weight"),
            ] {
                let handle = handle.ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "fixture split QKV handle must be arena-backed",
                })?;
                upload_projection_weight_to_arena(arena, handle, weight, name)?;
            }
        }
        _ => {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "QKV resident handle/payload modes disagree",
            });
        }
    }
    // output/gate/up/down: only `Arena` handles need an upload; `Loaded` ones
    // already carry their mmap'd data (zero-copy).
    if let Some(handle) = handles.output_weight.arena_handle() {
        upload_projection_weight_to_arena(
            arena,
            handle,
            output_weight,
            "qwen_llm_decode_output_weight",
        )?;
    }
    if let Some(handle) = handles.gate_weight.arena_handle() {
        upload_projection_weight_to_arena(
            arena,
            handle,
            ffn_gate_weight,
            "qwen_llm_decode_gate_weight",
        )?;
    }
    if let Some(handle) = handles.up_weight.arena_handle() {
        upload_projection_weight_to_arena(
            arena,
            handle,
            ffn_up_weight,
            "qwen_llm_decode_up_weight",
        )?;
    }
    if let Some(handle) = handles.down_weight.arena_handle() {
        upload_projection_weight_to_arena(
            arena,
            handle,
            ffn_down_weight,
            "qwen_llm_decode_down_weight",
        )?;
    }
    Ok(())
}

impl Qwen3AsrLlmWholeDecoderGraphExecutor {
    pub(crate) fn resolved_runtime(&self) -> ResolvedFamilyRuntimeInput {
        self.resolved_runtime
    }

    pub(crate) fn new(
        projections: &[Qwen3AsrLlmLayerAttentionProjection],
        runtime_source: Option<&GgmlRuntimeSource>,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, GgmlCpuGraphError> {
        Self::new_with_rms_norm_epsilon_and_fused_logits_head(
            projections,
            runtime_source,
            DEFAULT_RMS_NORM_EPSILON,
            None,
            backend,
        )
    }

    pub(crate) fn new_with_rms_norm_epsilon_and_fused_logits_head(
        projections: &[Qwen3AsrLlmLayerAttentionProjection],
        runtime_source: Option<&GgmlRuntimeSource>,
        rms_norm_epsilon: f32,
        fused_logits_head: Option<Qwen3AsrLlmFusedLogitsHeadSpec<'_>>,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, GgmlCpuGraphError> {
        Self::new_with_adapter(
            projections,
            runtime_source,
            rms_norm_epsilon,
            fused_logits_head,
            None,
            backend,
        )
    }

    /// Construct with an optional LoRA adapter.  The adapter's arena tensors
    /// are allocated in the SAME arena as the layer weights (so the entire
    /// graph lives in one backend buffer) and uploaded in the same pass.
    ///
    /// `backend` is this family's already-resolved backend (see
    /// `GgmlAsrExecutionViewRequest::resolved_runtime`'s doc comment) -- the
    /// caller's explicit value, never re-derived here. `runtime_source` is
    /// the same already-open, already-validated source the caller's tensor
    /// reader was built from -- the zero-copy resident-weight bind below
    /// shares that one open mapping instead of a second `File::open` of the
    /// pack, so identity and weight bytes cannot come from different file
    /// generations.
    pub(crate) fn new_with_adapter(
        projections: &[Qwen3AsrLlmLayerAttentionProjection],
        runtime_source: Option<&GgmlRuntimeSource>,
        rms_norm_epsilon: f32,
        fused_logits_head: Option<Qwen3AsrLlmFusedLogitsHeadSpec<'_>>,
        adapter: Option<&ResolvedLoraAdapter>,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, GgmlCpuGraphError> {
        if projections.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder executor requires at least one layer",
            });
        }
        if !rms_norm_epsilon.is_finite() || rms_norm_epsilon <= 0.0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder rms norm epsilon must be finite and positive",
            });
        }
        // This single resident graph is reused across the whole pack lifetime
        // for both prompt-prefill chunks and single-token autoregressive
        // decode steps (the executor-owned resident decoder actor pool);
        // one automatic thread tier must cover both unless the request
        // overrides the thread budget at compute time. This
        // test-only numerical oracle uses the same `Decoder` tier that
        // production family runtimes inherit through the shared prepared-plan
        // compile seam. See `qwen_decoder_graph_config` for the rationale.
        let mut config = qwen_decoder_graph_config(backend);
        config.graph_size = QWEN3_LLM_WHOLE_DECODE_GRAPH_SIZE;
        config.context_bytes = qwen_llm_graph_context_bytes();
        let use_native_gqa = qwen_llm_resolve_use_native_gqa(config.backend);
        let runner = GgmlCpuGraphRunner::new(config)?;
        // goals 7+8: bind output/gate/up/down zero-copy from the mmap'd pack
        // (native q8/f16) instead of copying them into the arena. The context is
        // owned by this executor (drops after `reuse`, before `runner`).
        let loaded = runtime_source.and_then(|source| runner.load_gguf_weight_context(source).ok());
        let mut arena = runner
            .start_static_tensor_arena(qwen_llm_weight_arena_context_bytes(projections.len())?)?;
        let mut layers = Vec::with_capacity(projections.len());
        let mut fused_qkvs = Vec::with_capacity(projections.len());
        let mut dims: Option<Qwen3AsrLlmDecodeDims> = None;
        // Pass 1: allocate ALL layers' tensors first — the first upload freezes
        // the arena's backend buffer, after which no new tensors may be created.
        for projection in projections.iter() {
            let Qwen3AsrLlmLayerAttentionProjection::Generic(inner) = projection;
            // Allocate LoRA slots first so QKV storage can be selected once,
            // before any base tensor is declared. Per-projection Q/K/V LoRA
            // requires split weights; otherwise fused and split storage are
            // mutually exclusive.
            let layer_lora = allocate_layer_lora_slots(
                &arena,
                adapter,
                &inner.attn_q_name,
                &inner.attn_k_name,
                &inner.attn_v_name,
                &inner.attn_output_name,
                &inner.ffn_gate_name,
                &inner.ffn_up_name,
                &inner.ffn_down_name,
            )?;
            let force_split_qkv = layer_lora.attn_q.is_some()
                || layer_lora.attn_k.is_some()
                || layer_lora.attn_v.is_some();
            // Zero-copy re-bind names MUST come from the loaded projection's own
            // recorded pack names (`inner.attn_output_name`/`ffn_*_name`), not a
            // family-fixed scheme like `llm_layer_tensor_names` -- the latter only
            // happens to match qwen3-asr's own `blk.N.*` on-disk names and silently
            // fails to bind a differently-prefixed family's pack (e.g. firered-llm's
            // `llm.blk.N.*`) with "host payload was dropped", since these tensors'
            // host bytes are dropped after load and only re-derivable by name.
            let (mut handles, layer_dims, fused_qkv) = allocate_decode_layer_tensors(
                &mut arena,
                loaded.as_ref(),
                &inner.attn_norm_weight,
                &inner.q_weight,
                &inner.k_weight,
                &inner.v_weight,
                &inner.q_bias,
                &inner.k_bias,
                &inner.v_bias,
                &inner.attn_output_weight,
                &inner.q_norm_weight,
                &inner.k_norm_weight,
                inner.head_dim,
                &inner.ffn_norm_weight,
                &inner.ffn_gate_weight,
                &inner.ffn_up_weight,
                &inner.ffn_down_weight,
                &inner.attn_output_name,
                &inner.ffn_gate_name,
                &inner.ffn_up_name,
                &inner.ffn_down_name,
                force_split_qkv,
            )?;
            handles.lora = layer_lora;
            match dims {
                None => {
                    dims = Some(layer_dims);
                }
                Some(existing) if existing != layer_dims => {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder layers have inconsistent dimensions",
                    });
                }
                Some(_) => {}
            }
            layers.push(handles);
            fused_qkvs.push(fused_qkv);
        }
        let dims = dims.expect("non-empty projections set dims");
        let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
            None,
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        let fused_logits_head = match fused_logits_head {
            Some(spec) => {
                let handles =
                    allocate_fused_logits_head_tensors(&mut arena, loaded.as_ref(), dims, &spec)?;
                upload_fused_logits_head_weights(&mut arena, &handles, &spec)?;
                Some(handles)
            }
            None => None,
        };
        // Pass 2: upload all layers' weight data into the allocated handles.
        for (layer_index, projection) in projections.iter().enumerate() {
            let Qwen3AsrLlmLayerAttentionProjection::Generic(inner) = projection;
            upload_decode_layer_weights(
                &mut arena,
                &layers[layer_index],
                fused_qkvs[layer_index].as_ref(),
                &inner.attn_norm_weight,
                &inner.q_weight,
                &inner.k_weight,
                &inner.v_weight,
                &inner.q_bias,
                &inner.k_bias,
                &inner.v_bias,
                &inner.attn_output_weight,
                &inner.q_norm_weight,
                &inner.k_norm_weight,
                &inner.ffn_norm_weight,
                &inner.ffn_gate_weight,
                &inner.ffn_up_weight,
                &inner.ffn_down_weight,
            )?;
            upload_layer_lora_slots(
                &mut arena,
                adapter,
                &layers[layer_index].lora,
                &inner.attn_q_name,
                &inner.attn_k_name,
                &inner.attn_v_name,
                &inner.attn_output_name,
                &inner.ffn_gate_name,
                &inner.ffn_up_name,
                &inner.ffn_down_name,
            )?;
        }
        let mut executor = Self {
            reuse: None,
            device_token_embedding: None,
            cpu_prefill: CpuPrefill::Chunked,
            loaded,
            runner,
            arena,
            layers,
            fused_logits_head,
            resolved_runtime,
            dims,
            use_native_gqa,
            rms_norm_epsilon,
            kv_cache_spec: LlmKvCacheSpec::DEFAULT,
            flash_attention_precision: GgmlFlashAttentionPrecision::Default,
            last_fused_compute_evidence: None,
            test_native_output_enabled: true,
            materialization_peak_staging_bytes: 0,
        };
        // Shared production policy for every family that builds this executor
        // (qwen/mimo/firered2/moss/serve-batch). Discrete GPU and the
        // OPENASR_QWEN_KV_CACHE_F32 opt-out stay on Default.
        let policy = resolve_qwen_family_production_kv_cache_policy(
            executor.runner.backend_kind(),
            executor.dims.head_dim,
        );
        executor.set_kv_cache_policy(policy)?;
        Ok(executor)
    }

    pub(crate) fn reused_batch_width_for_test(&self) -> Option<usize> {
        self.reuse.as_ref().map(|reuse| reuse.n_seq)
    }
}

fn new_projection_tensor_in_arena(
    arena: &GgmlStaticTensorArena,
    weight: &DenseProjectionWeight,
    tensor_name: &'static str,
) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
    if let Some(raw) = &weight.raw_ggml {
        return arena.new_matmul_weight_2d_typed(
            raw.dims[0],
            raw.dims[1],
            raw.ggml_type,
            tensor_name,
        );
    }
    arena.new_tensor_2d_f32(weight.input_width, weight.output_width, tensor_name)
}

fn new_fused_qkv_tensor_in_arena(
    arena: &GgmlStaticTensorArena,
    weight: &FusedQkvProjectionWeight,
    tensor_name: &'static str,
) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
    if let Some(raw) = &weight.raw_ggml {
        return arena.new_matmul_weight_2d_typed(
            raw.dims[0],
            raw.dims[1],
            raw.ggml_type,
            tensor_name,
        );
    }
    arena.new_tensor_2d_f32(weight.input_width, weight.output_width, tensor_name)
}

fn upload_projection_weight_to_arena(
    arena: &mut GgmlStaticTensorArena,
    tensor: GgmlStaticTensor,
    weight: &DenseProjectionWeight,
    tensor_name: &'static str,
) -> Result<(), GgmlCpuGraphError> {
    if let Some(raw) = &weight.raw_ggml {
        return arena.set_bytes_slice(tensor, &raw.bytes, tensor_name);
    }
    if weight.values.is_empty() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "projection weight is missing materialized f32 values",
        });
    }
    let values = projection_values_for_ggml(
        weight.input_width,
        weight.output_width,
        &weight.values,
        weight.layout,
    )?;
    arena.set_f32_slice(tensor, &values, tensor_name)?;
    Ok(())
}

fn upload_fused_qkv_weight_to_arena(
    arena: &mut GgmlStaticTensorArena,
    tensor: GgmlStaticTensor,
    weight: &FusedQkvProjectionWeight,
    tensor_name: &'static str,
) -> Result<(), GgmlCpuGraphError> {
    if let Some(raw) = &weight.raw_ggml {
        return arena.set_bytes_slice(tensor, &raw.bytes, tensor_name);
    }
    let values = weight
        .values
        .as_ref()
        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
            reason: "fused qkv weight is missing upload payload",
        })?;
    arena.set_f32_slice(tensor, values, tensor_name)?;
    Ok(())
}

fn fuse_raw_qkv_projection_weights(
    q_weight: &DenseProjectionWeight,
    k_weight: &DenseProjectionWeight,
    v_weight: &DenseProjectionWeight,
) -> Result<Option<OwnedGgmlProjectionWeight>, GgmlCpuGraphError> {
    let (Some(q_raw), Some(k_raw), Some(v_raw)) = (
        q_weight.raw_ggml.as_ref(),
        k_weight.raw_ggml.as_ref(),
        v_weight.raw_ggml.as_ref(),
    ) else {
        return Ok(None);
    };

    if q_raw.ggml_type != k_raw.ggml_type
        || q_raw.ggml_type != v_raw.ggml_type
        || q_raw.dims.len() != 2
        || k_raw.dims.len() != 2
        || v_raw.dims.len() != 2
        || q_raw.dims[0] != k_raw.dims[0]
        || q_raw.dims[0] != v_raw.dims[0]
    {
        return Ok(None);
    }

    let output_width = q_raw.dims[1]
        .checked_add(k_raw.dims[1])
        .and_then(|value| value.checked_add(v_raw.dims[1]))
        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
            reason: "fused raw qkv projection width overflow",
        })?;
    let mut bytes = Vec::with_capacity(
        q_raw
            .bytes
            .len()
            .checked_add(k_raw.bytes.len())
            .and_then(|value| value.checked_add(v_raw.bytes.len()))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "fused raw qkv byte width overflow",
            })?,
    );
    bytes.extend_from_slice(&q_raw.bytes);
    bytes.extend_from_slice(&k_raw.bytes);
    bytes.extend_from_slice(&v_raw.bytes);
    Ok(Some(OwnedGgmlProjectionWeight {
        ggml_type: q_raw.ggml_type,
        dims: vec![q_raw.dims[0], output_width],
        bytes,
    }))
}

impl QwenWholeDecoderPlan {
    fn retained_weight_payload_bytes(&self) -> usize {
        // The representation intentionally has no byte/f32 payload field.
        0
    }
}

/// Load one decoder-only LLM layer's projections from `reader`, parameterized
/// over the two axes that differ between Qwen2 and Qwen3 (QK-norm,
/// attention bias) via `names`' `Option` fields, rather than hard-coding
/// either family's shape. Shared by qwen3-asr
/// (`load_qwen3_llm_layer_attention_projection_generic`, always QK-norm, never
/// bias) and firered-llm (always bias, never QK-norm -- see
/// `models::firered_llm::llm_transformer`).
pub(crate) fn load_qwen_family_llm_layer_attention_projection_generic(
    reader: &GgufTensorDataReader,
    names: QwenFamilyLlmLayerTensorNames,
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    materialize_qkv: bool,
) -> Result<Qwen3AsrLlmLayerAttentionProjectionGeneric, Qwen3AsrLlmTransformerError> {
    let attn_norm_weight = load_vector_weight(reader, &names.attn_norm_name, d_model)?;
    let q_norm_weight = match &names.q_norm_name {
        Some(name) => load_non_empty_vector_weight(reader, name)?,
        None => Vec::new(),
    };
    let k_norm_weight = match &names.k_norm_name {
        Some(name) => load_non_empty_vector_weight(reader, name)?,
        None => Vec::new(),
    };
    let q_output_width = projection_output_width(n_heads, head_dim)?;
    let kv_output_width = projection_output_width(n_kv_heads, head_dim)?;
    // q is non-square under GQA, so its storage orientation is unambiguous;
    // load it with explicit geometry and reuse its resolved layout for the
    // (possibly square) k/v projections. This guarantees q/k/v share one
    // orientation, so the fused-QKV builder never sees a mixed raw/dense state.
    let q_weight = load_projection_weight_with_input_output(
        reader,
        &names.attn_q_name,
        d_model,
        q_output_width,
        materialize_qkv,
    )?;
    // Fail closed on stale packs that stored projections in PyTorch [out,in]
    // order. Correct qwen-family packs follow the ggml [in,out] convention,
    // under which the non-square GQA q-projection resolves to
    // OutputByInput. A q resolving to InputByOutput means the dims were
    // written reversed by an older importer, which would otherwise silently
    // produce garbage tokens rather than fail.
    if q_weight.layout != DenseProjectionLayout::OutputByInput {
        return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: names.attn_q_name.clone(),
            shape: format!("[output={q_output_width}, input={d_model}]"),
            reason: "qwen-family projection weights must use the ggml [in, out] dim order; \
                     this pack stores them as [out, in], which indicates it was built by \
                     an older importer — re-pack from source with the current build"
                .to_string(),
        });
    }
    let k_weight = load_projection_weight_with_layout(
        reader,
        &names.attn_k_name,
        d_model,
        kv_output_width,
        q_weight.layout,
        materialize_qkv,
    )?;
    let v_weight = load_projection_weight_with_layout(
        reader,
        &names.attn_v_name,
        d_model,
        kv_output_width,
        q_weight.layout,
        materialize_qkv,
    )?;
    let q_bias = match &names.q_bias_name {
        Some(name) => load_vector_weight(reader, name, q_weight.output_width)?,
        None => Vec::new(),
    };
    let k_bias = match &names.k_bias_name {
        Some(name) => load_vector_weight(reader, name, k_weight.output_width)?,
        None => Vec::new(),
    };
    let v_bias = match &names.v_bias_name {
        Some(name) => load_vector_weight(reader, name, v_weight.output_width)?,
        None => Vec::new(),
    };
    let attn_output_weight = load_projection_weight_with_input_output(
        reader,
        &names.attn_output_name,
        q_weight.output_width,
        d_model,
        false,
    )?;
    let ffn_norm_weight = load_vector_weight(reader, &names.ffn_norm_name, d_model)?;
    let ffn_gate_weight = load_projection_weight(reader, &names.ffn_gate_name, d_model)?;
    let ffn_up_weight = load_projection_weight(reader, &names.ffn_up_name, d_model)?;
    if ffn_gate_weight.output_width != ffn_up_weight.output_width {
        return Err(Qwen3AsrLlmTransformerError::FfnProjectionWidthMismatch {
            gate_width: ffn_gate_weight.output_width,
            up_width: ffn_up_weight.output_width,
        });
    }
    let ffn_down_weight = load_projection_weight_with_input_output(
        reader,
        &names.ffn_down_name,
        ffn_gate_weight.output_width,
        d_model,
        false,
    )?;

    Ok(Qwen3AsrLlmLayerAttentionProjectionGeneric {
        head_dim,
        attn_q_name: names.attn_q_name,
        attn_k_name: names.attn_k_name,
        attn_v_name: names.attn_v_name,
        attn_output_name: names.attn_output_name,
        ffn_gate_name: names.ffn_gate_name,
        ffn_up_name: names.ffn_up_name,
        ffn_down_name: names.ffn_down_name,
        attn_norm_weight,
        q_weight,
        k_weight,
        v_weight,
        // output/gate/up/down are bound zero-copy from the mmap'd pack at decode
        // (goals 7+8), so drop their resident host payload here — the ~hundreds
        // of MB this cached struct otherwise holds. `bind_or_arena_llm` fails
        // closed if the zero-copy binding is somehow unavailable.
        attn_output_weight: dropped_projection_payload(attn_output_weight),
        ffn_norm_weight,
        ffn_gate_weight: dropped_projection_payload(ffn_gate_weight),
        ffn_up_weight: dropped_projection_payload(ffn_up_weight),
        ffn_down_weight: dropped_projection_payload(ffn_down_weight),
        q_norm_weight,
        k_norm_weight,
        q_bias,
        k_bias,
        v_bias,
    })
}

/// Drop a projection's resident host payload (f32 values + raw native bytes),
/// keeping its shape metadata (input/output width, layout, dims/type). Used for
/// weights bound zero-copy at decode — the host copy is dead weight in the
/// cached prepared-runtime projections.
fn dropped_projection_payload(mut weight: DenseProjectionWeight) -> DenseProjectionWeight {
    // Only native [in,out] weights (raw_ggml present) are bound zero-copy — drop
    // their host bytes. f32-fallback weights KEEP their `values`: the arena path
    // is their only route (the loaded path can't fix their on-disk orientation).
    if let Some(raw) = weight.raw_ggml.as_mut() {
        raw.bytes = Vec::new();
    }
    weight
}

fn load_projection_weight(
    reader: &GgufTensorDataReader,
    tensor_name: &str,
    d_model: usize,
) -> Result<DenseProjectionWeight, Qwen3AsrLlmTransformerError> {
    let metadata = reader.tensor_index().get(tensor_name).ok_or_else(|| {
        Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: "[]".to_string(),
            reason: "tensor is missing from GGUF tensor index".to_string(),
        }
    })?;
    let dims = metadata.dims.clone();
    let (input_width, output_width, layout) =
        parse_projection_shape_for_input(tensor_name, &dims, d_model)?;
    let raw_ggml = load_direct_projection_weight_payload(
        reader,
        tensor_name,
        input_width,
        output_width,
        layout,
    )?;
    let values = if raw_ggml.is_none() {
        reader
            .host_tensor_f32_copy_dequantized_by_name(tensor_name, &dims)
            .map_err(map_tensor_read_error)?
    } else {
        Vec::new()
    };
    DenseProjectionWeight::new(
        tensor_name,
        input_width,
        output_width,
        values,
        layout,
        raw_ggml,
    )
}

fn load_projection_weight_with_input_output(
    reader: &GgufTensorDataReader,
    tensor_name: &str,
    input_width: usize,
    output_width: usize,
    materialize_if_raw: bool,
) -> Result<DenseProjectionWeight, Qwen3AsrLlmTransformerError> {
    let metadata = reader.tensor_index().get(tensor_name).ok_or_else(|| {
        Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: "[]".to_string(),
            reason: "tensor is missing from GGUF tensor index".to_string(),
        }
    })?;
    let dims = metadata.dims.clone();
    if dims.len() != 2 {
        return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: render_shape(&dims),
            reason: "expected rank-2 matrix".to_string(),
        });
    }
    let dim0 = dims[0] as usize;
    let dim1 = dims[1] as usize;
    if dim0 == input_width && dim1 == output_width {
        let raw_ggml = load_direct_projection_weight_payload(
            reader,
            tensor_name,
            input_width,
            output_width,
            DenseProjectionLayout::OutputByInput,
        )?;
        let values = if raw_ggml.is_none() || materialize_if_raw {
            reader
                .host_tensor_f32_copy_dequantized_by_name(tensor_name, &dims)
                .map_err(map_tensor_read_error)?
        } else {
            Vec::new()
        };
        return DenseProjectionWeight::new(
            tensor_name,
            input_width,
            output_width,
            values,
            DenseProjectionLayout::OutputByInput,
            raw_ggml,
        );
    }
    if dim0 == output_width && dim1 == input_width {
        let values = reader
            .host_tensor_f32_copy_dequantized_by_name(tensor_name, &dims)
            .map_err(map_tensor_read_error)?;
        return DenseProjectionWeight::new(
            tensor_name,
            input_width,
            output_width,
            values,
            DenseProjectionLayout::InputByOutput,
            None,
        );
    }
    Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
        tensor_name: tensor_name.to_string(),
        shape: render_shape(&dims),
        reason: format!(
            "expected [{} x {}] or [{} x {}]",
            input_width, output_width, output_width, input_width
        ),
    })
}

fn projection_output_width(
    heads: usize,
    head_dim: usize,
) -> Result<usize, Qwen3AsrLlmTransformerError> {
    heads
        .checked_mul(head_dim)
        .ok_or_else(|| Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: "<qkv projection>".to_string(),
            shape: format!("heads={heads} head_dim={head_dim}"),
            reason: "qkv projection output width overflow".to_string(),
        })
}

/// Loads a projection weight with an explicit `(input, output)` geometry under a
/// caller-supplied storage `layout`, never guessing orientation.
///
/// q/k/v in one attention layer are written with a single orientation; the
/// square k/v matrices (when `kv_heads * head_dim == d_model`) are ambiguous on
/// their own, so the caller resolves the layout from the non-square q
/// projection and forces it here. This keeps all three projections on one
/// orientation, so the fused-QKV path cannot land on a mixed raw/dense state.
fn load_projection_weight_with_layout(
    reader: &GgufTensorDataReader,
    tensor_name: &str,
    input_width: usize,
    output_width: usize,
    layout: DenseProjectionLayout,
    materialize_if_raw: bool,
) -> Result<DenseProjectionWeight, Qwen3AsrLlmTransformerError> {
    let metadata = reader.tensor_index().get(tensor_name).ok_or_else(|| {
        Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: "[]".to_string(),
            reason: "tensor is missing from GGUF tensor index".to_string(),
        }
    })?;
    let dims = metadata.dims.clone();
    if dims.len() != 2 {
        return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: render_shape(&dims),
            reason: "expected rank-2 matrix".to_string(),
        });
    }
    let expected = match layout {
        DenseProjectionLayout::OutputByInput => [input_width as u64, output_width as u64],
        DenseProjectionLayout::InputByOutput => [output_width as u64, input_width as u64],
    };
    if dims.as_slice() != expected {
        return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: render_shape(&dims),
            reason: format!("expected {expected:?} for the layer's resolved projection layout"),
        });
    }
    let raw_ggml = load_direct_projection_weight_payload(
        reader,
        tensor_name,
        input_width,
        output_width,
        layout,
    )?;
    let values = if raw_ggml.is_none() || materialize_if_raw {
        reader
            .host_tensor_f32_copy_dequantized_by_name(tensor_name, &dims)
            .map_err(map_tensor_read_error)?
    } else {
        Vec::new()
    };
    DenseProjectionWeight::new(
        tensor_name,
        input_width,
        output_width,
        values,
        layout,
        raw_ggml,
    )
}

fn parse_projection_shape_for_input(
    tensor_name: &str,
    dims: &[u64],
    expected_input_width: usize,
) -> Result<(usize, usize, DenseProjectionLayout), Qwen3AsrLlmTransformerError> {
    if dims.len() != 2 {
        return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: render_shape(dims),
            reason: "expected rank-2 matrix".to_string(),
        });
    }
    let dim0 = dims[0] as usize;
    let dim1 = dims[1] as usize;
    if dim0 == expected_input_width {
        return Ok((
            expected_input_width,
            dim1,
            DenseProjectionLayout::OutputByInput,
        ));
    }
    if dim1 == expected_input_width {
        return Ok((
            expected_input_width,
            dim0,
            DenseProjectionLayout::InputByOutput,
        ));
    }
    Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
        tensor_name: tensor_name.to_string(),
        shape: render_shape(dims),
        reason: format!("expected one dimension to equal hidden_size={expected_input_width}"),
    })
}

fn load_direct_projection_weight_payload(
    reader: &GgufTensorDataReader,
    tensor_name: &str,
    input_width: usize,
    output_width: usize,
    layout: DenseProjectionLayout,
) -> Result<Option<OwnedGgmlProjectionWeight>, Qwen3AsrLlmTransformerError> {
    if layout != DenseProjectionLayout::OutputByInput {
        return Ok(None);
    }
    let payload = reader
        .weight_tensor_payload_by_name(tensor_name)
        .map_err(map_tensor_read_error)?;
    if payload.dims.as_slice() != [input_width, output_width] {
        return Ok(None);
    }
    Ok(Some(OwnedGgmlProjectionWeight {
        ggml_type: payload.element_type.ggml_type(),
        dims: payload.dims,
        bytes: payload.bytes.to_vec(),
    }))
}

fn load_vector_weight(
    reader: &GgufTensorDataReader,
    tensor_name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, Qwen3AsrLlmTransformerError> {
    let dims = vec![expected_len as u64];
    let values = reader
        .host_tensor_f32_copy_dequantized_by_name(tensor_name, &dims)
        .map_err(map_tensor_read_error)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Qwen3AsrLlmTransformerError::NonFiniteTensorValues {
            tensor_name: tensor_name.to_string(),
        });
    }
    Ok(values)
}

fn load_non_empty_vector_weight(
    reader: &GgufTensorDataReader,
    tensor_name: &str,
) -> Result<Vec<f32>, Qwen3AsrLlmTransformerError> {
    let metadata = reader.tensor_index().get(tensor_name).ok_or_else(|| {
        Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: "[]".to_string(),
            reason: "tensor is missing from GGUF tensor index".to_string(),
        }
    })?;
    if metadata.dims.len() != 1 || metadata.dims[0] == 0 {
        return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: render_shape(&metadata.dims),
            reason: "expected non-empty rank-1 vector".to_string(),
        });
    }
    let values = reader
        .host_tensor_f32_copy_dequantized_by_name(tensor_name, &metadata.dims)
        .map_err(map_tensor_read_error)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Qwen3AsrLlmTransformerError::NonFiniteTensorValues {
            tensor_name: tensor_name.to_string(),
        });
    }
    Ok(values)
}

fn apply_segmented_rms_norm_with_weight(
    values: &mut [f32],
    weight: &[f32],
    epsilon: f32,
) -> Result<(), Qwen3AsrLlmTransformerError> {
    let norm_width = weight.len();
    if norm_width == 0 || !values.len().is_multiple_of(norm_width) {
        return Err(Qwen3AsrLlmTransformerError::QkNormWidthMismatch {
            vector_width: values.len(),
            norm_width,
        });
    }
    for chunk in values.chunks_exact_mut(norm_width) {
        let mut ss = 0.0_f32;
        for value in chunk.iter().copied() {
            ss += value * value;
        }
        let inv_rms = (ss / norm_width as f32 + epsilon).sqrt().recip();
        for idx in 0..norm_width {
            chunk[idx] = chunk[idx] * inv_rms * weight[idx];
        }
    }
    Ok(())
}

fn map_tensor_read_error(error: GgufTensorDataReadError) -> Qwen3AsrLlmTransformerError {
    Qwen3AsrLlmTransformerError::TensorReadFailed {
        reason: error.to_string(),
    }
}

fn assert_qwen2_scheduler_vectors_close(label: &str, scheduled: &[f32], direct: &[f32]) {
    assert_eq!(scheduled.len(), direct.len(), "{label} length mismatch");
    let mut max_abs = 0.0_f64;
    let mut squared_error = 0.0_f64;
    let mut squared_reference = 0.0_f64;
    for (&scheduled, &direct) in scheduled.iter().zip(direct) {
        assert!(
            scheduled.is_finite() && direct.is_finite(),
            "{label} non-finite"
        );
        let error = f64::from(scheduled) - f64::from(direct);
        max_abs = max_abs.max(error.abs());
        squared_error += error * error;
        squared_reference += f64::from(direct) * f64::from(direct);
    }
    let relative_l2 = if squared_reference == 0.0 {
        squared_error.sqrt()
    } else {
        (squared_error / squared_reference).sqrt()
    };
    eprintln!("qwen2 scheduler parity {label}: max_abs={max_abs:.9} relative_l2={relative_l2:.12}");
    assert!(
        relative_l2 <= 1.0e-5,
        "{label} scheduler drift exceeds numerical tolerance: max_abs={max_abs:.9} relative_l2={relative_l2:.12}"
    );
}

pub(crate) fn check_cancel_and_recovery(source: &GgmlRuntimeSource, plan: QwenWholeDecoderPlan) {
    let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(source).unwrap();
    let runtime = ResolvedFamilyRuntimeInput::resolve(
        Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
    )
    .for_serial_cpu_resident_kv();
    let mut decoder = Qwen3AsrLlmWholeDecoderGraphExecutor::new_from_plan_with_preflight(
        &plan, &preflight, runtime,
    )
    .unwrap();
    let control = std::sync::Arc::new(crate::api::backend::TranscriptionControl::new());
    let hidden = deterministic_prefill_hidden(16, 4);
    let prefill = |decoder: &mut Qwen3AsrLlmWholeDecoderGraphExecutor, count, control| {
        decoder.run_prefill_into_reused_batched(
            &hidden[..16 * count],
            count,
            1,
            32,
            1_000_000.0,
            control,
        )
    };
    assert_eq!(decoder.resident_prefill_width(65), 32);
    let first = prefill(&mut decoder, 2, &control).unwrap();
    assert!(first.layer_kv.is_empty());
    let step = decoder
        .run_step_reused_batched(&hidden[32..48], &[2], 1_000_000.0, 32)
        .unwrap();
    assert!(step.layer_kv.is_empty());
    decoder.release_session_scoped_buffers();
    assert!(decoder.reuse.is_some());
    prefill(&mut decoder, 4, &control).unwrap();
    let canceled = std::sync::Arc::new(crate::api::backend::TranscriptionControl::new());
    canceled.request_cancel();
    assert!(matches!(
        prefill(&mut decoder, 2, &canceled),
        Err(GgmlCpuGraphError::Canceled)
    ));
    assert_eq!(
        prefill(&mut decoder, 2, &control).unwrap().hidden,
        first.hidden
    );
    let flag = canceled.cancel_flag();
    let previous = crate::ggml_runtime::arm_thread_job_cancel_flag(Some(flag.clone()));
    let aborted = decoder.run_step_reused_batched(&hidden[32..48], &[2], 1_000_000.0, 32);
    assert!(crate::ggml_runtime::disarm_thread_job_cancel_flag_if_current(&flag, previous));
    assert!(matches!(aborted, Err(GgmlCpuGraphError::Aborted)));
    assert!(decoder.reuse.as_ref().unwrap().is_poisoned());
    decoder.release_session_scoped_buffers();
    assert!(decoder.reuse.is_none());
    assert_eq!(
        prefill(&mut decoder, 2, &control).unwrap().hidden,
        first.hidden
    );
    let single = decoder.with_single_prompt_prefill();
    assert_eq!(single.resident_prefill_width(65), 65);
}

pub(crate) fn check_materialization_peak(source: &GgmlRuntimeSource, plan: QwenWholeDecoderPlan) {
    assert_eq!(plan.retained_weight_payload_bytes(), 0);
    assert!(matches!(
        plan.layers[0].qkv_storage_mode(false),
        QkvStorageMode::Fused {
            ggml_type: crate::ggml_runtime::GGML_TYPE_F32
        }
    ));
    assert!(matches!(
        plan.layers[0].qkv_storage_mode(true),
        QkvStorageMode::Split
    ));

    let preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(
                source,
            )
            .expect("decoder fixture preflight");
    let executor = Qwen3AsrLlmWholeDecoderGraphExecutor::new_from_plan_with_preflight(
        &plan,
        &preflight,
        ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        ),
    )
    .expect("materialize planned decoder");
    let one_layer_payload = [
        Some(&plan.layers[0].attn_norm),
        plan.layers[0].q_norm.as_ref(),
        plan.layers[0].k_norm.as_ref(),
        Some(&plan.layers[0].ffn_norm),
    ]
    .into_iter()
    .flatten()
    .map(|weight| usize::try_from(weight.size_bytes).expect("vector size"))
    .chain(
        [
            &plan.layers[0].q,
            &plan.layers[0].k,
            &plan.layers[0].v,
            &plan.layers[0].output,
            &plan.layers[0].gate,
            &plan.layers[0].up,
            &plan.layers[0].down,
        ]
        .into_iter()
        .map(|weight| usize::try_from(weight.size_bytes).expect("projection size")),
    )
    .sum::<usize>();
    assert!(
        executor.materialization_peak_staging_bytes <= one_layer_payload,
        "peak staging {} must fit within one layer payload {one_layer_payload}",
        executor.materialization_peak_staging_bytes
    );
}

pub(crate) fn check_split_qkv_parity(
    source: &GgmlRuntimeSource,
    plan: QwenWholeDecoderPlan,
    width: usize,
) {
    let preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(
                source,
            )
            .expect("decoder fixture preflight");

    let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
        Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
    );
    let mut fused =
        Qwen3AsrLlmWholeDecoderGraphExecutor::new_from_plan_with_preflight_and_lora_for_qwen(
            &plan,
            &preflight,
            None,
            None,
            None,
            resolved_runtime,
            QwenQkvExecutionMode::FusedArena,
        )
        .expect("fused decoder");
    let mut split =
        Qwen3AsrLlmWholeDecoderGraphExecutor::new_from_plan_with_preflight_and_lora_for_qwen(
            &plan,
            &preflight,
            None,
            None,
            None,
            resolved_runtime,
            QwenQkvExecutionMode::SplitLoaded,
        )
        .expect("split-loaded decoder");

    assert!(
        fused
            .layers
            .iter()
            .all(|layer| matches!(layer.qkv, QwenQkvWeightHandles::Fused(_)))
    );
    assert!(split.layers.iter().all(|layer| matches!(
        layer.qkv,
        QwenQkvWeightHandles::Split {
            q: LlmWeightHandle::Loaded(_),
            k: LlmWeightHandle::Loaded(_),
            v: LlmWeightHandle::Loaded(_),
        } | QwenQkvWeightHandles::FusedQvSplitK {
            k: LlmWeightHandle::Loaded(_),
            ..
        }
    )));

    let token_count = 7;
    let hidden = deterministic_prefill_hidden(width, token_count);
    let fused = fused
        .run_prefill(&hidden, token_count, 1_000_000.0)
        .expect("fused prefill");
    let split = split
        .run_prefill(&hidden, token_count, 1_000_000.0)
        .expect("split-loaded prefill");
    assert_qwen2_scheduler_vectors_close("split-loaded hidden", &split.hidden, &fused.hidden);
    assert_eq!(split.layer_kv.len(), fused.layer_kv.len());
    for (layer_index, ((split_k, split_v), (fused_k, fused_v))) in
        split.layer_kv.iter().zip(&fused.layer_kv).enumerate()
    {
        assert_qwen2_scheduler_vectors_close(
            &format!("split-loaded layer {layer_index} key"),
            split_k,
            fused_k,
        );
        assert_qwen2_scheduler_vectors_close(
            &format!("split-loaded layer {layer_index} value"),
            split_v,
            fused_v,
        );
    }
}

pub(crate) fn check_prepared_compile(
    source: &GgmlRuntimeSource,
    plan: QwenWholeDecoderPlan,
    width: usize,
) {
    let preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(
                source,
            )
            .expect("decoder fixture preflight");
    let executor = compile_qwen_whole_decoder_graph_from_prepared_plan(
        QwenPreparedDecoderGraphCompileRequest {
            plan: &plan,
            preflight: &preflight,
            rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
            fused_logits_head: None,
            token_embedding: None,
            resolved_runtime: ResolvedFamilyRuntimeInput::resolve(
                Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            ),
        },
    )
    .expect("prepare-time compile from owned plan");
    assert_eq!(executor.dims.d_model, width);
    assert_eq!(executor.layers.len(), plan.layer_count());
}

pub(crate) fn check_split_qkv_storage(plan: QwenWholeDecoderPlan) {
    assert!(matches!(
        plan.layers[0].qkv_storage_mode(false),
        QkvStorageMode::Split
    ));
}

pub(crate) fn deterministic_prefill_hidden(d_model: usize, token_count: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(d_model * token_count);
    for token in 0..token_count {
        for dim in 0..d_model {
            let mixed = (token * 17 + dim * 31 + token * dim * 3) % 97;
            values.push((mixed as f32 - 48.0) / 97.0);
        }
    }
    values
}

impl Qwen3AsrLlmWholeDecoderGraphExecutor {
    pub(crate) fn reuse_for_test(&self) -> Option<&LlmReusableDecodeGraph> {
        self.reuse.as_ref()
    }
    pub(crate) fn clear_reuse_for_test(&mut self) {
        self.reuse = None;
    }
}

mod tests;
