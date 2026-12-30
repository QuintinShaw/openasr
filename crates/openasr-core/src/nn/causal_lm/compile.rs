use super::config::qwen_llm_resolve_use_native_gqa_for_capability;
use super::logits::Qwen3AsrLlmFusedLogitsHeadSpec;
use super::plan::{
    ProjectionWeightPlan, QwenWholeDecoderLayerPlan, VectorWeightPlan, required_tensor_metadata,
};
use super::{
    CpuPrefill, DEFAULT_RMS_NORM_EPSILON, DenseProjectionLayout, LlmWeightHandle,
    QWEN3_LLM_WHOLE_DECODE_GRAPH_SIZE, QkvStorageMode, Qwen3AsrLlmDecodeDims,
    Qwen3AsrLlmFusedLogitsHeadHandles, Qwen3AsrLlmLayerWeightHandles, Qwen3AsrLlmTransformerError,
    Qwen3AsrLlmWholeDecoderGraphExecutor, QwenDeviceTokenEmbedding, QwenLayerLoraSlots,
    QwenPreparedDecoderGraphCompileRequest, QwenQkvExecutionMode, QwenQkvWeightHandles,
    QwenWholeDecoderPlan, qwen_decoder_graph_config, qwen_llm_graph_context_bytes,
    qwen_llm_uses_resident_kv_graph, resolve_qwen_family_production_kv_cache_policy,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner,
    GgmlDecodeReuseMode, GgmlFlashAttentionPrecision, GgmlStaticTensor, GgmlStaticTensorArena,
    GgufTensorDataReadError, GgufTensorDataReader, ResolvedFamilyRuntimeInput,
};
use crate::models::lora_adapter::{LoraSlot, ResolvedLoraAdapter, new_lora_slot_tensors};
use crate::models::mapped_token_embedding::MappedTokenEmbeddingDeviceSpec;
use crate::nn::decoder::LlmKvCacheSpec;

// Worst-case arena handles per layer: norms/biases (5), split QKV (3), four
// non-bindable projections, and seven two-tensor LoRA slots. Current Qwen3 ASR
// packs use materially fewer; this bound also covers Qwen2-shaped adapters.
const QWEN3_LLM_STATIC_TENSORS_PER_LAYER_MAX: usize = 26;

const QWEN3_LLM_STATIC_TENSOR_FIXED_MARGIN: usize = 16;

pub(super) fn qwen_llm_weight_arena_context_bytes(
    layer_count: usize,
) -> Result<usize, GgmlCpuGraphError> {
    let tensor_count = layer_count
        .checked_mul(QWEN3_LLM_STATIC_TENSORS_PER_LAYER_MAX)
        .and_then(|count| count.checked_add(QWEN3_LLM_STATIC_TENSOR_FIXED_MARGIN))
        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
            reason: "qwen decoder static tensor metadata count overflow",
        })?;
    let capacity =
        tensor_count
            .checked_next_power_of_two()
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "qwen decoder static tensor metadata capacity overflow",
            })?;
    Ok(GgmlCpuGraphConfig::metadata_context_bytes(capacity))
}

impl QwenWholeDecoderLayerPlan {
    fn dims(&self) -> Result<Qwen3AsrLlmDecodeDims, GgmlCpuGraphError> {
        if self.q.input_width != self.d_model
            || self.k.input_width != self.d_model
            || self.v.input_width != self.d_model
            || self.gate.input_width != self.d_model
            || self.up.input_width != self.d_model
            || self.k.output_width != self.v.output_width
            || !self.q.output_width.is_multiple_of(self.head_dim)
            || !self.k.output_width.is_multiple_of(self.head_dim)
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "qwen whole-decoder plan has inconsistent layer geometry",
            });
        }
        let q_heads = self.q.output_width / self.head_dim;
        let kv_heads = self.k.output_width / self.head_dim;
        if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "qwen whole-decoder plan has invalid q/kv head ratio",
            });
        }
        Ok(Qwen3AsrLlmDecodeDims {
            d_model: self.d_model,
            q_width: self.q.output_width,
            k_width: self.k.output_width,
            v_width: self.v.output_width,
            head_dim: self.head_dim,
            q_heads,
            kv_heads,
        })
    }

    pub(super) fn qkv_storage_mode(&self, force_split: bool) -> QkvStorageMode {
        if !force_split
            && self.q.layout == DenseProjectionLayout::OutputByInput
            && self.k.layout == DenseProjectionLayout::OutputByInput
            && self.v.layout == DenseProjectionLayout::OutputByInput
            && self.q.ggml_type == self.k.ggml_type
            && self.q.ggml_type == self.v.ggml_type
            && self.q.storage_dims[0] == self.k.storage_dims[0]
            && self.q.storage_dims[0] == self.v.storage_dims[0]
        {
            QkvStorageMode::Fused {
                ggml_type: self.q.ggml_type,
            }
        } else {
            QkvStorageMode::Split
        }
    }
}

fn new_projection_tensor_from_plan(
    arena: &GgmlStaticTensorArena,
    plan: &ProjectionWeightPlan,
    tensor_name: &'static str,
) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
    match plan.layout {
        DenseProjectionLayout::OutputByInput => arena.new_matmul_weight_2d_typed(
            plan.storage_dims[0],
            plan.storage_dims[1],
            plan.ggml_type,
            tensor_name,
        ),
        DenseProjectionLayout::InputByOutput => {
            arena.new_tensor_2d_f32(plan.input_width, plan.output_width, tensor_name)
        }
    }
}

fn bind_or_arena_llm_plan(
    arena: &GgmlStaticTensorArena,
    loaded: Option<&crate::ggml_runtime::GgmlLoadedWeightContext>,
    plan: &ProjectionWeightPlan,
    tensor_name: &'static str,
) -> Result<LlmWeightHandle, GgmlCpuGraphError> {
    if plan.layout == DenseProjectionLayout::OutputByInput {
        return loaded
            .and_then(|context| context.tensor(&plan.tensor_name))
            .map(LlmWeightHandle::Loaded)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "decode native 2D weight could not be bound zero-copy from the planned runtime source",
            });
    }
    Ok(LlmWeightHandle::Arena(new_projection_tensor_from_plan(
        arena,
        plan,
        tensor_name,
    )?))
}

fn allocate_decode_layer_from_plan(
    arena: &mut GgmlStaticTensorArena,
    loaded: Option<&crate::ggml_runtime::GgmlLoadedWeightContext>,
    plan: &QwenWholeDecoderLayerPlan,
    force_split_qkv: bool,
    qkv_execution_mode: QwenQkvExecutionMode,
) -> Result<(Qwen3AsrLlmLayerWeightHandles, Qwen3AsrLlmDecodeDims), GgmlCpuGraphError> {
    let dims = plan.dims()?;
    let has_qk_norm = plan.q_norm.is_some();
    if has_qk_norm != plan.k_norm.is_some() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "qwen whole-decoder plan has asymmetric q/k norm",
        });
    }
    let has_qkv_bias = plan.q_bias.is_some();
    if has_qkv_bias != plan.k_bias.is_some() || has_qkv_bias != plan.v_bias.is_some() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "qwen whole-decoder plan has asymmetric q/k/v bias",
        });
    }
    let attn_norm = arena.new_tensor_2d_f32(plan.d_model, 1, "qwen_llm_decode_attn_norm_weight")?;
    let q_norm = has_qk_norm
        .then(|| arena.new_tensor_2d_f32(plan.head_dim, 1, "qwen_llm_decode_q_norm_weight"))
        .transpose()?;
    let k_norm = has_qk_norm
        .then(|| arena.new_tensor_2d_f32(plan.head_dim, 1, "qwen_llm_decode_k_norm_weight"))
        .transpose()?;
    let q_bias = has_qkv_bias
        .then(|| arena.new_tensor_2d_f32(plan.q.output_width, 1, "qwen_llm_decode_q_bias"))
        .transpose()?;
    let k_bias = has_qkv_bias
        .then(|| arena.new_tensor_2d_f32(plan.k.output_width, 1, "qwen_llm_decode_k_bias"))
        .transpose()?;
    let v_bias = has_qkv_bias
        .then(|| arena.new_tensor_2d_f32(plan.v.output_width, 1, "qwen_llm_decode_v_bias"))
        .transpose()?;
    let ffn_norm = arena.new_tensor_2d_f32(plan.d_model, 1, "qwen_llm_decode_ffn_norm_weight")?;
    let qkv_storage_mode = match qkv_execution_mode {
        QwenQkvExecutionMode::FusedArena => plan.qkv_storage_mode(force_split_qkv),
        QwenQkvExecutionMode::SplitLoaded => QkvStorageMode::Split,
    };
    let qkv = match qkv_storage_mode {
        QkvStorageMode::Fused { ggml_type } => {
            let output_width = plan
                .q
                .output_width
                .checked_add(plan.k.output_width)
                .and_then(|width| width.checked_add(plan.v.output_width))
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "fused qkv projection width overflow",
                })?;
            QwenQkvWeightHandles::Fused(arena.new_matmul_weight_2d_typed(
                plan.d_model,
                output_width,
                ggml_type,
                "qwen_llm_decode_qkv_weight",
            )?)
        }
        QkvStorageMode::Split => {
            let bind = |arena: &GgmlStaticTensorArena,
                        plan: &ProjectionWeightPlan,
                        tensor_name: &'static str|
             -> Result<LlmWeightHandle, GgmlCpuGraphError> {
                match qkv_execution_mode {
                    QwenQkvExecutionMode::FusedArena => Ok(LlmWeightHandle::Arena(
                        new_projection_tensor_from_plan(arena, plan, tensor_name)?,
                    )),
                    QwenQkvExecutionMode::SplitLoaded => {
                        bind_or_arena_llm_plan(arena, loaded, plan, tensor_name)
                    }
                }
            };
            let q = bind(arena, &plan.q, "qwen_llm_decode_q_weight")?;
            let k = bind(arena, &plan.k, "qwen_llm_decode_k_weight")?;
            let v = bind(arena, &plan.v, "qwen_llm_decode_v_weight")?;
            if qkv_execution_mode == QwenQkvExecutionMode::SplitLoaded
                && let (LlmWeightHandle::Loaded(q), LlmWeightHandle::Loaded(v)) = (q, v)
                && let Some(qv) =
                    arena.try_fuse_adjacent_loaded_tensors_2d(q, v, "qwen_llm_decode_qv_weight")?
            {
                QwenQkvWeightHandles::FusedQvSplitK { qv, k }
            } else {
                QwenQkvWeightHandles::Split { q, k, v }
            }
        }
    };
    Ok((
        Qwen3AsrLlmLayerWeightHandles {
            attn_norm_weight: attn_norm,
            qkv,
            q_bias,
            k_bias,
            v_bias,
            output_weight: bind_or_arena_llm_plan(
                arena,
                loaded,
                &plan.output,
                "qwen_llm_decode_output_weight",
            )?,
            q_norm_weight: q_norm,
            k_norm_weight: k_norm,
            ffn_norm_weight: ffn_norm,
            gate_weight: bind_or_arena_llm_plan(
                arena,
                loaded,
                &plan.gate,
                "qwen_llm_decode_gate_weight",
            )?,
            up_weight: bind_or_arena_llm_plan(
                arena,
                loaded,
                &plan.up,
                "qwen_llm_decode_up_weight",
            )?,
            down_weight: bind_or_arena_llm_plan(
                arena,
                loaded,
                &plan.down,
                "qwen_llm_decode_down_weight",
            )?,
            lora: QwenLayerLoraSlots::default(),
        },
        dims,
    ))
}

fn upload_vector_from_plan(
    reader: &GgufTensorDataReader,
    arena: &mut GgmlStaticTensorArena,
    handle: GgmlStaticTensor,
    plan: &VectorWeightPlan,
    upload_name: &'static str,
) -> Result<usize, GgmlCpuGraphError> {
    let expected_shape = [plan.len as u64];
    let values = reader
        .host_tensor_f32_copy_dequantized_by_name(&plan.tensor_name, &expected_shape)
        .map_err(map_tensor_read_error_to_graph)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "qwen vector weight contains non-finite values",
        });
    }
    // The plan records the pack type so a same-name/same-shape source drift
    // cannot silently swap representations between validation and upload.
    let actual_type = required_tensor_metadata(reader, &plan.tensor_name)
        .map_err(map_transformer_error_to_graph)?
        .ggml_type;
    if actual_type != plan.ggml_type {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "qwen vector weight type changed after planning",
        });
    }
    let staging_bytes = values.capacity().saturating_mul(std::mem::size_of::<f32>());
    arena.set_f32_slice(handle, &values, upload_name)?;
    Ok(staging_bytes)
}

fn checked_projection_payload<'a>(
    reader: &'a GgufTensorDataReader,
    plan: &ProjectionWeightPlan,
) -> Result<crate::ggml_runtime::GgufWeightTensorPayload<'a>, GgmlCpuGraphError> {
    let payload = reader
        .weight_tensor_payload_by_name(&plan.tensor_name)
        .map_err(map_tensor_read_error_to_graph)?;
    if payload.dims.as_slice() != plan.storage_dims
        || payload.element_type.ggml_type() != plan.ggml_type
    {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "qwen projection payload disagrees with metadata plan",
        });
    }
    Ok(payload)
}

fn upload_projection_from_plan(
    reader: &GgufTensorDataReader,
    arena: &mut GgmlStaticTensorArena,
    handle: GgmlStaticTensor,
    plan: &ProjectionWeightPlan,
    upload_name: &'static str,
) -> Result<usize, GgmlCpuGraphError> {
    match plan.layout {
        DenseProjectionLayout::OutputByInput => {
            let payload = checked_projection_payload(reader, plan)?;
            arena.set_bytes_slice(handle, payload.bytes, upload_name)?;
            Ok(0)
        }
        DenseProjectionLayout::InputByOutput => {
            let expected_shape = [plan.storage_dims[0] as u64, plan.storage_dims[1] as u64];
            let values = reader
                .host_tensor_f32_copy_dequantized_by_name(&plan.tensor_name, &expected_shape)
                .map_err(map_tensor_read_error_to_graph)?;
            let transposed = projection_values_for_ggml(
                plan.input_width,
                plan.output_width,
                &values,
                plan.layout,
            )?;
            let staging_bytes = values
                .capacity()
                .saturating_add(transposed.capacity())
                .saturating_mul(std::mem::size_of::<f32>());
            arena.set_f32_slice(handle, &transposed, upload_name)?;
            Ok(staging_bytes)
        }
    }
}

fn upload_fused_qkv_from_plan(
    reader: &GgufTensorDataReader,
    arena: &mut GgmlStaticTensorArena,
    handle: GgmlStaticTensor,
    plan: &QwenWholeDecoderLayerPlan,
) -> Result<(), GgmlCpuGraphError> {
    let mut offset = 0usize;
    for projection in [&plan.q, &plan.k, &plan.v] {
        let payload = checked_projection_payload(reader, projection)?;
        arena.set_bytes_slice_with_offset(
            handle,
            offset,
            payload.bytes,
            "qwen_llm_decode_qkv_weight",
        )?;
        offset = offset.checked_add(payload.bytes.len()).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "fused qkv upload byte offset overflow",
            },
        )?;
    }
    Ok(())
}

fn upload_decode_layer_from_plan(
    reader: &GgufTensorDataReader,
    arena: &mut GgmlStaticTensorArena,
    handles: &Qwen3AsrLlmLayerWeightHandles,
    plan: &QwenWholeDecoderLayerPlan,
) -> Result<usize, GgmlCpuGraphError> {
    let mut peak_staging_bytes = 0usize;
    peak_staging_bytes = peak_staging_bytes.max(upload_vector_from_plan(
        reader,
        arena,
        handles.attn_norm_weight,
        &plan.attn_norm,
        "qwen_llm_decode_attn_norm_weight",
    )?);
    for (handle, vector, name) in [
        (
            handles.q_norm_weight,
            plan.q_norm.as_ref(),
            "qwen_llm_decode_q_norm_weight",
        ),
        (
            handles.k_norm_weight,
            plan.k_norm.as_ref(),
            "qwen_llm_decode_k_norm_weight",
        ),
        (
            handles.q_bias,
            plan.q_bias.as_ref(),
            "qwen_llm_decode_q_bias",
        ),
        (
            handles.k_bias,
            plan.k_bias.as_ref(),
            "qwen_llm_decode_k_bias",
        ),
        (
            handles.v_bias,
            plan.v_bias.as_ref(),
            "qwen_llm_decode_v_bias",
        ),
    ] {
        match (handle, vector) {
            (Some(handle), Some(vector)) => {
                peak_staging_bytes = peak_staging_bytes.max(upload_vector_from_plan(
                    reader, arena, handle, vector, name,
                )?);
            }
            (None, None) => {}
            _ => {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "qwen vector resident handle disagrees with metadata plan",
                });
            }
        }
    }
    peak_staging_bytes = peak_staging_bytes.max(upload_vector_from_plan(
        reader,
        arena,
        handles.ffn_norm_weight,
        &plan.ffn_norm,
        "qwen_llm_decode_ffn_norm_weight",
    )?);
    match handles.qkv {
        QwenQkvWeightHandles::Fused(handle) => {
            upload_fused_qkv_from_plan(reader, arena, handle, plan)?;
        }
        QwenQkvWeightHandles::FusedQvSplitK { k, .. } => {
            if let Some(handle) = k.arena_handle() {
                peak_staging_bytes = peak_staging_bytes.max(upload_projection_from_plan(
                    reader,
                    arena,
                    handle,
                    &plan.k,
                    "qwen_llm_decode_k_weight",
                )?);
            }
        }
        QwenQkvWeightHandles::Split { q, k, v } => {
            for (handle, projection, name) in [
                (q.arena_handle(), &plan.q, "qwen_llm_decode_q_weight"),
                (k.arena_handle(), &plan.k, "qwen_llm_decode_k_weight"),
                (v.arena_handle(), &plan.v, "qwen_llm_decode_v_weight"),
            ] {
                if let Some(handle) = handle {
                    peak_staging_bytes = peak_staging_bytes.max(upload_projection_from_plan(
                        reader, arena, handle, projection, name,
                    )?);
                }
            }
        }
    }
    for (handle, projection, name) in [
        (
            handles.output_weight.arena_handle(),
            &plan.output,
            "qwen_llm_decode_output_weight",
        ),
        (
            handles.gate_weight.arena_handle(),
            &plan.gate,
            "qwen_llm_decode_gate_weight",
        ),
        (
            handles.up_weight.arena_handle(),
            &plan.up,
            "qwen_llm_decode_up_weight",
        ),
        (
            handles.down_weight.arena_handle(),
            &plan.down,
            "qwen_llm_decode_down_weight",
        ),
    ] {
        if let Some(handle) = handle {
            peak_staging_bytes = peak_staging_bytes.max(upload_projection_from_plan(
                reader, arena, handle, projection, name,
            )?);
        }
    }
    Ok(peak_staging_bytes)
}

fn map_tensor_read_error_to_graph(error: GgufTensorDataReadError) -> GgmlCpuGraphError {
    let _ = error;
    GgmlCpuGraphError::UnsupportedInputs {
        reason: "qwen whole-decoder planned tensor materialization failed",
    }
}

fn map_transformer_error_to_graph(_error: Qwen3AsrLlmTransformerError) -> GgmlCpuGraphError {
    GgmlCpuGraphError::UnsupportedInputs {
        reason: "qwen whole-decoder tensor metadata changed after planning",
    }
}

/// Allocate LoRA A/B slots for one layer into the arena. Payloads remain owned
/// by the adapter and are uploaded by reference only after every arena tensor
/// has been declared; construction never clones all layer payloads into a
/// second pending-upload collection.
///
/// This must run during Pass 1 (before any upload), because allocating tensors
/// after the first upload freezes the backend buffer.
///
/// Target names come from the caller (the loaded projection's own recorded
/// pack names), not a family-fixed scheme -- the same "callers own their
/// family's tensor-naming scheme" rule `allocate_decode_layer_tensors` follows
/// for the zero-copy re-bind names above. `llm_layer_tensor_names(layer_index)`
/// only matches qwen3-asr's own `blk.N.*` on-disk names; a differently-prefixed
/// family's pack (e.g. firered-llm's `llm.blk.N.*`) would silently look up the
/// wrong LoRA target and drop the adapter for that tensor.
#[allow(clippy::too_many_arguments)]
pub(super) fn allocate_layer_lora_slots(
    arena: &GgmlStaticTensorArena,
    adapter: Option<&ResolvedLoraAdapter>,
    attn_q_name: &str,
    attn_k_name: &str,
    attn_v_name: &str,
    attn_output_name: &str,
    ffn_gate_name: &str,
    ffn_up_name: &str,
    ffn_down_name: &str,
) -> Result<QwenLayerLoraSlots, GgmlCpuGraphError> {
    let Some(adapter) = adapter else {
        return Ok(QwenLayerLoraSlots::default());
    };
    let mut slots = QwenLayerLoraSlots::default();
    // Allocate one LoRA slot for `target_name`, pushing the upload payload.
    let maybe_slot = |target_name: &str| -> Result<Option<LoraSlot>, GgmlCpuGraphError> {
        let Some(target) = adapter.target(target_name) else {
            return Ok(None);
        };
        let slot = new_lora_slot_tensors(arena, target, "qwen_lora_a", "qwen_lora_b")?;
        Ok(Some(slot))
    };
    slots.attn_q = maybe_slot(attn_q_name)?;
    slots.attn_k = maybe_slot(attn_k_name)?;
    slots.attn_v = maybe_slot(attn_v_name)?;
    slots.attn_output = maybe_slot(attn_output_name)?;
    slots.ffn_gate = maybe_slot(ffn_gate_name)?;
    slots.ffn_up = maybe_slot(ffn_up_name)?;
    slots.ffn_down = maybe_slot(ffn_down_name)?;
    Ok(slots)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn upload_layer_lora_slots(
    arena: &mut GgmlStaticTensorArena,
    adapter: Option<&ResolvedLoraAdapter>,
    slots: &QwenLayerLoraSlots,
    attn_q_name: &str,
    attn_k_name: &str,
    attn_v_name: &str,
    attn_output_name: &str,
    ffn_gate_name: &str,
    ffn_up_name: &str,
    ffn_down_name: &str,
) -> Result<(), GgmlCpuGraphError> {
    let Some(adapter) = adapter else {
        return Ok(());
    };
    for (slot, target_name) in [
        (slots.attn_q, attn_q_name),
        (slots.attn_k, attn_k_name),
        (slots.attn_v, attn_v_name),
        (slots.attn_output, attn_output_name),
        (slots.ffn_gate, ffn_gate_name),
        (slots.ffn_up, ffn_up_name),
        (slots.ffn_down, ffn_down_name),
    ] {
        let Some(slot) = slot else { continue };
        let target = adapter
            .target(target_name)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "allocated qwen LoRA slot lost its adapter target",
            })?;
        arena.set_f32_slice(slot.a, &target.a_values, "qwen_lora_a")?;
        arena.set_f32_slice(slot.b_scaled, &target.b_scaled_values, "qwen_lora_b")?;
    }
    Ok(())
}

pub(super) fn allocate_fused_logits_head_tensors(
    arena: &mut GgmlStaticTensorArena,
    loaded: Option<&crate::ggml_runtime::GgmlLoadedWeightContext>,
    dims: Qwen3AsrLlmDecodeDims,
    spec: &Qwen3AsrLlmFusedLogitsHeadSpec<'_>,
) -> Result<Qwen3AsrLlmFusedLogitsHeadHandles, GgmlCpuGraphError> {
    if spec.d_model != dims.d_model {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "fused logits head hidden width mismatch",
        });
    }
    if spec.output_norm_weight.len() != dims.d_model {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "fused logits head norm width mismatch",
        });
    }
    if spec.output_weight_dims != [dims.d_model, spec.vocab_size] {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "fused logits head requires direct [hidden, vocab] output weight",
        });
    }
    if !spec.rms_norm_epsilon.is_finite() || spec.rms_norm_epsilon <= 0.0 {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "fused logits head rms norm epsilon must be finite and positive",
        });
    }

    let output_norm_weight =
        arena.new_tensor_1d_f32(dims.d_model, "qwen_llm_fused_output_norm_weight")?;
    let output_weight =
        match loaded.and_then(|context| context.tensor(spec.output_weight_tensor_name)) {
            Some(tensor) => LlmWeightHandle::Loaded(tensor),
            None => LlmWeightHandle::Arena(arena.new_tensor_2d_typed(
                spec.output_weight_dims[0],
                spec.output_weight_dims[1],
                spec.output_weight_ggml_type,
                "qwen_llm_fused_output_weight",
            )?),
        };

    Ok(Qwen3AsrLlmFusedLogitsHeadHandles {
        vocab_size: spec.vocab_size,
        rms_norm_epsilon: spec.rms_norm_epsilon,
        output_norm_weight,
        output_weight,
    })
}

pub(super) fn upload_fused_logits_head_weights(
    arena: &mut GgmlStaticTensorArena,
    handles: &Qwen3AsrLlmFusedLogitsHeadHandles,
    spec: &Qwen3AsrLlmFusedLogitsHeadSpec<'_>,
) -> Result<(), GgmlCpuGraphError> {
    arena.set_f32_slice(
        handles.output_norm_weight,
        spec.output_norm_weight,
        "qwen_llm_fused_output_norm_weight",
    )?;
    if let Some(output_weight) = handles.output_weight.arena_handle() {
        arena.set_bytes_slice(
            output_weight,
            spec.output_weight_bytes,
            "qwen_llm_fused_output_weight",
        )?;
    }
    Ok(())
}

/// Compile a prepared [`QwenWholeDecoderPlan`] into a monomorphic whole-decoder
/// graph executor.
///
/// **Structural adoption (not performance-promoted):** every Qwen-shaped
/// production caller builds through this seam so assembly cannot fork. That is
/// a code-structure choice. Cold/warm/RSS/VRAM non-regression vs the pre-seam
/// path has **not** been proven on this branch; do not treat this as a
/// Completed Prepared Graph Plan promotion under ARCHITECTURE-DEEPENING-PLAN.
/// Callers must supply a plan that already passed prepare-time validation;
/// this function never walks family metadata or tensor-name tables.
pub(crate) fn compile_qwen_whole_decoder_graph_from_prepared_plan(
    request: QwenPreparedDecoderGraphCompileRequest<'_>,
) -> Result<Qwen3AsrLlmWholeDecoderGraphExecutor, GgmlCpuGraphError> {
    let graph_config = qwen_decoder_graph_config(request.resolved_runtime.backend());
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_config(request, graph_config)
}

/// Typed Exact-provider variant for Qwen-shaped families that have completed
/// their own CUDA/Vulkan native-GQA parity gate. The capability is resolved on
/// the submitting thread and carried into the owner; worker threads never
/// infer a provider from a coarse `Gpu` backend or a backend name.
pub(crate) fn compile_qwen_whole_decoder_graph_from_prepared_plan_with_native_gqa(
    request: QwenPreparedDecoderGraphCompileRequest<'_>,
) -> Result<Qwen3AsrLlmWholeDecoderGraphExecutor, GgmlCpuGraphError> {
    let graph_config = qwen_decoder_graph_config(request.resolved_runtime.backend());
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa(
        request,
        graph_config,
    )
}

/// Compile a prepared Qwen-shaped decoder with a family-owned, already
/// resolved graph configuration. This is intentionally narrower than a
/// second materializer: tensor assembly remains centralized here, while a
/// Hybrid family such as MOSS may freeze its per-stage scheduler decision
/// without the generic Qwen policy re-applying placement defaults.
pub(crate) fn compile_qwen_whole_decoder_graph_from_prepared_plan_with_config(
    request: QwenPreparedDecoderGraphCompileRequest<'_>,
    graph_config: GgmlCpuGraphConfig,
) -> Result<Qwen3AsrLlmWholeDecoderGraphExecutor, GgmlCpuGraphError> {
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa(
        request,
        graph_config,
    )
}

/// Family-owned graph-config variant for a typed native-GQA capability that
/// was frozen on the submitting thread. This keeps placement/thread policy in
/// the family while centralizing Qwen tensor assembly and provider gating.
pub(crate) fn compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa(
    request: QwenPreparedDecoderGraphCompileRequest<'_>,
    graph_config: GgmlCpuGraphConfig,
) -> Result<Qwen3AsrLlmWholeDecoderGraphExecutor, GgmlCpuGraphError> {
    if graph_config.backend != request.resolved_runtime.backend() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "prepared decoder graph config backend does not match resolved runtime",
        });
    }
    Qwen3AsrLlmWholeDecoderGraphExecutor::new_from_plan_with_adapter_and_native_gqa(
        request.plan,
        request.rms_norm_epsilon,
        request.fused_logits_head,
        request.token_embedding,
        None,
        request.preflight,
        graph_config,
        request.resolved_runtime,
        if graph_config.backend == GgmlCpuGraphBackend::Cpu
            && qwen_llm_uses_resident_kv_graph(request.resolved_runtime)
            && super::audio_decoder::cpu_split_weights(
                true,
                request
                    .preflight
                    .tensor_index
                    .tensors()
                    .iter()
                    .map(|t| t.ggml_type),
            )
        {
            QwenQkvExecutionMode::SplitLoaded
        } else {
            QwenQkvExecutionMode::FusedArena
        },
    )
}

impl Qwen3AsrLlmWholeDecoderGraphExecutor {
    // Used by aggregate candidate memory quotes.
    pub(crate) fn quoted_retained_system_memory_bytes(layer_count: usize) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_usize(
            layer_count
                .checked_mul(std::mem::size_of::<Qwen3AsrLlmLayerWeightHandles>())
                .ok_or_else(|| "qwen decoder layer-handle quote overflowed".to_string())?,
            "qwen resident decoder layer handles",
        )?;
        Ok(bytes.finish())
    }

    // Reconciled by aggregate candidate owners.
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_vec(&self.layers, "qwen resident decoder layer handles")?;
        Ok(bytes.finish())
    }

    pub(crate) fn graph_lane(&self) -> (GgmlCpuGraphBackend, bool) {
        (self.runner.backend_kind(), self.runner.uses_scheduler())
    }

    pub(crate) fn loaded_weights(&self) -> Option<&crate::ggml_runtime::GgmlLoadedWeightContext> {
        self.loaded.as_ref()
    }

    pub(crate) fn loaded_weight_binding_identity(
        &self,
    ) -> Option<crate::ggml_runtime::GgmlLoadedWeightBindingIdentity> {
        self.loaded
            .as_ref()
            .map(|loaded| self.runner.loaded_weight_binding_identity(loaded))
    }

    pub(crate) fn uses_native_gqa(&self) -> bool {
        self.use_native_gqa
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_from_plan_with_preflight_and_lora_for_qwen(
        plan: &QwenWholeDecoderPlan,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        fused_logits_head: Option<Qwen3AsrLlmFusedLogitsHeadSpec<'_>>,
        token_embedding: Option<MappedTokenEmbeddingDeviceSpec<'_>>,
        adapter: Option<&ResolvedLoraAdapter>,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        qkv_execution_mode: QwenQkvExecutionMode,
    ) -> Result<Self, GgmlCpuGraphError> {
        Self::new_from_plan_with_adapter_and_native_gqa(
            plan,
            DEFAULT_RMS_NORM_EPSILON,
            fused_logits_head,
            token_embedding,
            adapter,
            preflight,
            qwen_decoder_graph_config(resolved_runtime.backend()),
            resolved_runtime,
            qkv_execution_mode,
        )
    }

    pub(crate) fn new_from_plan_with_preflight(
        plan: &QwenWholeDecoderPlan,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, GgmlCpuGraphError> {
        compile_qwen_whole_decoder_graph_from_prepared_plan(
            QwenPreparedDecoderGraphCompileRequest {
                plan,
                preflight,
                rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
                fused_logits_head: None,
                token_embedding: None,
                resolved_runtime,
            },
        )
    }

    pub(crate) fn new_from_plan_with_preflight_and_token_embedding(
        plan: &QwenWholeDecoderPlan,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        token_embedding: MappedTokenEmbeddingDeviceSpec<'_>,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, GgmlCpuGraphError> {
        compile_qwen_whole_decoder_graph_from_prepared_plan(
            QwenPreparedDecoderGraphCompileRequest {
                plan,
                preflight,
                rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
                fused_logits_head: None,
                token_embedding: Some(token_embedding),
                resolved_runtime,
            },
        )
    }

    pub(crate) fn new_from_plan_with_preflight_and_token_embedding_for_qwen(
        plan: &QwenWholeDecoderPlan,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        token_embedding: MappedTokenEmbeddingDeviceSpec<'_>,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        qkv_execution_mode: QwenQkvExecutionMode,
    ) -> Result<Self, GgmlCpuGraphError> {
        Self::new_from_plan_with_adapter_and_native_gqa(
            plan,
            DEFAULT_RMS_NORM_EPSILON,
            None,
            Some(token_embedding),
            None,
            preflight,
            qwen_decoder_graph_config(resolved_runtime.backend()),
            resolved_runtime,
            qkv_execution_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_from_plan_with_adapter_and_native_gqa(
        plan: &QwenWholeDecoderPlan,
        rms_norm_epsilon: f32,
        fused_logits_head: Option<Qwen3AsrLlmFusedLogitsHeadSpec<'_>>,
        token_embedding: Option<MappedTokenEmbeddingDeviceSpec<'_>>,
        adapter: Option<&ResolvedLoraAdapter>,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        graph_config: GgmlCpuGraphConfig,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        qkv_execution_mode: QwenQkvExecutionMode,
    ) -> Result<Self, GgmlCpuGraphError> {
        if plan.layers.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder plan requires at least one layer",
            });
        }
        if !rms_norm_epsilon.is_finite() || rms_norm_epsilon <= 0.0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder rms norm epsilon must be finite and positive",
            });
        }
        let reader = crate::ggml_runtime::build_runtime_tensor_reader_from_preflight(preflight)
            .map_err(|error| GgmlCpuGraphError::LoadedWeightContextFailed {
                reason: error.to_string(),
            })?;
        plan.validate_materialization_reader(&reader)?;
        let mut config = graph_config;
        config.graph_size = QWEN3_LLM_WHOLE_DECODE_GRAPH_SIZE;
        config.context_bytes = qwen_llm_graph_context_bytes();
        let use_native_gqa = qwen_llm_resolve_use_native_gqa_for_capability(
            resolved_runtime.native_gqa_capability(),
        );
        let runner = GgmlCpuGraphRunner::new(config)?;
        let loaded = Some(runner.load_gguf_weight_context_from_preflight(preflight)?);
        let mut arena = runner
            .start_static_tensor_arena(qwen_llm_weight_arena_context_bytes(plan.layers.len())?)?;
        let mut layers = Vec::with_capacity(plan.layers.len());
        let mut dims = None;

        // Declaration pass. No payload is read and no backend buffer is
        // allocated until every base, LoRA and fused-head tensor exists.
        for layer_plan in &plan.layers {
            let layer_lora = allocate_layer_lora_slots(
                &arena,
                adapter,
                &layer_plan.q.tensor_name,
                &layer_plan.k.tensor_name,
                &layer_plan.v.tensor_name,
                &layer_plan.output.tensor_name,
                &layer_plan.gate.tensor_name,
                &layer_plan.up.tensor_name,
                &layer_plan.down.tensor_name,
            )?;
            let force_split_qkv = layer_lora.attn_q.is_some()
                || layer_lora.attn_k.is_some()
                || layer_lora.attn_v.is_some();
            let (mut handles, layer_dims) = allocate_decode_layer_from_plan(
                &mut arena,
                loaded.as_ref(),
                layer_plan,
                force_split_qkv,
                qkv_execution_mode,
            )?;
            handles.lora = layer_lora;
            match dims {
                None => dims = Some(layer_dims),
                Some(existing) if existing != layer_dims => {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder plan layers have inconsistent dimensions",
                    });
                }
                Some(_) => {}
            }
            layers.push(handles);
        }
        let dims = dims.expect("non-empty whole-decoder plan sets dimensions");
        let fused_logits_head = fused_logits_head
            .filter(|spec| {
                resolved_runtime.reuse_mode() == GgmlDecodeReuseMode::ReusableGraph
                    || (spec.can_bind_token_embedding
                        && token_embedding.as_ref().is_some_and(|embedding| {
                            embedding.tensor_name == spec.output_weight_tensor_name
                        }))
            })
            .map(|spec| {
                let handles =
                    allocate_fused_logits_head_tensors(&mut arena, loaded.as_ref(), dims, &spec)?;
                upload_fused_logits_head_weights(&mut arena, &handles, &spec)?;
                Ok::<_, GgmlCpuGraphError>(handles)
            })
            .transpose()?;
        let device_token_embedding = token_embedding
            .map(|spec| {
                if spec.d_model != dims.d_model {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "device token embedding width does not match decoder d_model",
                    });
                }
                let metadata = reader.tensor_index().get(spec.tensor_name).ok_or_else(|| {
                    GgmlCpuGraphError::LoadedWeightContextFailed {
                        reason: format!(
                            "device token embedding tensor '{}' is missing",
                            spec.tensor_name
                        ),
                    }
                })?;
                if metadata.dims != [spec.d_model as u64, spec.vocab_size as u64] {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "device token embedding must use canonical [d_model, vocab] layout",
                    });
                }
                let tensor = loaded
                    .as_ref()
                    .and_then(|context| context.tensor(spec.tensor_name))
                    .ok_or_else(|| GgmlCpuGraphError::LoadedWeightContextFailed {
                        reason: format!(
                            "device token embedding tensor '{}' was not bound",
                            spec.tensor_name
                        ),
                    })?;
                Ok(QwenDeviceTokenEmbedding {
                    tensor,
                    vocab_size: spec.vocab_size,
                })
            })
            .transpose()?;

        // Materialization pass. Direct projections are borrowed from the mmap
        // and uploaded without a host copy. Fallback projections and vectors
        // are loaded one at a time and dropped before advancing to the next
        // tensor/layer. LoRA values remain owned by `adapter` and are likewise
        // uploaded by reference, never cloned into a pending list.
        let mut materialization_peak_staging_bytes = 0usize;
        for (layer_plan, handles) in plan.layers.iter().zip(&layers) {
            materialization_peak_staging_bytes = materialization_peak_staging_bytes.max(
                upload_decode_layer_from_plan(&reader, &mut arena, handles, layer_plan)?,
            );
            upload_layer_lora_slots(
                &mut arena,
                adapter,
                &handles.lora,
                &layer_plan.q.tensor_name,
                &layer_plan.k.tensor_name,
                &layer_plan.v.tensor_name,
                &layer_plan.output.tensor_name,
                &layer_plan.gate.tensor_name,
                &layer_plan.up.tensor_name,
                &layer_plan.down.tensor_name,
            )?;
        }
        let mut executor = Self {
            reuse: None,
            device_token_embedding,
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
            #[cfg(test)]
            test_native_output_enabled: false,
            #[cfg(test)]
            materialization_peak_staging_bytes,
        };
        let policy = resolve_qwen_family_production_kv_cache_policy(
            executor.runner.backend_kind(),
            executor.dims.head_dim,
        );
        executor.set_kv_cache_policy(policy)?;
        Ok(executor)
    }
}

pub(super) fn projection_values_for_ggml(
    input_width: usize,
    output_width: usize,
    values: &[f32],
    layout: DenseProjectionLayout,
) -> Result<Vec<f32>, GgmlCpuGraphError> {
    match layout {
        DenseProjectionLayout::OutputByInput => Ok(values.to_vec()),
        DenseProjectionLayout::InputByOutput => {
            let mut transposed = vec![0.0_f32; values.len()];
            for input_idx in 0..input_width {
                let src_start = input_idx.checked_mul(output_width).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "dense projection transpose overflow",
                    },
                )?;
                for output_idx in 0..output_width {
                    let dst_idx = output_idx
                        .checked_mul(input_width)
                        .and_then(|base| base.checked_add(input_idx))
                        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                            reason: "dense projection transpose overflow",
                        })?;
                    transposed[dst_idx] = values[src_start + output_idx];
                }
            }
            Ok(transposed)
        }
    }
}
