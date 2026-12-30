use super::logits::Qwen3AsrLlmFusedLogitsHeadSpec;
use super::{
    DenseProjectionLayout, Qwen3AsrLlmLogitsHead, Qwen3AsrLlmTransformerError,
    Qwen3AsrLlmWholeDecoderGraphExecutor, QwenDecoderContract, QwenDecoderContractGeometry,
    QwenFamilyLlmLayerTensorNames,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphError, GgufTensorDataReader, ResolvedFamilyRuntimeInput,
};
use crate::models::mapped_token_embedding::{
    MappedTokenEmbeddingDeviceSpec, MappedTokenEmbeddingTable,
};
use crate::models::prepared_runtime_cache::{
    PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext,
};
use crate::models::system_memory_owner::SystemMemoryOwnerError;
use crate::models::tensor_binding::{
    TensorBindingDescriptor, TensorBindingDescriptorRequirement, render_shape,
};

/// Metadata-only declaration of a Qwen-shaped whole decoder.
///
/// The plan deliberately owns no tensor payload. It is safe to retain in a
/// host prepared-runtime cache: resident construction reuses the exact
/// [`GgufTensorDataReader`] that validated the plan and streams one tensor (or
/// the three mmap-backed Q/K/V byte ranges) directly into the already-declared
/// arena before moving to the next layer.
#[derive(Debug, Clone)]
pub(crate) struct QwenWholeDecoderPlan {
    pub(super) layers: Vec<QwenWholeDecoderLayerPlan>,
}

#[derive(Debug, Clone)]
pub(super) struct QwenWholeDecoderLayerPlan {
    pub(super) d_model: usize,
    pub(super) head_dim: usize,
    pub(super) attn_norm: VectorWeightPlan,
    pub(super) q: ProjectionWeightPlan,
    pub(super) k: ProjectionWeightPlan,
    pub(super) v: ProjectionWeightPlan,
    pub(super) q_bias: Option<VectorWeightPlan>,
    pub(super) k_bias: Option<VectorWeightPlan>,
    pub(super) v_bias: Option<VectorWeightPlan>,
    pub(super) output: ProjectionWeightPlan,
    pub(super) q_norm: Option<VectorWeightPlan>,
    pub(super) k_norm: Option<VectorWeightPlan>,
    pub(super) ffn_norm: VectorWeightPlan,
    pub(super) gate: ProjectionWeightPlan,
    pub(super) up: ProjectionWeightPlan,
    pub(super) down: ProjectionWeightPlan,
}

#[derive(Debug, Clone)]
pub(super) struct VectorWeightPlan {
    pub(super) tensor_name: String,
    pub(super) len: usize,
    pub(super) ggml_type: i32,
    pub(super) size_bytes: u64,
    pub(super) offset_bytes: u64,
}

#[derive(Debug, Clone)]
pub(super) struct ProjectionWeightPlan {
    pub(super) tensor_name: String,
    pub(super) input_width: usize,
    pub(super) output_width: usize,
    pub(super) storage_dims: [usize; 2],
    pub(super) ggml_type: i32,
    pub(super) size_bytes: u64,
    pub(super) offset_bytes: u64,
    pub(super) layout: DenseProjectionLayout,
}

/// Prepare-time compile input for every Qwen-shaped whole-decoder adapter.
///
/// The owned typed plan is built once at prepare (host-neutral metadata only).
/// This request is the sole backend materialize seam: FunASR-Nano and
/// MOSS-Transcribe-Diarize (and every other Qwen-shaped consumer) pass the same
/// prepared plan through here rather than re-deriving layer geometry at first
/// decode checkout.
pub(crate) struct QwenPreparedDecoderGraphCompileRequest<'a> {
    pub plan: &'a QwenWholeDecoderPlan,
    pub preflight: &'a crate::ggml_runtime::GgufRuntimeSourcePreflight,
    pub rms_norm_epsilon: f32,
    pub fused_logits_head: Option<Qwen3AsrLlmFusedLogitsHeadSpec<'a>>,
    pub token_embedding: Option<MappedTokenEmbeddingDeviceSpec<'a>>,
    pub resolved_runtime: ResolvedFamilyRuntimeInput,
}

fn quote_qwen_decoder_plan_names(
    layer_count: usize,
    mut names_for_layer: impl FnMut(usize) -> Result<QwenFamilyLlmLayerTensorNames, String>,
) -> Result<u64, String> {
    let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
    bytes.add_usize(
        layer_count
            .checked_mul(std::mem::size_of::<QwenWholeDecoderLayerPlan>())
            .ok_or_else(|| "qwen-family decoder-plan layer quote overflowed".to_string())?,
        "qwen-family whole-decoder layer plans",
    )?;
    for layer_index in 0..layer_count {
        let names = names_for_layer(layer_index)?;
        for name in [
            Some(names.attn_norm_name),
            Some(names.attn_q_name),
            Some(names.attn_k_name),
            Some(names.attn_v_name),
            Some(names.attn_output_name),
            names.q_norm_name,
            names.k_norm_name,
            names.q_bias_name,
            names.k_bias_name,
            names.v_bias_name,
            Some(names.ffn_norm_name),
            Some(names.ffn_gate_name),
            Some(names.ffn_up_name),
            Some(names.ffn_down_name),
        ]
        .into_iter()
        .flatten()
        {
            bytes.add_usize(name.len(), "qwen-family decoder-plan tensor name")?;
        }
    }
    Ok(bytes.finish())
}

/// Exact host-memory quote for the shared direct Qwen decoder constructor.
///
/// The construction topology is fixed by the shared Module: metadata plan,
/// logits head, token embedding, then the compiled graph. Family adapters pass
/// only the already-bound contract, so tensor names, dimensions, tied-head
/// policy, and layer count cannot drift from admission or materialization.
pub(crate) fn quoted_qwen_decoder_system_memory_bytes(
    reader: &GgufTensorDataReader,
    contract: &QwenDecoderContract,
    backend: GgmlCpuGraphBackend,
) -> Result<(u64, u64), String> {
    let geometry = contract.geometry();
    let tail = contract.tail();
    let graph_retained = Qwen3AsrLlmWholeDecoderGraphExecutor::quoted_retained_system_memory_bytes(
        geometry.n_layers,
    )?;
    let plan_transient = QwenWholeDecoderPlan::quoted_retained_system_memory_bytes(contract)?;
    let output_weight = tail.output_weight.unwrap_or(tail.token_embd);
    let (logits_peak, logits_retained) =
        Qwen3AsrLlmLogitsHead::quoted_system_memory_bytes_from_reader(
            reader,
            output_weight,
            geometry.d_model,
            geometry.vocab_size,
            backend,
        )?;
    let (embedding_peak, embedding_retained) =
        MappedTokenEmbeddingTable::quoted_system_memory_bytes_from_reader(
            reader,
            tail.token_embd,
            geometry.d_model,
            geometry.vocab_size,
        )?;

    let retained = graph_retained
        .checked_add(logits_retained)
        .and_then(|bytes| bytes.checked_add(embedding_retained))
        .ok_or_else(|| "qwen decoder retained quote overflowed".to_string())?;
    let logits_phase = plan_transient
        .checked_add(logits_peak)
        .ok_or_else(|| "qwen decoder logits construction quote overflowed".to_string())?;
    let embedding_phase = plan_transient
        .checked_add(logits_retained)
        .and_then(|bytes| bytes.checked_add(embedding_peak))
        .ok_or_else(|| "qwen decoder embedding construction quote overflowed".to_string())?;
    let graph_phase = plan_transient
        .checked_add(logits_retained)
        .and_then(|bytes| bytes.checked_add(embedding_retained))
        .and_then(|bytes| bytes.checked_add(graph_retained))
        .ok_or_else(|| "qwen decoder graph construction quote overflowed".to_string())?;
    Ok((logits_phase.max(embedding_phase).max(graph_phase), retained))
}

/// Add the retained host representation of a bound Qwen decoder to a prepared
/// runtime quote. This mirrors
/// [`super::tail::load_qwen_decoder_tail_from_contract`] without
/// materializing tensors and works for both tied and untied output heads.
pub(crate) fn add_qwen_decoder_prepared_runtime_quote(
    quote: &mut PreparedRuntimeQuoteBuilder,
    context: PreparedRuntimeQuoteContext<'_>,
    contract: &QwenDecoderContract,
) -> Result<(), SystemMemoryOwnerError> {
    let geometry = contract.geometry();
    let tail = contract.tail();
    let plan_bytes =
        QwenWholeDecoderPlan::quoted_retained_system_memory_bytes(contract).map_err(|reason| {
            SystemMemoryOwnerError::capacity_failure("prepared_runtime_quote", reason)
        })?;
    quote.add_structural_bytes(plan_bytes, "qwen decoder metadata plan")?;

    let embedding = context.tensor_index.get(tail.token_embd).ok_or_else(|| {
        SystemMemoryOwnerError::capacity_failure(
            "prepared_runtime_quote",
            format!("required tensor '{}' is missing", tail.token_embd),
        )
    })?;
    let canonical_dims = [geometry.d_model as u64, geometry.vocab_size as u64];
    if embedding.ggml_type == 0 || embedding.ggml_type == 1 || embedding.dims == canonical_dims {
        quote.add_owned_tensor_payload_metadata(context.tensor_index, tail.token_embd)?;
    } else {
        quote.add_tensor_f32(context.tensor_index, tail.token_embd)?;
    }

    quote.add_tensor_f32(context.tensor_index, tail.output_norm)?;
    let output_weight = tail.output_weight.unwrap_or(tail.token_embd);
    let output = context.tensor_index.get(output_weight).ok_or_else(|| {
        SystemMemoryOwnerError::capacity_failure(
            "prepared_runtime_quote",
            format!("required tensor '{output_weight}' is missing"),
        )
    })?;
    if super::logits::logits_head_ggml_enabled(context.backend) && output.dims == canonical_dims {
        quote.add_owned_tensor_payload_metadata(context.tensor_index, output_weight)?;
        quote.add_owned_elements::<usize>(
            u64::try_from(output.dims.len()).map_err(|_| {
                SystemMemoryOwnerError::capacity_failure(
                    "prepared_runtime_quote",
                    "qwen logits rank does not fit u64",
                )
            })?,
            "qwen logits raw dims",
        )?;
    } else {
        quote.add_tensor_f32(context.tensor_index, output_weight)?;
    }
    Ok(())
}

impl QwenWholeDecoderPlan {
    /// Count-only retained heap quote for any Qwen-shaped family decoder
    /// plan. The family supplies exactly the same tensor-name topology used by
    /// [`Self::for_qwen_family`], so planning and materialization cannot drift
    /// merely because two families prefix their GGUF tensor names differently.
    pub(crate) fn quoted_retained_system_memory_bytes(
        contract: &QwenDecoderContract,
    ) -> Result<u64, String> {
        let layer_count = contract.geometry().n_layers;
        quote_qwen_decoder_plan_names(layer_count, |layer_index| {
            contract
                .layer_projection(layer_index)
                .map(|(names, _)| names)
        })
    }

    /// Build a whole-decoder plan from a **bound** [`QwenDecoderContract`].
    ///
    /// Production callers must bind geometry+profile once and pass that value
    /// here — not reassemble geometry/options/names at the call site. Shape
    /// expectations come only from the contract's descriptor expansion. The pack
    /// supplies tensor bytes/types/offsets; it cannot invent a second geometry.
    /// Transposed `[out, in]` projections fail closed.
    pub(crate) fn for_qwen_family(
        reader: &GgufTensorDataReader,
        contract: &QwenDecoderContract,
    ) -> Result<Self, Qwen3AsrLlmTransformerError> {
        let geometry = contract.geometry();
        let mut layers = Vec::with_capacity(geometry.n_layers);
        for layer_index in 0..geometry.n_layers {
            let (names, descriptors) =
                contract.layer_projection(layer_index).map_err(|reason| {
                    Qwen3AsrLlmTransformerError::InvalidTensorShape {
                        tensor_name: "<decoder layer contract>".to_string(),
                        shape: format!("{geometry:?}"),
                        reason,
                    }
                })?;
            layers.push(plan_qwen_family_layer(
                reader,
                names,
                geometry,
                &descriptors,
            )?);
        }
        Ok(Self { layers })
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        use crate::models::system_memory_owner::SystemMemoryCapacity;

        let mut bytes = SystemMemoryCapacity::default();
        bytes.add_vec(&self.layers, "qwen whole-decoder layer plans")?;
        for layer in &self.layers {
            for vector in [
                Some(&layer.attn_norm),
                layer.q_bias.as_ref(),
                layer.k_bias.as_ref(),
                layer.v_bias.as_ref(),
                layer.q_norm.as_ref(),
                layer.k_norm.as_ref(),
                Some(&layer.ffn_norm),
            ]
            .into_iter()
            .flatten()
            {
                bytes.add_string(&vector.tensor_name, "qwen vector plan tensor name")?;
            }
            for projection in [
                &layer.q,
                &layer.k,
                &layer.v,
                &layer.output,
                &layer.gate,
                &layer.up,
                &layer.down,
            ] {
                bytes.add_string(&projection.tensor_name, "qwen projection plan tensor name")?;
            }
        }
        Ok(bytes.finish())
    }

    pub(super) fn validate_materialization_reader(
        &self,
        reader: &GgufTensorDataReader,
    ) -> Result<(), GgmlCpuGraphError> {
        for layer in &self.layers {
            for vector in [
                Some(&layer.attn_norm),
                layer.q_bias.as_ref(),
                layer.k_bias.as_ref(),
                layer.v_bias.as_ref(),
                layer.q_norm.as_ref(),
                layer.k_norm.as_ref(),
                Some(&layer.ffn_norm),
            ]
            .into_iter()
            .flatten()
            {
                let tensor = reader.tensor_index().get(&vector.tensor_name).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "planned qwen vector is missing from materialization source",
                    },
                )?;
                if tensor.dims.as_slice() != [vector.len as u64]
                    || tensor.ggml_type != vector.ggml_type
                    || tensor.size_bytes != vector.size_bytes
                    || tensor.offset_bytes != vector.offset_bytes
                {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "planned qwen vector metadata changed before materialization",
                    });
                }
            }
            for projection in [
                &layer.q,
                &layer.k,
                &layer.v,
                &layer.output,
                &layer.gate,
                &layer.up,
                &layer.down,
            ] {
                let tensor = reader.tensor_index().get(&projection.tensor_name).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "planned qwen projection is missing from materialization source",
                    },
                )?;
                let planned_dims = projection
                    .storage_dims
                    .map(|dimension| u64::try_from(dimension).unwrap_or(u64::MAX));
                if tensor.dims.as_slice() != planned_dims
                    || tensor.ggml_type != projection.ggml_type
                    || tensor.size_bytes != projection.size_bytes
                    || tensor.offset_bytes != projection.offset_bytes
                {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "planned qwen projection metadata changed before materialization",
                    });
                }
            }
        }
        Ok(())
    }
}

fn plan_qwen_family_layer(
    reader: &GgufTensorDataReader,
    names: QwenFamilyLlmLayerTensorNames,
    geometry: QwenDecoderContractGeometry,
    descriptors: &[TensorBindingDescriptor],
) -> Result<QwenWholeDecoderLayerPlan, Qwen3AsrLlmTransformerError> {
    let mut vectors = std::collections::HashMap::<String, VectorWeightPlan>::new();
    let mut projections = std::collections::HashMap::<String, ProjectionWeightPlan>::new();
    for descriptor in descriptors {
        match plan_weight_from_contract_descriptor(reader, descriptor)? {
            PlannedContractWeight::Vector(plan) => {
                vectors.insert(plan.tensor_name.clone(), plan);
            }
            PlannedContractWeight::Projection(plan) => {
                projections.insert(plan.tensor_name.clone(), plan);
            }
        }
    }

    let attn_norm = take_planned_vector(&mut vectors, &names.attn_norm_name)?;
    let q = take_planned_projection(&mut projections, &names.attn_q_name)?;
    let k = take_planned_projection(&mut projections, &names.attn_k_name)?;
    let v = take_planned_projection(&mut projections, &names.attn_v_name)?;
    let output = take_planned_projection(&mut projections, &names.attn_output_name)?;
    let ffn_norm = take_planned_vector(&mut vectors, &names.ffn_norm_name)?;
    let gate = take_planned_projection(&mut projections, &names.ffn_gate_name)?;
    let up = take_planned_projection(&mut projections, &names.ffn_up_name)?;
    let down = take_planned_projection(&mut projections, &names.ffn_down_name)?;

    let (q_bias, k_bias, v_bias) = if names.q_bias_name.is_some() {
        let q_bias_name = names.q_bias_name.as_deref().ok_or_else(|| {
            Qwen3AsrLlmTransformerError::InvalidTensorShape {
                tensor_name: "<q_bias>".to_string(),
                shape: "[]".to_string(),
                reason: "qwen decoder options.qkv_bias requires q_bias_name".to_string(),
            }
        })?;
        let k_bias_name = names.k_bias_name.as_deref().ok_or_else(|| {
            Qwen3AsrLlmTransformerError::InvalidTensorShape {
                tensor_name: "<k_bias>".to_string(),
                shape: "[]".to_string(),
                reason: "qwen decoder options.qkv_bias requires k_bias_name".to_string(),
            }
        })?;
        let v_bias_name = names.v_bias_name.as_deref().ok_or_else(|| {
            Qwen3AsrLlmTransformerError::InvalidTensorShape {
                tensor_name: "<v_bias>".to_string(),
                shape: "[]".to_string(),
                reason: "qwen decoder options.qkv_bias requires v_bias_name".to_string(),
            }
        })?;
        (
            Some(take_planned_vector(&mut vectors, q_bias_name)?),
            Some(take_planned_vector(&mut vectors, k_bias_name)?),
            Some(take_planned_vector(&mut vectors, v_bias_name)?),
        )
    } else {
        (None, None, None)
    };

    let (q_norm, k_norm) = if names.q_norm_name.is_some() {
        let q_norm_name = names.q_norm_name.as_deref().ok_or_else(|| {
            Qwen3AsrLlmTransformerError::InvalidTensorShape {
                tensor_name: "<q_norm>".to_string(),
                shape: "[]".to_string(),
                reason: "qwen decoder options.qk_norm requires q_norm_name".to_string(),
            }
        })?;
        let k_norm_name = names.k_norm_name.as_deref().ok_or_else(|| {
            Qwen3AsrLlmTransformerError::InvalidTensorShape {
                tensor_name: "<k_norm>".to_string(),
                shape: "[]".to_string(),
                reason: "qwen decoder options.qk_norm requires k_norm_name".to_string(),
            }
        })?;
        (
            Some(take_planned_vector(&mut vectors, q_norm_name)?),
            Some(take_planned_vector(&mut vectors, k_norm_name)?),
        )
    } else {
        (None, None)
    };

    if !vectors.is_empty() || !projections.is_empty() {
        let leftover: Vec<_> = vectors.keys().chain(projections.keys()).cloned().collect();
        return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: leftover.join(","),
            shape: "[]".to_string(),
            reason: "contract descriptors projected weights that the layer plan could not bind"
                .to_string(),
        });
    }

    Ok(QwenWholeDecoderLayerPlan {
        d_model: geometry.d_model,
        head_dim: geometry.head_dim,
        attn_norm,
        q,
        k,
        v,
        q_bias,
        k_bias,
        v_bias,
        output,
        q_norm,
        k_norm,
        ffn_norm,
        gate,
        up,
        down,
    })
}

fn take_planned_vector(
    vectors: &mut std::collections::HashMap<String, VectorWeightPlan>,
    name: &str,
) -> Result<VectorWeightPlan, Qwen3AsrLlmTransformerError> {
    vectors
        .remove(name)
        .ok_or_else(|| Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: name.to_string(),
            shape: "[]".to_string(),
            reason: "contract descriptor did not project a vector weight for this name".to_string(),
        })
}

fn take_planned_projection(
    projections: &mut std::collections::HashMap<String, ProjectionWeightPlan>,
    name: &str,
) -> Result<ProjectionWeightPlan, Qwen3AsrLlmTransformerError> {
    projections
        .remove(name)
        .ok_or_else(|| Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: name.to_string(),
            shape: "[]".to_string(),
            reason: "contract descriptor did not project a projection weight for this name"
                .to_string(),
        })
}

enum PlannedContractWeight {
    Vector(VectorWeightPlan),
    Projection(ProjectionWeightPlan),
}

/// Project one admission descriptor into a loader weight plan. Shape authority
/// is the descriptor requirement (same expansion admission validates against).
fn plan_weight_from_contract_descriptor(
    reader: &GgufTensorDataReader,
    descriptor: &TensorBindingDescriptor,
) -> Result<PlannedContractWeight, Qwen3AsrLlmTransformerError> {
    let tensor = required_tensor_metadata(reader, &descriptor.tensor_name)?;
    match &descriptor.requirement {
        TensorBindingDescriptorRequirement::VectorLen(expected_len) => {
            if tensor.dims.as_slice() != [*expected_len as u64] {
                return Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
                    tensor_name: descriptor.tensor_name.clone(),
                    shape: render_shape(&tensor.dims),
                    reason: format!(
                        "contract requires vector len {expected_len} ({})",
                        descriptor.reason
                    ),
                });
            }
            Ok(PlannedContractWeight::Vector(VectorWeightPlan {
                tensor_name: descriptor.tensor_name.clone(),
                len: *expected_len,
                ggml_type: tensor.ggml_type,
                size_bytes: tensor.size_bytes,
                offset_bytes: tensor.offset_bytes,
            }))
        }
        TensorBindingDescriptorRequirement::ExactDims(expected) if expected.len() == 2 => {
            let input_width = expected[0];
            let output_width = expected[1];
            let canonical = [input_width as u64, output_width as u64];
            let transposed = [output_width as u64, input_width as u64];
            if tensor.dims.as_slice() == canonical {
                Ok(PlannedContractWeight::Projection(
                    projection_plan_from_metadata(
                        descriptor.tensor_name.clone(),
                        tensor,
                        input_width,
                        output_width,
                        DenseProjectionLayout::OutputByInput,
                    )?,
                ))
            } else if tensor.dims.as_slice() == transposed {
                Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
                    tensor_name: descriptor.tensor_name.clone(),
                    shape: render_shape(&tensor.dims),
                    reason: format!(
                        "qwen-family projection weights must use the ggml [in, out] dim order \
                         (contract ExactDims {:?}); this pack stores them as [out, in], which \
                         indicates it was built by an older importer - re-pack from source with \
                         the current build ({})",
                        expected, descriptor.reason
                    ),
                })
            } else {
                Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
                    tensor_name: descriptor.tensor_name.clone(),
                    shape: render_shape(&tensor.dims),
                    reason: format!(
                        "contract ExactDims {:?} not matched ({})",
                        expected, descriptor.reason
                    ),
                })
            }
        }
        other => Err(Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: descriptor.tensor_name.clone(),
            shape: render_shape(&tensor.dims),
            reason: format!(
                "qwen decoder contract descriptor uses unsupported requirement {other:?}"
            ),
        }),
    }
}

pub(super) fn required_tensor_metadata<'a>(
    reader: &'a GgufTensorDataReader,
    tensor_name: &str,
) -> Result<&'a crate::GgufTensorMetadata, Qwen3AsrLlmTransformerError> {
    reader.tensor_index().get(tensor_name).ok_or_else(|| {
        Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.to_string(),
            shape: "[]".to_string(),
            reason: "tensor is missing from GGUF tensor index".to_string(),
        }
    })
}

fn projection_plan_from_metadata(
    tensor_name: String,
    tensor: &crate::GgufTensorMetadata,
    input_width: usize,
    output_width: usize,
    layout: DenseProjectionLayout,
) -> Result<ProjectionWeightPlan, Qwen3AsrLlmTransformerError> {
    let dim0 = usize::try_from(tensor.dims[0]).map_err(|_| {
        Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.clone(),
            shape: render_shape(&tensor.dims),
            reason: "dimension 0 does not fit usize".to_string(),
        }
    })?;
    let dim1 = usize::try_from(tensor.dims[1]).map_err(|_| {
        Qwen3AsrLlmTransformerError::InvalidTensorShape {
            tensor_name: tensor_name.clone(),
            shape: render_shape(&tensor.dims),
            reason: "dimension 1 does not fit usize".to_string(),
        }
    })?;
    Ok(ProjectionWeightPlan {
        tensor_name,
        input_width,
        output_width,
        storage_dims: [dim0, dim1],
        ggml_type: tensor.ggml_type,
        size_bytes: tensor.size_bytes,
        offset_bytes: tensor.offset_bytes,
        layout,
    })
}
