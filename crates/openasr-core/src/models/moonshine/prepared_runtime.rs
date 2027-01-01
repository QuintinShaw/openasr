use crate::ggml_runtime::GgufRuntimeSourcePreflight;
use crate::models::native_execution_services::session::LoadedModel;
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};

use super::runtime_contract::MoonshineExecutionMetadata;
use super::tokenizer::MoonshineTokenizer;
use super::weights::{MoonshineDecoderLayerWeights, MoonshineEncoderLayerWeights};

impl HostNeutralPreparedRuntime for LoadedModel<MoonshineTokenizer> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(id);
        quote.add_owned_bytes(
            Self::binding_bytes(context.metadata, context.tensor_index, id)
                .map_err(|e| SystemMemoryOwnerError::capacity_failure("model binding", e))?,
            "model binding",
        )?;
        quote.add_tokenizer_metadata(context.metadata, false)?;
        quote.finish()
    }
}

impl SystemMemoryMaterialization for LoadedModel<MoonshineTokenizer> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let source = &self.preflight;
        Self::binding_bytes(
            source.metadata(),
            source.tensor_index(),
            source.runtime_source().content_id(),
        )?
        .checked_add(self.weights.retained_system_memory_bytes()?)
        .ok_or_else(|| "moonshine model binding and tokenizer capacity overflow".into())
    }
}

pub(super) fn encoder_quote(
    proof: &GgufRuntimeSourcePreflight,
    metadata: MoonshineExecutionMetadata,
    runtime_layer_bytes: usize,
) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
    stage_quote::<MoonshineEncoderLayerWeights>(
        proof,
        "moonshine-encoder",
        "enc",
        metadata.encoder_layers,
        runtime_layer_bytes,
        &[
            "enc.conv1.weight",
            "enc.conv2.weight",
            "enc.conv2.bias",
            "enc.conv3.weight",
            "enc.conv3.bias",
            "enc.groupnorm.weight",
            "enc.groupnorm.bias",
            "enc.out_norm.weight",
        ],
        &[
            "attn_norm.weight",
            "ffn_norm.weight",
            "ffn_up.bias",
            "ffn_down.bias",
        ],
        &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_o.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ],
        None,
    )
}

pub(super) fn decoder_quote(
    proof: &GgufRuntimeSourcePreflight,
    metadata: MoonshineExecutionMetadata,
    runtime_layer_bytes: usize,
    native_q8_embedding: bool,
) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
    let index = proof.tensor_index();
    let mapped = super::weights::pack_f32_embedding(index)
        || (native_q8_embedding && super::weights::pack_q8_embedding(index));
    stage_quote::<MoonshineDecoderLayerWeights>(
        proof,
        "moonshine-decoder",
        "dec",
        metadata.decoder_layers,
        runtime_layer_bytes,
        &["dec.out_norm.weight"],
        &[
            "attn_norm.weight",
            "cross_norm.weight",
            "ffn_norm.weight",
            "ffn_up.bias",
            "ffn_down.bias",
        ],
        &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_o.weight",
            "cross_q.weight",
            "cross_k.weight",
            "cross_v.weight",
            "cross_o.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ],
        Some(mapped),
    )
}

#[allow(clippy::too_many_arguments)]
fn stage_quote<T>(
    proof: &GgufRuntimeSourcePreflight,
    stage: &str,
    prefix: &str,
    layers: usize,
    runtime_layer_bytes: usize,
    vectors: &[&str],
    layer_vectors: &[&str],
    layer_matrices: &[&str],
    mapped_embedding: Option<bool>,
) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
    let id = format!("{stage}:{}", proof.runtime_source().content_id());
    let overflow =
        || SystemMemoryOwnerError::capacity_failure("moonshine stage", "descriptor size overflow");
    let index = proof.tensor_index();
    let retained = layers
        .checked_mul(runtime_layer_bytes)
        .ok_or_else(overflow)? as u64;
    let mut scratch = PreparedRuntimeQuoteBuilder::new::<LoadedModel<MoonshineTokenizer>>(&id);
    scratch.add_structural_bytes(
        layers.checked_mul(size_of::<T>()).ok_or_else(overflow)? as u64,
        "moonshine layer weight descriptors",
    )?;
    for name in vectors {
        scratch.add_tensor_f32(index, name)?;
    }
    if let Some(mapped) = mapped_embedding {
        if mapped {
            scratch.add_tensor_metadata(index, "dec.emb.weight")?;
        } else {
            scratch.add_tensor_f32(index, "dec.emb.weight")?;
        }
    }
    for layer in 0..layers {
        for suffix in layer_vectors {
            scratch.add_tensor_f32(index, &format!("{prefix}.blk.{layer}.{suffix}"))?;
        }
        for suffix in layer_matrices {
            scratch.add_tensor_metadata(index, &format!("{prefix}.blk.{layer}.{suffix}"))?;
        }
    }
    let peak = scratch
        .finish()?
        .peak_bytes
        .checked_add(retained)
        .ok_or_else(overflow)?;
    SystemMemoryAllocationQuote::new(id, peak, retained)
}
