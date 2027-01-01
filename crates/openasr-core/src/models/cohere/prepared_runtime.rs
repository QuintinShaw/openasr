use crate::audio::nemo_filterbank::{FE_MEL_FB, FE_WINDOW};
use crate::ggml_runtime::GgufRuntimeSourcePreflight;

pub(super) fn stage_quote(
    proof: &GgufRuntimeSourcePreflight,
    prefix: &str,
    peak: u64,
    retained: u64,
) -> Result<
    crate::models::system_memory_owner::SystemMemoryAllocationQuote,
    crate::models::system_memory_owner::SystemMemoryOwnerError,
> {
    use crate::models::prepared_runtime_cache::PreparedRuntimeQuoteBuilder;
    use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
    let id = format!("cohere-{prefix}{}", proof.runtime_source().content_id());
    let mut scratch = PreparedRuntimeQuoteBuilder::new::<()>(&id);
    for tensor in proof
        .tensor_index()
        .tensors()
        .iter()
        .filter(|tensor| tensor.name.starts_with(prefix))
    {
        add_cohere_owned_payload_metadata(&mut scratch, tensor)?;
        if cohere_tensor_materializes_f32(&tensor.name) {
            scratch.add_tensor_f32(proof.tensor_index(), &tensor.name)?;
        }
    }
    let bytes = scratch
        .finish()?
        .peak_bytes
        .checked_add(peak)
        .ok_or_else(|| {
            SystemMemoryOwnerError::capacity_failure("cohere stage", "stage peak overflow")
        })?;
    SystemMemoryAllocationQuote::new(id, bytes, retained)
}

fn add_cohere_owned_payload_metadata(
    quote: &mut crate::models::prepared_runtime_cache::PreparedRuntimeQuoteBuilder,
    tensor: &crate::GgufTensorMetadata,
) -> Result<(), crate::models::system_memory_owner::SystemMemoryOwnerError> {
    use crate::models::system_memory_owner::SystemMemoryOwnerError;

    let name_bytes = u64::try_from(tensor.name.len()).map_err(|_| {
        SystemMemoryOwnerError::capacity_failure(
            "prepared_runtime_quote",
            "cohere tensor name length does not fit u64",
        )
    })?;
    let type_name_bytes = u64::try_from(tensor.type_name.len()).map_err(|_| {
        SystemMemoryOwnerError::capacity_failure(
            "prepared_runtime_quote",
            "cohere tensor type-name length does not fit u64",
        )
    })?;
    let rank = u64::try_from(tensor.dims.len()).map_err(|_| {
        SystemMemoryOwnerError::capacity_failure(
            "prepared_runtime_quote",
            "cohere tensor rank does not fit u64",
        )
    })?;
    // Weight name + owned payload metadata name/type-name. The weight's own
    // dims plus the two payload dim vectors account for every explicitly
    // requested descriptor Vec; mmap tensor bytes are not copied.
    quote.add_owned_bytes(
        name_bytes.checked_mul(2).ok_or_else(|| {
            SystemMemoryOwnerError::capacity_failure(
                "prepared_runtime_quote",
                "cohere owned tensor-name bytes overflowed",
            )
        })?,
        "cohere owned tensor names",
    )?;
    quote.add_owned_bytes(type_name_bytes, "cohere owned tensor type name")?;
    quote.add_owned_elements::<usize>(rank, "cohere weight dims")?;
    quote.add_owned_elements::<usize>(rank, "cohere payload dims")?;
    quote.add_owned_elements::<u64>(rank, "cohere payload metadata dims")
}

fn cohere_tensor_materializes_f32(name: &str) -> bool {
    use super::tensor_names::{ENC_PRE_OUT_BIAS, ENC_PRE_OUT_WEIGHT, ENC_PROJ_BIAS};

    if matches!(
        name,
        FE_MEL_FB | FE_WINDOW | ENC_PRE_OUT_WEIGHT | ENC_PRE_OUT_BIAS | ENC_PROJ_BIAS
    ) {
        return true;
    }
    if name.starts_with("enc.pre.conv.") {
        return name.ends_with(".bias");
    }
    name.starts_with("enc.blk.")
        && (name.contains(".norm.")
            || name.ends_with(".bias")
            || name.ends_with(".mean")
            || name.ends_with(".var")
            || name.ends_with("attn.pos.weight")
            || name.ends_with("attn.pos_bias_u")
            || name.ends_with("attn.pos_bias_v")
            || name.ends_with("conv.dw.weight"))
}
