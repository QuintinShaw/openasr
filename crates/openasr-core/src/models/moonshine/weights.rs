use crate::models::tensor_binding::render_shape;
use thiserror::Error;

use crate::ggml_runtime::{
    GgmlLoadedTensor, GgmlLoadedWeightContext, GgufTensorDataReadError, GgufTensorDataReader,
};

use super::runtime_contract::MoonshineExecutionMetadata;

/// GGUF dims (ne0-first) and host F32 values, empty for pack-bound tensors.
#[derive(Debug, Clone)]
pub(crate) struct MoonshineWeight {
    pub name: String,
    pub dims: Vec<usize>,
    pub values: Vec<f32>,
}

impl MoonshineWeight {
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    /// Linear weights carry metadata only. The graph must retain the loaded
    /// context for the lifetime of every handle returned here.
    pub(super) fn bind_linear(
        &self,
        loaded: Option<&GgmlLoadedWeightContext>,
    ) -> Result<GgmlLoadedTensor, String> {
        loaded
            .and_then(|ctx| ctx.tensor(&self.name))
            .ok_or_else(|| {
                format!(
                    "2-D linear '{}' could not be bound zero-copy from the runtime pack \
                 (loaded weight context missing or tensor absent); host payload was meta-only",
                    self.name
                )
            })
    }

    fn add_retained_system_memory(
        &self,
        bytes: &mut crate::models::system_memory_owner::SystemMemoryCapacity,
        label: &str,
    ) -> Result<(), String> {
        bytes.add_string(&self.name, label)?;
        bytes.add_vec(&self.dims, label)?;
        bytes.add_vec(&self.values, label)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MoonshineEncoderLayerWeights {
    pub attn_norm: MoonshineWeight,
    pub attn_q: MoonshineWeight,
    pub attn_k: MoonshineWeight,
    pub attn_v: MoonshineWeight,
    pub attn_o: MoonshineWeight,
    pub ffn_norm: MoonshineWeight,
    pub ffn_up: MoonshineWeight,
    pub ffn_up_bias: MoonshineWeight,
    pub ffn_down: MoonshineWeight,
    pub ffn_down_bias: MoonshineWeight,
}

#[derive(Debug, Clone)]
pub(crate) struct MoonshineDecoderLayerWeights {
    pub attn_norm: MoonshineWeight,
    pub attn_q: MoonshineWeight,
    pub attn_k: MoonshineWeight,
    pub attn_v: MoonshineWeight,
    pub attn_o: MoonshineWeight,
    pub cross_norm: MoonshineWeight,
    pub cross_q: MoonshineWeight,
    pub cross_k: MoonshineWeight,
    pub cross_v: MoonshineWeight,
    pub cross_o: MoonshineWeight,
    pub ffn_norm: MoonshineWeight,
    pub ffn_up: MoonshineWeight,
    pub ffn_up_bias: MoonshineWeight,
    pub ffn_down: MoonshineWeight,
    pub ffn_down_bias: MoonshineWeight,
}

#[derive(Debug, Clone)]
pub(crate) struct MoonshineEncoderWeights {
    pub conv1_weight: MoonshineWeight,
    pub conv2_weight: MoonshineWeight,
    pub conv2_bias: MoonshineWeight,
    pub conv3_weight: MoonshineWeight,
    pub conv3_bias: MoonshineWeight,
    pub groupnorm_weight: MoonshineWeight,
    pub groupnorm_bias: MoonshineWeight,
    pub out_norm: MoonshineWeight,
    pub layers: Vec<MoonshineEncoderLayerWeights>,
}

#[derive(Debug, Clone)]
pub(crate) struct MoonshineDecoderWeights {
    pub embedding: MoonshineWeight,
    pub out_norm: MoonshineWeight,
    pub layers: Vec<MoonshineDecoderLayerWeights>,
}

impl MoonshineEncoderWeights {
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        for weight in [
            &self.conv1_weight,
            &self.conv2_weight,
            &self.conv2_bias,
            &self.conv3_weight,
            &self.conv3_bias,
            &self.groupnorm_weight,
            &self.groupnorm_bias,
            &self.out_norm,
        ] {
            weight.add_retained_system_memory(&mut bytes, "moonshine encoder weight")?;
        }
        bytes.add_vec(&self.layers, "moonshine encoder layers")?;
        for layer in &self.layers {
            for weight in [
                &layer.attn_norm,
                &layer.attn_q,
                &layer.attn_k,
                &layer.attn_v,
                &layer.attn_o,
                &layer.ffn_norm,
                &layer.ffn_up,
                &layer.ffn_up_bias,
                &layer.ffn_down,
                &layer.ffn_down_bias,
            ] {
                weight.add_retained_system_memory(&mut bytes, "moonshine encoder layer weight")?;
            }
        }
        Ok(bytes.finish())
    }
}

impl MoonshineDecoderWeights {
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        for weight in [&self.embedding, &self.out_norm] {
            weight.add_retained_system_memory(&mut bytes, "moonshine decoder weight")?;
        }
        bytes.add_vec(&self.layers, "moonshine decoder layers")?;
        for layer in &self.layers {
            for weight in [
                &layer.attn_norm,
                &layer.attn_q,
                &layer.attn_k,
                &layer.attn_v,
                &layer.attn_o,
                &layer.cross_norm,
                &layer.cross_q,
                &layer.cross_k,
                &layer.cross_v,
                &layer.cross_o,
                &layer.ffn_norm,
                &layer.ffn_up,
                &layer.ffn_up_bias,
                &layer.ffn_down,
                &layer.ffn_down_bias,
            ] {
                weight.add_retained_system_memory(&mut bytes, "moonshine decoder layer weight")?;
            }
        }
        Ok(bytes.finish())
    }
}

#[derive(Debug, Error)]
pub(crate) enum MoonshineWeightLoadError {
    #[error("moonshine tensor read failed: {reason}")]
    TensorReadFailed { reason: String },
    #[error("moonshine tensor '{name}' has invalid shape {shape}: {reason}")]
    InvalidTensorShape {
        name: String,
        shape: String,
        reason: String,
    },
}

pub(crate) fn load_moonshine_encoder_weights(
    reader: &GgufTensorDataReader,
    metadata: MoonshineExecutionMetadata,
) -> Result<MoonshineEncoderWeights, MoonshineWeightLoadError> {
    let conv1_weight = load_any(reader, "enc.conv1.weight")?;
    let conv2_weight = load_any(reader, "enc.conv2.weight")?;
    let conv2_bias = load_any(reader, "enc.conv2.bias")?;
    let conv3_weight = load_any(reader, "enc.conv3.weight")?;
    let conv3_bias = load_vector(reader, "enc.conv3.bias", metadata.d_model)?;
    let groupnorm_weight = load_vector(reader, "enc.groupnorm.weight", metadata.d_model)?;
    let groupnorm_bias = load_vector(reader, "enc.groupnorm.bias", metadata.d_model)?;
    let out_norm = load_vector(reader, "enc.out_norm.weight", metadata.d_model)?;

    let mut layers = Vec::with_capacity(metadata.encoder_layers);
    for layer_idx in 0..metadata.encoder_layers {
        let prefix = format!("enc.blk.{layer_idx}.");
        layers.push(MoonshineEncoderLayerWeights {
            attn_norm: load_vector(
                reader,
                &format!("{prefix}attn_norm.weight"),
                metadata.d_model,
            )?,
            attn_q: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_q.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            attn_k: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_k.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            attn_v: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_v.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            attn_o: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_o.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            ffn_norm: load_vector(
                reader,
                &format!("{prefix}ffn_norm.weight"),
                metadata.d_model,
            )?,
            ffn_up: load_matrix_meta_only(
                reader,
                &format!("{prefix}ffn_up.weight"),
                metadata.d_model,
                metadata.encoder_ffn_dim,
            )?,
            ffn_up_bias: load_vector(
                reader,
                &format!("{prefix}ffn_up.bias"),
                metadata.encoder_ffn_dim,
            )?,
            ffn_down: load_matrix_meta_only(
                reader,
                &format!("{prefix}ffn_down.weight"),
                metadata.encoder_ffn_dim,
                metadata.d_model,
            )?,
            ffn_down_bias: load_vector(
                reader,
                &format!("{prefix}ffn_down.bias"),
                metadata.d_model,
            )?,
        });
    }

    Ok(MoonshineEncoderWeights {
        conv1_weight,
        conv2_weight,
        conv2_bias,
        conv3_weight,
        conv3_bias,
        groupnorm_weight,
        groupnorm_bias,
        out_norm,
        layers,
    })
}

pub(crate) fn load_moonshine_decoder_weights(
    reader: &GgufTensorDataReader,
    metadata: MoonshineExecutionMetadata,
    cpu_session: bool,
) -> Result<MoonshineDecoderWeights, MoonshineWeightLoadError> {
    let mut embedding = load_matrix_meta_only(
        reader,
        "dec.emb.weight",
        metadata.d_model,
        metadata.vocab_size,
    )?;
    if pack_f32_embedding(reader.tensor_index())
        || (cpu_session && pack_q8_embedding(reader.tensor_index()))
    {
        // Preserve the copy path's checked storage width, element count and byte range.
        reader
            .weight_tensor_payload_by_name(&embedding.name)
            .map_err(map_read_error)?;
    } else {
        embedding.values = reader
            .host_tensor_f32_copy_dequantized_by_name(
                &embedding.name,
                &[metadata.d_model as u64, metadata.vocab_size as u64],
            )
            .map_err(map_read_error)?;
    }
    let out_norm = load_vector(reader, "dec.out_norm.weight", metadata.d_model)?;
    let fc1_width = metadata.decoder_ffn_dim.saturating_mul(2);

    let mut layers = Vec::with_capacity(metadata.decoder_layers);
    for layer_idx in 0..metadata.decoder_layers {
        let prefix = format!("dec.blk.{layer_idx}.");
        layers.push(MoonshineDecoderLayerWeights {
            attn_norm: load_vector(
                reader,
                &format!("{prefix}attn_norm.weight"),
                metadata.d_model,
            )?,
            attn_q: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_q.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            attn_k: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_k.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            attn_v: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_v.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            attn_o: load_matrix_meta_only(
                reader,
                &format!("{prefix}attn_o.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            cross_norm: load_vector(
                reader,
                &format!("{prefix}cross_norm.weight"),
                metadata.d_model,
            )?,
            cross_q: load_matrix_meta_only(
                reader,
                &format!("{prefix}cross_q.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            cross_k: load_matrix_meta_only(
                reader,
                &format!("{prefix}cross_k.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            cross_v: load_matrix_meta_only(
                reader,
                &format!("{prefix}cross_v.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            cross_o: load_matrix_meta_only(
                reader,
                &format!("{prefix}cross_o.weight"),
                metadata.d_model,
                metadata.d_model,
            )?,
            ffn_norm: load_vector(
                reader,
                &format!("{prefix}ffn_norm.weight"),
                metadata.d_model,
            )?,
            ffn_up: load_matrix_meta_only(
                reader,
                &format!("{prefix}ffn_up.weight"),
                metadata.d_model,
                fc1_width,
            )?,
            ffn_up_bias: load_vector(reader, &format!("{prefix}ffn_up.bias"), fc1_width)?,
            ffn_down: load_matrix_meta_only(
                reader,
                &format!("{prefix}ffn_down.weight"),
                metadata.decoder_ffn_dim,
                metadata.d_model,
            )?,
            ffn_down_bias: load_vector(
                reader,
                &format!("{prefix}ffn_down.bias"),
                metadata.d_model,
            )?,
        });
    }

    Ok(MoonshineDecoderWeights {
        embedding,
        out_norm,
        layers,
    })
}

fn load_any(
    reader: &GgufTensorDataReader,
    name: &str,
) -> Result<MoonshineWeight, MoonshineWeightLoadError> {
    let tensor = require_tensor(reader, name)?;
    let dims: Vec<usize> = tensor.dims.iter().map(|value| *value as usize).collect();
    let dims_u64 = tensor.dims.clone();
    let values = reader
        .host_tensor_f32_copy_dequantized_by_name(name, &dims_u64)
        .map_err(map_read_error)?;
    Ok(MoonshineWeight {
        name: name.to_string(),
        dims,
        values,
    })
}

pub(super) fn pack_q8_embedding(index: &crate::GgufTensorIndex) -> bool {
    cfg!(target_endian = "little")
        && index.get("dec.emb.weight").is_some_and(|tensor| {
            tensor.ggml_type == crate::ggml_runtime::GGML_TYPE_Q8_0
                && tensor.offset_bytes.is_multiple_of(2)
        })
}

pub(super) fn pack_f32_embedding(index: &crate::GgufTensorIndex) -> bool {
    cfg!(target_endian = "little")
        && index.get("dec.emb.weight").is_some_and(|tensor| {
            tensor.ggml_type == crate::ggml_runtime::GgufWeightTensorElementType::F32.ggml_type()
                && tensor.offset_bytes.is_multiple_of(4)
        })
}

/// Load a rank-2 matrix's NAME + DIMS only, WITHOUT dequantizing its bytes to a
/// resident f32 host Vec (`values` stays empty). Used for the per-layer 2-D
/// linears that the graph binds zero-copy from the mmap'd pack — never
/// materializing the f32 is what actually lowers peak RSS (a high-water mark).
fn load_matrix_meta_only(
    reader: &GgufTensorDataReader,
    name: &str,
    ne0: usize,
    ne1: usize,
) -> Result<MoonshineWeight, MoonshineWeightLoadError> {
    let tensor = require_tensor(reader, name)?;
    if tensor.dims.as_slice() != [ne0 as u64, ne1 as u64] {
        return Err(MoonshineWeightLoadError::InvalidTensorShape {
            name: name.to_string(),
            shape: render_shape(&tensor.dims),
            reason: format!("expected [{ne0}, {ne1}]"),
        });
    }
    Ok(MoonshineWeight {
        name: name.to_string(),
        dims: vec![ne0, ne1],
        values: Vec::new(),
    })
}

fn load_vector(
    reader: &GgufTensorDataReader,
    name: &str,
    expected_len: usize,
) -> Result<MoonshineWeight, MoonshineWeightLoadError> {
    let tensor = require_tensor(reader, name)?;
    if tensor.dims.as_slice() != [expected_len as u64] {
        return Err(MoonshineWeightLoadError::InvalidTensorShape {
            name: name.to_string(),
            shape: render_shape(&tensor.dims),
            reason: format!("expected [{expected_len}]"),
        });
    }
    let values = reader
        .host_tensor_f32_copy_dequantized_by_name(name, &[expected_len as u64])
        .map_err(map_read_error)?;
    Ok(MoonshineWeight {
        name: name.to_string(),
        dims: vec![expected_len],
        values,
    })
}

fn require_tensor<'a>(
    reader: &'a GgufTensorDataReader,
    name: &str,
) -> Result<&'a crate::GgufTensorMetadata, MoonshineWeightLoadError> {
    reader
        .tensor_index()
        .get(name)
        .ok_or_else(|| MoonshineWeightLoadError::InvalidTensorShape {
            name: name.to_string(),
            shape: "[]".to_string(),
            reason: "tensor is missing from GGUF tensor index".to_string(),
        })
}

fn map_read_error(error: GgufTensorDataReadError) -> MoonshineWeightLoadError {
    MoonshineWeightLoadError::TensorReadFailed {
        reason: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_linear_cannot_fall_back_to_host_values_without_a_loaded_context() {
        for values in [Vec::new(), vec![1.0]] {
            let weight = MoonshineWeight {
                name: "attn_q".to_owned(),
                dims: vec![1, 1],
                values,
            };
            assert_eq!(
                weight.bind_linear(None).unwrap_err(),
                "2-D linear 'attn_q' could not be bound zero-copy from the runtime pack \
                 (loaded weight context missing or tensor absent); host payload was meta-only"
            );
        }
    }
}
