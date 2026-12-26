//! S2T encoder loaded-weight descriptions and zero-copy handle binding.
//!
//! The loader validates the encoder slice of the runtime tensor contract
//! against the pack's tensor index without reading payloads. The graph runtime
//! then materializes the whole pack once through
//! `load_gguf_weight_context_from_preflight` (a WEIGHTS-usage backend buffer)
//! and binds every encoder tensor zero-copy via `tensor_with_layout`.

#![allow(dead_code)]

use crate::ggml_runtime::{GgmlLoadedTensor, GgmlLoadedWeightContext, GgufTensorDataReader};
use crate::models::system_memory_owner::SystemMemoryCapacity;

use super::runtime_contract::{S2tExecutionMetadata, s2t_runtime_tensors, s2t_tensor_type_allowed};

#[derive(Debug, thiserror::Error)]
pub(crate) enum S2tEncoderWeightsError {
    #[error("s2t encoder weights error: {reason}")]
    Load { reason: String },
}

impl S2tEncoderWeightsError {
    fn load(reason: impl Into<String>) -> Self {
        Self::Load {
            reason: reason.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct S2tEncoderWeightRef {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: i32,
}

impl S2tEncoderWeightRef {
    fn add_retained_system_memory(&self, bytes: &mut SystemMemoryCapacity) -> Result<(), String> {
        bytes.add_string(&self.name, "s2t encoder weight name")?;
        bytes.add_vec(&self.dims, "s2t encoder weight dims")
    }
}

#[derive(Debug, Clone)]
pub(crate) struct S2tEncoderLayerWeights {
    pub attn_norm_weight: S2tEncoderWeightRef,
    pub attn_norm_bias: S2tEncoderWeightRef,
    pub attn_q_weight: S2tEncoderWeightRef,
    pub attn_q_bias: S2tEncoderWeightRef,
    pub attn_k_weight: S2tEncoderWeightRef,
    pub attn_k_bias: S2tEncoderWeightRef,
    pub attn_v_weight: S2tEncoderWeightRef,
    pub attn_v_bias: S2tEncoderWeightRef,
    pub attn_out_weight: S2tEncoderWeightRef,
    pub attn_out_bias: S2tEncoderWeightRef,
    pub ffn_norm_weight: S2tEncoderWeightRef,
    pub ffn_norm_bias: S2tEncoderWeightRef,
    pub ffn_up_weight: S2tEncoderWeightRef,
    pub ffn_up_bias: S2tEncoderWeightRef,
    pub ffn_down_weight: S2tEncoderWeightRef,
    pub ffn_down_bias: S2tEncoderWeightRef,
}

impl S2tEncoderLayerWeights {
    fn all(&self) -> [&S2tEncoderWeightRef; 16] {
        [
            &self.attn_norm_weight,
            &self.attn_norm_bias,
            &self.attn_q_weight,
            &self.attn_q_bias,
            &self.attn_k_weight,
            &self.attn_k_bias,
            &self.attn_v_weight,
            &self.attn_v_bias,
            &self.attn_out_weight,
            &self.attn_out_bias,
            &self.ffn_norm_weight,
            &self.ffn_norm_bias,
            &self.ffn_up_weight,
            &self.ffn_up_bias,
            &self.ffn_down_weight,
            &self.ffn_down_bias,
        ]
    }
}

#[derive(Debug, Clone)]
pub(crate) struct S2tEncoderWeights {
    pub conv0_weight: S2tEncoderWeightRef,
    pub conv0_bias: S2tEncoderWeightRef,
    pub conv1_weight: S2tEncoderWeightRef,
    pub conv1_bias: S2tEncoderWeightRef,
    pub pos_enc_pe: S2tEncoderWeightRef,
    pub out_norm_weight: S2tEncoderWeightRef,
    pub out_norm_bias: S2tEncoderWeightRef,
    pub layers: Vec<S2tEncoderLayerWeights>,
}

impl S2tEncoderWeights {
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = SystemMemoryCapacity::default();
        for weight in [
            &self.conv0_weight,
            &self.conv0_bias,
            &self.conv1_weight,
            &self.conv1_bias,
            &self.pos_enc_pe,
            &self.out_norm_weight,
            &self.out_norm_bias,
        ] {
            weight.add_retained_system_memory(&mut bytes)?;
        }
        bytes.add_vec(&self.layers, "s2t encoder layer weight refs")?;
        for layer in &self.layers {
            for weight in layer.all() {
                weight.add_retained_system_memory(&mut bytes)?;
            }
        }
        Ok(bytes.finish())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct S2tEncoderLayerHandles {
    pub attn_norm_weight: GgmlLoadedTensor,
    pub attn_norm_bias: GgmlLoadedTensor,
    pub attn_q_weight: GgmlLoadedTensor,
    pub attn_q_bias: GgmlLoadedTensor,
    pub attn_k_weight: GgmlLoadedTensor,
    pub attn_k_bias: GgmlLoadedTensor,
    pub attn_v_weight: GgmlLoadedTensor,
    pub attn_v_bias: GgmlLoadedTensor,
    pub attn_out_weight: GgmlLoadedTensor,
    pub attn_out_bias: GgmlLoadedTensor,
    pub ffn_norm_weight: GgmlLoadedTensor,
    pub ffn_norm_bias: GgmlLoadedTensor,
    pub ffn_up_weight: GgmlLoadedTensor,
    pub ffn_up_bias: GgmlLoadedTensor,
    pub ffn_down_weight: GgmlLoadedTensor,
    pub ffn_down_bias: GgmlLoadedTensor,
}

#[derive(Clone)]
pub(crate) struct S2tEncoderWeightHandles {
    pub conv0_weight: GgmlLoadedTensor,
    pub conv0_bias: GgmlLoadedTensor,
    pub conv1_weight: GgmlLoadedTensor,
    pub conv1_bias: GgmlLoadedTensor,
    pub pos_enc_pe: GgmlLoadedTensor,
    pub out_norm_weight: GgmlLoadedTensor,
    pub out_norm_bias: GgmlLoadedTensor,
    pub layers: Vec<S2tEncoderLayerHandles>,
}

impl S2tEncoderWeightHandles {
    pub(crate) fn bind(
        weights: &S2tEncoderWeights,
        loaded: &GgmlLoadedWeightContext,
    ) -> Result<Self, S2tEncoderWeightsError> {
        let bind =
            |weight: &S2tEncoderWeightRef| -> Result<GgmlLoadedTensor, S2tEncoderWeightsError> {
                let dims: Vec<u64> = weight.dims.iter().map(|dim| *dim as u64).collect();
                loaded
                .tensor_with_layout(&weight.name, weight.ggml_type, &dims)
                .ok_or_else(|| {
                    S2tEncoderWeightsError::load(format!(
                        "loaded weight context cannot bind '{}' with dims {:?} and ggml type {}",
                        weight.name, weight.dims, weight.ggml_type
                    ))
                })
            };
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            layers.push(S2tEncoderLayerHandles {
                attn_norm_weight: bind(&layer.attn_norm_weight)?,
                attn_norm_bias: bind(&layer.attn_norm_bias)?,
                attn_q_weight: bind(&layer.attn_q_weight)?,
                attn_q_bias: bind(&layer.attn_q_bias)?,
                attn_k_weight: bind(&layer.attn_k_weight)?,
                attn_k_bias: bind(&layer.attn_k_bias)?,
                attn_v_weight: bind(&layer.attn_v_weight)?,
                attn_v_bias: bind(&layer.attn_v_bias)?,
                attn_out_weight: bind(&layer.attn_out_weight)?,
                attn_out_bias: bind(&layer.attn_out_bias)?,
                ffn_norm_weight: bind(&layer.ffn_norm_weight)?,
                ffn_norm_bias: bind(&layer.ffn_norm_bias)?,
                ffn_up_weight: bind(&layer.ffn_up_weight)?,
                ffn_up_bias: bind(&layer.ffn_up_bias)?,
                ffn_down_weight: bind(&layer.ffn_down_weight)?,
                ffn_down_bias: bind(&layer.ffn_down_bias)?,
            });
        }
        Ok(Self {
            conv0_weight: bind(&weights.conv0_weight)?,
            conv0_bias: bind(&weights.conv0_bias)?,
            conv1_weight: bind(&weights.conv1_weight)?,
            conv1_bias: bind(&weights.conv1_bias)?,
            pos_enc_pe: bind(&weights.pos_enc_pe)?,
            out_norm_weight: bind(&weights.out_norm_weight)?,
            out_norm_bias: bind(&weights.out_norm_bias)?,
            layers,
        })
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add_usize(
            7usize
                .checked_mul(std::mem::size_of::<GgmlLoadedTensor>())
                .ok_or_else(|| "s2t encoder fixed handle byte count overflowed".to_string())?,
            "s2t encoder fixed handles",
        )?;
        bytes.add_vec(&self.layers, "s2t encoder layer handles")?;
        Ok(bytes.finish())
    }
}

fn load_encoder_weight_ref(
    reader: &GgufTensorDataReader,
    expected: &std::collections::BTreeMap<String, Vec<u64>>,
    name: &str,
) -> Result<S2tEncoderWeightRef, S2tEncoderWeightsError> {
    let expected_dims = expected.get(name).ok_or_else(|| {
        S2tEncoderWeightsError::load(format!(
            "internal s2t encoder contract has no entry for '{name}'"
        ))
    })?;
    let tensor = reader.tensor_index().get(name).ok_or_else(|| {
        S2tEncoderWeightsError::load(format!("s2t pack is missing encoder tensor '{name}'"))
    })?;
    if tensor.dims != *expected_dims {
        return Err(S2tEncoderWeightsError::load(format!(
            "s2t encoder tensor '{name}' has shape {:?}, expected {:?}",
            tensor.dims, expected_dims
        )));
    }
    if !s2t_tensor_type_allowed(name, expected_dims, tensor.ggml_type) {
        return Err(S2tEncoderWeightsError::load(format!(
            "s2t encoder tensor '{name}' has unsupported ggml type {} for shape {:?}",
            tensor.ggml_type, expected_dims
        )));
    }
    Ok(S2tEncoderWeightRef {
        name: name.to_string(),
        dims: expected_dims.iter().map(|dim| *dim as usize).collect(),
        ggml_type: tensor.ggml_type,
    })
}

pub(crate) fn load_s2t_encoder_weights(
    reader: &GgufTensorDataReader,
    metadata: &S2tExecutionMetadata,
) -> Result<S2tEncoderWeights, S2tEncoderWeightsError> {
    let expected: std::collections::BTreeMap<String, Vec<u64>> = s2t_runtime_tensors(metadata)
        .into_iter()
        .filter(|(name, _)| name.starts_with("enc."))
        .collect();
    let load = |name: &str| load_encoder_weight_ref(reader, &expected, name);
    let mut layers = Vec::with_capacity(metadata.encoder_n_layers);
    for layer in 0..metadata.encoder_n_layers {
        let p = format!("enc.blk.{layer}");
        layers.push(S2tEncoderLayerWeights {
            attn_norm_weight: load(&format!("{p}.self_attn.norm.weight"))?,
            attn_norm_bias: load(&format!("{p}.self_attn.norm.bias"))?,
            attn_q_weight: load(&format!("{p}.self_attn.q.weight"))?,
            attn_q_bias: load(&format!("{p}.self_attn.q.bias"))?,
            attn_k_weight: load(&format!("{p}.self_attn.k.weight"))?,
            attn_k_bias: load(&format!("{p}.self_attn.k.bias"))?,
            attn_v_weight: load(&format!("{p}.self_attn.v.weight"))?,
            attn_v_bias: load(&format!("{p}.self_attn.v.bias"))?,
            attn_out_weight: load(&format!("{p}.self_attn.out.weight"))?,
            attn_out_bias: load(&format!("{p}.self_attn.out.bias"))?,
            ffn_norm_weight: load(&format!("{p}.ffn.norm.weight"))?,
            ffn_norm_bias: load(&format!("{p}.ffn.norm.bias"))?,
            ffn_up_weight: load(&format!("{p}.ffn.up.weight"))?,
            ffn_up_bias: load(&format!("{p}.ffn.up.bias"))?,
            ffn_down_weight: load(&format!("{p}.ffn.down.weight"))?,
            ffn_down_bias: load(&format!("{p}.ffn.down.bias"))?,
        });
    }
    Ok(S2tEncoderWeights {
        conv0_weight: load("enc.subsample.conv.0.weight")?,
        conv0_bias: load("enc.subsample.conv.0.bias")?,
        conv1_weight: load("enc.subsample.conv.1.weight")?,
        conv1_bias: load("enc.subsample.conv.1.bias")?,
        pos_enc_pe: load("enc.pos_enc.pe")?,
        out_norm_weight: load("enc.out_norm.weight")?,
        out_norm_bias: load("enc.out_norm.bias")?,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32};
    use crate::models::s2t::runtime_contract::parse_s2t_execution_metadata;
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

    fn tiny_fixture_spec() -> TinyGgufFixtureSpec {
        let spec = TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-weights-fixture");
        let metadata = parse_s2t_execution_metadata(&spec.metadata).expect("metadata");
        let mut spec = spec;
        for (name, dims) in s2t_runtime_tensors(&metadata) {
            if !name.starts_with("enc.") {
                continue;
            }
            if (name.starts_with("enc.subsample.conv.") && name.ends_with(".weight"))
                || (dims.len() == 2 && name.ends_with(".weight"))
            {
                spec = spec.with_tensor_f16(name);
            }
        }
        spec
    }

    fn reader_from_spec(spec: &TinyGgufFixtureSpec) -> (tempfile::TempPath, GgufTensorDataReader) {
        let file = tempfile::NamedTempFile::new().expect("temp file");
        let persisted = file.into_temp_path();
        write_tiny_gguf_runtime_source(&persisted, spec).expect("write fixture");
        let reader = GgufTensorDataReader::from_path(&persisted).expect("reader");
        (persisted, reader)
    }

    #[test]
    fn validates_and_loads_encoder_weight_refs() {
        let spec = tiny_fixture_spec();
        let metadata = parse_s2t_execution_metadata(&spec.metadata).expect("metadata");
        let (_path, reader) = reader_from_spec(&spec);
        let weights = load_s2t_encoder_weights(&reader, &metadata).expect("weights");
        assert_eq!(weights.layers.len(), 1);
        assert_eq!(weights.conv0_weight.name, "enc.subsample.conv.0.weight");
        assert_eq!(weights.conv0_weight.ggml_type, GGML_TYPE_F16);
        assert_eq!(weights.out_norm_weight.name, "enc.out_norm.weight");
        assert_eq!(weights.out_norm_weight.ggml_type, GGML_TYPE_F32);
        assert_eq!(weights.layers[0].attn_q_weight.ggml_type, GGML_TYPE_F16);
        assert!(weights.retained_system_memory_bytes().expect("quote") > 0);
    }

    #[test]
    fn rejects_missing_encoder_tensor() {
        let spec = tiny_fixture_spec().without_tensor("enc.blk.0.self_attn.q.weight");
        let metadata = parse_s2t_execution_metadata(&spec.metadata).expect("metadata");
        let (_path, reader) = reader_from_spec(&spec);
        let error = load_s2t_encoder_weights(&reader, &metadata)
            .expect_err("missing encoder tensor must fail closed");
        assert!(
            error.to_string().contains("enc.blk.0.self_attn.q.weight"),
            "{error}"
        );
    }

    #[test]
    fn rejects_wrong_conv_kernel_type() {
        let spec = tiny_fixture_spec().with_tensor_f32("enc.subsample.conv.0.weight");
        let metadata = parse_s2t_execution_metadata(&spec.metadata).expect("metadata");
        let (_path, reader) = reader_from_spec(&spec);
        let error = load_s2t_encoder_weights(&reader, &metadata)
            .expect_err("f32 conv kernel must fail closed");
        assert!(
            error.to_string().contains("enc.subsample.conv.0.weight"),
            "{error}"
        );
    }
}
