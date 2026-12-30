//! Decoder weights bound to the admitted GGUF mapping, without tensor uploads.

use std::sync::Arc;

use memmap2::Mmap;
use thiserror::Error;

use crate::ggml_runtime::{
    GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlLoadedTensor, GgmlLoadedWeightContext,
    GgufRuntimeSourcePreflight, GgufTensorDataReader,
};
use crate::nn::decoder::Seq2SeqLayerWeights;

pub(in crate::models) const TOKEN_EMBEDDING: &str = "dec.tok_emb.weight";

#[derive(Debug, Error)]
pub(crate) enum DecoderWeightsError {
    #[error("is missing tensor '{name}'")]
    MissingTensor { name: String },
    #[error("tensor '{name}' has shape {actual:?}, expected {expected:?}")]
    Shape {
        name: String,
        actual: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error("tensor '{name}' has unsupported dtype {actual}")]
    Dtype { name: String, actual: String },
    #[error("tensor reader does not share the admitted preflight mapping")]
    SourceMismatch,
    #[error("weight binding failed: {0}")]
    Binding(#[from] GgmlCpuGraphError),
}

pub(in crate::models) struct DecoderMapping(Arc<Mmap>);

impl DecoderMapping {
    pub(in crate::models) fn validate(
        reader: &GgufTensorDataReader,
        tensors: Vec<(String, Vec<u64>)>,
        type_allowed: fn(&str, &[u64], i32) -> bool,
    ) -> Result<Self, DecoderWeightsError> {
        for (name, expected) in tensors
            .into_iter()
            .filter(|(name, _)| name.starts_with("dec."))
        {
            let tensor = reader
                .tensor_index()
                .get(&name)
                .ok_or_else(|| DecoderWeightsError::MissingTensor { name: name.clone() })?;
            if tensor.dims != expected {
                return Err(DecoderWeightsError::Shape {
                    name,
                    actual: tensor.dims.clone(),
                    expected,
                });
            }
            if !type_allowed(&name, &expected, tensor.ggml_type) {
                return Err(DecoderWeightsError::Dtype {
                    name,
                    actual: tensor.type_name.clone(),
                });
            }
        }
        Ok(Self(reader.backing_mmap()))
    }

    pub(in crate::models) fn bind_layers(
        self,
        runner: &GgmlCpuGraphRunner,
        preflight: &GgufRuntimeSourcePreflight,
        layer_count: usize,
    ) -> Result<(GgmlLoadedWeightContext, Vec<DecoderLayerWeights>), DecoderWeightsError> {
        if !Arc::ptr_eq(&self.0, &preflight.runtime_source.backing_mmap()) {
            return Err(DecoderWeightsError::SourceMismatch);
        }
        let loaded = runner.load_gguf_weight_context_from_preflight(preflight)?;
        let mut layers = Vec::with_capacity(layer_count);
        for index in 0..layer_count {
            layers.push(DecoderLayerWeights::load(&loaded, index)?);
        }
        Ok((loaded, layers))
    }
}

pub(in crate::models) fn tensor(
    loaded: &GgmlLoadedWeightContext,
    name: &str,
) -> Result<GgmlLoadedTensor, DecoderWeightsError> {
    loaded
        .tensor(name)
        .ok_or_else(|| DecoderWeightsError::MissingTensor {
            name: name.to_string(),
        })
}

pub(in crate::models) struct Affine {
    pub weight: GgmlLoadedTensor,
    pub bias: GgmlLoadedTensor,
}

impl Affine {
    pub(in crate::models) fn load(
        loaded: &GgmlLoadedWeightContext,
        name: &str,
    ) -> Result<Self, DecoderWeightsError> {
        Ok(Self {
            weight: tensor(loaded, &format!("{name}.weight"))?,
            bias: tensor(loaded, &format!("{name}.bias"))?,
        })
    }
}

struct AttentionWeights {
    norm: Affine,
    q: Affine,
    k: Affine,
    v: Affine,
    out: Affine,
}

impl AttentionWeights {
    fn load(loaded: &GgmlLoadedWeightContext, name: &str) -> Result<Self, DecoderWeightsError> {
        let affine = |part| Affine::load(loaded, &format!("{name}.{part}"));
        Ok(Self {
            norm: affine("norm")?,
            q: affine("q")?,
            k: affine("k")?,
            v: affine("v")?,
            out: affine("out")?,
        })
    }
}

pub(in crate::models) struct DecoderLayerWeights {
    self_attn: AttentionWeights,
    cross_attn: AttentionWeights,
    ffn_norm: Affine,
    ffn_up: Affine,
    ffn_down: Affine,
}

impl DecoderLayerWeights {
    fn load(loaded: &GgmlLoadedWeightContext, index: usize) -> Result<Self, DecoderWeightsError> {
        let p = format!("dec.blk.{index}");
        Ok(Self {
            self_attn: AttentionWeights::load(loaded, &format!("{p}.self_attn"))?,
            cross_attn: AttentionWeights::load(loaded, &format!("{p}.cross_attn"))?,
            ffn_norm: Affine::load(loaded, &format!("{p}.ffn.norm"))?,
            ffn_up: Affine::load(loaded, &format!("{p}.ffn.up"))?,
            ffn_down: Affine::load(loaded, &format!("{p}.ffn.down"))?,
        })
    }

    pub(in crate::models) fn cross_kv_projections(
        &self,
    ) -> [(GgmlLoadedTensor, GgmlLoadedTensor); 2] {
        [
            (self.cross_attn.k.weight, self.cross_attn.k.bias),
            (self.cross_attn.v.weight, self.cross_attn.v.bias),
        ]
    }

    // The decoder runtime keeps the backing loaded context alive for the graph.
    pub(in crate::models) fn graph_weights<'graph>(&self) -> Seq2SeqLayerWeights<'graph> {
        let s = &self.self_attn;
        let c = &self.cross_attn;
        Seq2SeqLayerWeights {
            self_attn_norm_weight: s.norm.weight.as_graph_tensor(),
            self_attn_norm_bias: s.norm.bias.as_graph_tensor(),
            self_attn_q_weight: s.q.weight.as_graph_tensor(),
            self_attn_q_bias: s.q.bias.as_graph_tensor(),
            self_attn_k_weight: s.k.weight.as_graph_tensor(),
            self_attn_k_bias: s.k.bias.as_graph_tensor(),
            self_attn_v_weight: s.v.weight.as_graph_tensor(),
            self_attn_v_bias: s.v.bias.as_graph_tensor(),
            self_attn_o_weight: s.out.weight.as_graph_tensor(),
            self_attn_o_bias: s.out.bias.as_graph_tensor(),
            cross_attn_norm_weight: c.norm.weight.as_graph_tensor(),
            cross_attn_norm_bias: c.norm.bias.as_graph_tensor(),
            cross_attn_q_weight: c.q.weight.as_graph_tensor(),
            cross_attn_q_bias: c.q.bias.as_graph_tensor(),
            cross_attn_o_weight: c.out.weight.as_graph_tensor(),
            cross_attn_o_bias: c.out.bias.as_graph_tensor(),
            ffn_norm_weight: self.ffn_norm.weight.as_graph_tensor(),
            ffn_norm_bias: self.ffn_norm.bias.as_graph_tensor(),
            ffn_up_weight: self.ffn_up.weight.as_graph_tensor(),
            ffn_up_bias: self.ffn_up.bias.as_graph_tensor(),
            ffn_down_weight: self.ffn_down.weight.as_graph_tensor(),
            ffn_down_bias: self.ffn_down.bias.as_graph_tensor(),
        }
    }
}
