//! Decoder weights bound to the admitted GGUF mapping, without tensor uploads.

use std::sync::Arc;

use memmap2::Mmap;
use thiserror::Error;

use crate::ggml_runtime::{
    GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlLoadedTensor, GgmlLoadedWeightContext,
    GgufRuntimeSourcePreflight, GgufTensorDataReader,
};
use crate::nn::decoder::Seq2SeqLayerWeights;

use super::runtime_contract::{
    CanaryExecutionMetadata, canary_runtime_tensors, canary_tensor_type_allowed,
};

const TOKEN_EMBEDDING: &str = "dec.tok_emb.weight";
const POSITIONS: &str = "dec.pos.weight";

#[derive(Debug, Error)]
pub(crate) enum CanaryDecoderWeightsError {
    #[error("canary decoder is missing tensor '{name}'")]
    MissingTensor { name: String },
    #[error("canary decoder tensor '{name}' has shape {actual:?}, expected {expected:?}")]
    Shape {
        name: String,
        actual: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error("canary decoder tensor '{name}' has unsupported dtype {actual}")]
    Dtype { name: String, actual: String },
    #[error("canary decoder tensor reader does not share the admitted preflight mapping")]
    SourceMismatch,
    #[error("canary decoder weight binding failed: {0}")]
    Binding(#[from] GgmlCpuGraphError),
}

pub(crate) struct CanaryDecoderWeights {
    mapping: Arc<Mmap>,
}

pub(crate) fn load_canary_decoder_weights(
    reader: &GgufTensorDataReader,
    metadata: &CanaryExecutionMetadata,
) -> Result<CanaryDecoderWeights, CanaryDecoderWeightsError> {
    for (name, expected) in canary_runtime_tensors(metadata)
        .into_iter()
        .filter(|(name, _)| name.starts_with("dec."))
    {
        let tensor = reader
            .tensor_index()
            .get(&name)
            .ok_or_else(|| CanaryDecoderWeightsError::MissingTensor { name: name.clone() })?;
        if tensor.dims != expected {
            return Err(CanaryDecoderWeightsError::Shape {
                name,
                actual: tensor.dims.clone(),
                expected,
            });
        }
        if !canary_tensor_type_allowed(&name, &expected, tensor.ggml_type) {
            return Err(CanaryDecoderWeightsError::Dtype {
                name,
                actual: tensor.type_name.clone(),
            });
        }
    }
    Ok(CanaryDecoderWeights {
        mapping: reader.backing_mmap(),
    })
}

pub(super) struct CanaryDecoderWeightHandles {
    pub token_embedding: GgmlLoadedTensor,
    pub positions: GgmlLoadedTensor,
    pub emb_ln: Affine,
    pub head: Affine,
    pub layers: Vec<CanaryDecoderLayerWeights>,
    pub out_norm_weight: GgmlLoadedTensor,
    pub out_norm_bias: GgmlLoadedTensor,
}

fn tensor(
    loaded: &GgmlLoadedWeightContext,
    name: &str,
) -> Result<GgmlLoadedTensor, CanaryDecoderWeightsError> {
    loaded
        .tensor(name)
        .ok_or_else(|| CanaryDecoderWeightsError::MissingTensor {
            name: name.to_string(),
        })
}

impl CanaryDecoderWeights {
    pub(super) fn bind(
        self,
        runner: &GgmlCpuGraphRunner,
        preflight: &GgufRuntimeSourcePreflight,
        metadata: CanaryExecutionMetadata,
    ) -> Result<(GgmlLoadedWeightContext, CanaryDecoderWeightHandles), CanaryDecoderWeightsError>
    {
        if !Arc::ptr_eq(&self.mapping, &preflight.runtime_source.backing_mmap()) {
            return Err(CanaryDecoderWeightsError::SourceMismatch);
        }
        let loaded = runner.load_gguf_weight_context_from_preflight(preflight)?;
        let mut layers = Vec::with_capacity(metadata.decoder_n_layers);
        for index in 0..metadata.decoder_n_layers {
            layers.push(CanaryDecoderLayerWeights::load(&loaded, index)?);
        }
        let handles = CanaryDecoderWeightHandles {
            token_embedding: tensor(&loaded, TOKEN_EMBEDDING)?,
            positions: tensor(&loaded, POSITIONS)?,
            emb_ln: Affine::load(&loaded, "dec.emb_ln")?,
            head: Affine::load(&loaded, "dec.head")?,
            layers,
            out_norm_weight: tensor(&loaded, "dec.out_norm.weight")?,
            out_norm_bias: tensor(&loaded, "dec.out_norm.bias")?,
        };
        Ok((loaded, handles))
    }
}

pub(super) struct Affine {
    pub weight: GgmlLoadedTensor,
    pub bias: GgmlLoadedTensor,
}

impl Affine {
    fn load(
        loaded: &GgmlLoadedWeightContext,
        name: &str,
    ) -> Result<Self, CanaryDecoderWeightsError> {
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
    fn load(
        loaded: &GgmlLoadedWeightContext,
        name: &str,
    ) -> Result<Self, CanaryDecoderWeightsError> {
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

pub(super) struct CanaryDecoderLayerWeights {
    self_attn: AttentionWeights,
    cross_attn: AttentionWeights,
    ffn_norm: Affine,
    ffn_up: Affine,
    ffn_down: Affine,
}

impl CanaryDecoderLayerWeights {
    fn load(
        loaded: &GgmlLoadedWeightContext,
        index: usize,
    ) -> Result<Self, CanaryDecoderWeightsError> {
        let p = format!("dec.blk.{index}");
        Ok(Self {
            self_attn: AttentionWeights::load(loaded, &format!("{p}.self_attn"))?,
            cross_attn: AttentionWeights::load(loaded, &format!("{p}.cross_attn"))?,
            ffn_norm: Affine::load(loaded, &format!("{p}.ffn.norm"))?,
            ffn_up: Affine::load(loaded, &format!("{p}.ffn.up"))?,
            ffn_down: Affine::load(loaded, &format!("{p}.ffn.down"))?,
        })
    }

    pub(super) fn cross_kv_projections(&self) -> [(GgmlLoadedTensor, GgmlLoadedTensor); 2] {
        [
            (self.cross_attn.k.weight, self.cross_attn.k.bias),
            (self.cross_attn.v.weight, self.cross_attn.v.bias),
        ]
    }

    // The decoder runtime keeps the backing loaded context alive for the graph.
    pub(super) fn graph_weights<'graph>(&self) -> Seq2SeqLayerWeights<'graph> {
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

#[cfg(test)]
pub(super) mod tests {
    use super::super::runtime_contract::parse_canary_execution_metadata;
    use super::*;
    use crate::models::runtime_preflight::{
        build_runtime_tensor_reader_from_preflight, load_runtime_source_metadata_and_tensor_index,
    };
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

    pub(in crate::models::canary) fn decoder_fixture(
        fixture: TinyGgufFixtureSpec,
    ) -> (
        tempfile::TempDir,
        GgufRuntimeSourcePreflight,
        CanaryExecutionMetadata,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("canary-decoder.gguf");
        write_tiny_gguf_runtime_source(&path, &fixture).unwrap();
        let preflight = load_runtime_source_metadata_and_tensor_index(&path).unwrap();
        let metadata = parse_canary_execution_metadata(preflight.metadata()).unwrap();
        (dir, preflight, metadata)
    }

    #[test]
    fn decoder_weight_validation_rejects_f16_positional_table() {
        let (_dir, preflight, metadata) = decoder_fixture(
            TinyGgufFixtureSpec::canary_oasr_v1_runtime_ready("canary-bad-positions")
                .with_tensor_f16(POSITIONS),
        );
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        assert!(
            matches!(load_canary_decoder_weights(&reader, &metadata), Err(CanaryDecoderWeightsError::Dtype { name, .. }) if name == POSITIONS)
        );
    }

    #[test]
    fn decoder_weight_binding_requires_the_same_preflight_mapping() {
        let (_dir, preflight, metadata) = decoder_fixture(
            TinyGgufFixtureSpec::canary_oasr_v1_runtime_ready("canary-binding"),
        );
        let (_other_dir, other, _) = decoder_fixture(
            TinyGgufFixtureSpec::canary_oasr_v1_runtime_ready("canary-binding"),
        );
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        let runner = GgmlCpuGraphRunner::new(
            crate::ggml_runtime::GgmlCpuGraphConfig::runtime_default_for_resolved_backend(
                crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
            ),
        )
        .unwrap();
        let weights = load_canary_decoder_weights(&reader, &metadata).unwrap();
        assert!(matches!(
            weights.bind(&runner, &other, metadata),
            Err(CanaryDecoderWeightsError::SourceMismatch)
        ));
        let (_loaded, handles) = load_canary_decoder_weights(&reader, &metadata)
            .unwrap()
            .bind(&runner, &preflight, metadata)
            .unwrap();
        assert_eq!(handles.layers.len(), metadata.decoder_n_layers);
        assert!(reader.tensor_index().get("dec.head.weight").is_some());
    }
}
