//! Decoder weights bound to the admitted GGUF mapping, without tensor uploads.

use std::sync::Arc;

use memmap2::Mmap;
use thiserror::Error;

use crate::ggml_runtime::{
    GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlLoadedTensor, GgmlLoadedWeightContext,
    GgufRuntimeSourcePreflight, GgufTensorDataReader,
};
use crate::nn::decoder::Seq2SeqLayerWeights;

use super::runtime_contract::{S2tExecutionMetadata, s2t_runtime_tensors, s2t_tensor_type_allowed};

const TOKEN_EMBEDDING: &str = "dec.tok_emb.weight";
const POSITIONS: &str = "dec.pos_enc.pe";

#[derive(Debug, Error)]
pub(crate) enum S2tDecoderWeightsError {
    #[error("s2t decoder is missing tensor '{name}'")]
    MissingTensor { name: String },
    #[error("s2t decoder tensor '{name}' has shape {actual:?}, expected {expected:?}")]
    Shape {
        name: String,
        actual: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error("s2t decoder tensor '{name}' has unsupported dtype {actual}")]
    Dtype { name: String, actual: String },
    #[error("s2t decoder tensor reader does not share the admitted preflight mapping")]
    SourceMismatch,
    #[error("s2t decoder weight binding failed: {0}")]
    Binding(#[from] GgmlCpuGraphError),
}

pub(crate) struct S2tDecoderWeights {
    mapping: Arc<Mmap>,
}

pub(crate) fn load_s2t_decoder_weights(
    reader: &GgufTensorDataReader,
    metadata: &S2tExecutionMetadata,
) -> Result<S2tDecoderWeights, S2tDecoderWeightsError> {
    for (name, expected) in s2t_runtime_tensors(metadata)
        .into_iter()
        .filter(|(name, _)| name.starts_with("dec."))
    {
        let tensor = reader
            .tensor_index()
            .get(&name)
            .ok_or_else(|| S2tDecoderWeightsError::MissingTensor { name: name.clone() })?;
        if tensor.dims != expected {
            return Err(S2tDecoderWeightsError::Shape {
                name,
                actual: tensor.dims.clone(),
                expected,
            });
        }
        if !s2t_tensor_type_allowed(&name, &expected, tensor.ggml_type) {
            return Err(S2tDecoderWeightsError::Dtype {
                name,
                actual: tensor.type_name.clone(),
            });
        }
    }
    Ok(S2tDecoderWeights {
        mapping: reader.backing_mmap(),
    })
}

pub(super) struct S2tDecoderWeightHandles {
    /// Shared operand for both get_rows and the bias-free vocabulary projection.
    pub token_embedding: GgmlLoadedTensor,
    pub positions: GgmlLoadedTensor,
    pub layers: Vec<S2tDecoderLayerWeights>,
    pub out_norm_weight: GgmlLoadedTensor,
    pub out_norm_bias: GgmlLoadedTensor,
}

fn tensor(
    loaded: &GgmlLoadedWeightContext,
    name: &str,
) -> Result<GgmlLoadedTensor, S2tDecoderWeightsError> {
    loaded
        .tensor(name)
        .ok_or_else(|| S2tDecoderWeightsError::MissingTensor {
            name: name.to_string(),
        })
}

impl S2tDecoderWeights {
    pub(super) fn bind(
        self,
        runner: &GgmlCpuGraphRunner,
        preflight: &GgufRuntimeSourcePreflight,
        metadata: S2tExecutionMetadata,
    ) -> Result<(GgmlLoadedWeightContext, S2tDecoderWeightHandles), S2tDecoderWeightsError> {
        if !Arc::ptr_eq(&self.mapping, &preflight.runtime_source.backing_mmap()) {
            return Err(S2tDecoderWeightsError::SourceMismatch);
        }
        let loaded = runner.load_gguf_weight_context_from_preflight(preflight)?;
        let mut layers = Vec::with_capacity(metadata.decoder_n_layers);
        for index in 0..metadata.decoder_n_layers {
            layers.push(S2tDecoderLayerWeights::load(&loaded, index)?);
        }
        let handles = S2tDecoderWeightHandles {
            token_embedding: tensor(&loaded, TOKEN_EMBEDDING)?,
            positions: tensor(&loaded, POSITIONS)?,
            layers,
            out_norm_weight: tensor(&loaded, "dec.out_norm.weight")?,
            out_norm_bias: tensor(&loaded, "dec.out_norm.bias")?,
        };
        Ok((loaded, handles))
    }
}

struct Affine {
    weight: GgmlLoadedTensor,
    bias: GgmlLoadedTensor,
}

impl Affine {
    fn load(loaded: &GgmlLoadedWeightContext, name: &str) -> Result<Self, S2tDecoderWeightsError> {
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
    fn load(loaded: &GgmlLoadedWeightContext, name: &str) -> Result<Self, S2tDecoderWeightsError> {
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

pub(super) struct S2tDecoderLayerWeights {
    self_attn: AttentionWeights,
    cross_attn: AttentionWeights,
    ffn_norm: Affine,
    ffn_up: Affine,
    ffn_down: Affine,
}

impl S2tDecoderLayerWeights {
    fn load(
        loaded: &GgmlLoadedWeightContext,
        index: usize,
    ) -> Result<Self, S2tDecoderWeightsError> {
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
    use super::super::runtime_contract::parse_s2t_execution_metadata;
    use super::*;
    use crate::models::runtime_preflight::{
        build_runtime_tensor_reader_from_preflight, load_runtime_source_metadata_and_tensor_index,
    };
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

    pub(in crate::models::s2t) fn decoder_fixture(
        fixture: TinyGgufFixtureSpec,
    ) -> (
        tempfile::TempDir,
        GgufRuntimeSourcePreflight,
        S2tExecutionMetadata,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2t-decoder.gguf");
        write_tiny_gguf_runtime_source(&path, &fixture).unwrap();
        let preflight = load_runtime_source_metadata_and_tensor_index(&path).unwrap();
        let metadata = parse_s2t_execution_metadata(preflight.metadata()).unwrap();
        (dir, preflight, metadata)
    }

    #[test]
    fn decoder_weight_validation_rejects_missing_tensor() {
        let (_dir, preflight, metadata) = decoder_fixture(
            TinyGgufFixtureSpec::s2t_oasr_v1_metadata_ready_for_runtime_fail_closed("s2t-missing"),
        );
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        assert!(
            matches!(load_s2t_decoder_weights(&reader, &metadata), Err(S2tDecoderWeightsError::MissingTensor { name }) if name == TOKEN_EMBEDDING)
        );
    }

    #[test]
    fn decoder_weight_validation_rejects_f16_positional_table() {
        let (_dir, preflight, metadata) = decoder_fixture(
            TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-bad-positions")
                .with_tensor_f16(POSITIONS),
        );
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        assert!(
            matches!(load_s2t_decoder_weights(&reader, &metadata), Err(S2tDecoderWeightsError::Dtype { name, .. }) if name == POSITIONS)
        );
    }

    #[test]
    fn decoder_weight_validation_rejects_f32_linear_and_f16_norm() {
        use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32};

        for (name, ggml_type, actual_type) in [
            ("dec.blk.0.cross_attn.k.weight", GGML_TYPE_F32, "f32"),
            ("dec.blk.0.self_attn.norm.weight", GGML_TYPE_F16, "f16"),
        ] {
            let (_dir, preflight, metadata) = decoder_fixture(
                TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-bad-dtype")
                    .with_tensor_type(name, ggml_type),
            );
            let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
            assert!(matches!(
                load_s2t_decoder_weights(&reader, &metadata),
                Err(S2tDecoderWeightsError::Dtype { name: found, actual })
                    if found == name && actual == actual_type
            ));
        }
    }

    #[test]
    fn decoder_weight_binding_requires_the_same_preflight_mapping() {
        let (_dir, preflight, metadata) =
            decoder_fixture(TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-tied"));
        let (_other_dir, other, _) =
            decoder_fixture(TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-tied"));
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        let runner = GgmlCpuGraphRunner::new(
            crate::ggml_runtime::GgmlCpuGraphConfig::runtime_default_for_resolved_backend(
                crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
            ),
        )
        .unwrap();
        let weights = load_s2t_decoder_weights(&reader, &metadata).unwrap();
        assert!(matches!(
            weights.bind(&runner, &other, metadata),
            Err(S2tDecoderWeightsError::SourceMismatch)
        ));
        let (_loaded, handles) = load_s2t_decoder_weights(&reader, &metadata)
            .unwrap()
            .bind(&runner, &preflight, metadata)
            .unwrap();
        assert_eq!(handles.layers.len(), metadata.decoder_n_layers);
        assert!(reader.tensor_index().get("dec.out_proj.weight").is_none());
    }
}
