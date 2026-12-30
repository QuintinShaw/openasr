//! Decoder weights bound to the admitted GGUF mapping, without tensor uploads.

use crate::ggml_runtime::{
    GgmlCpuGraphRunner, GgmlLoadedTensor, GgmlLoadedWeightContext, GgufRuntimeSourcePreflight,
    GgufTensorDataReader,
};
use crate::models::aed_decoder_support::weights::{
    DecoderLayerWeights, DecoderMapping, DecoderWeightsError, TOKEN_EMBEDDING, tensor,
};

use super::runtime_contract::{S2tExecutionMetadata, s2t_runtime_tensors, s2t_tensor_type_allowed};

const POSITIONS: &str = "dec.pos_enc.pe";

pub(crate) struct S2tDecoderWeights(DecoderMapping);

pub(crate) fn load_s2t_decoder_weights(
    reader: &GgufTensorDataReader,
    metadata: &S2tExecutionMetadata,
) -> Result<S2tDecoderWeights, DecoderWeightsError> {
    DecoderMapping::validate(
        reader,
        s2t_runtime_tensors(metadata),
        s2t_tensor_type_allowed,
    )
    .map(S2tDecoderWeights)
}

pub(super) struct S2tDecoderWeightHandles {
    /// Shared operand for both get_rows and the bias-free vocabulary projection.
    pub token_embedding: GgmlLoadedTensor,
    pub positions: GgmlLoadedTensor,
    pub layers: Vec<DecoderLayerWeights>,
    pub out_norm_weight: GgmlLoadedTensor,
    pub out_norm_bias: GgmlLoadedTensor,
}

impl S2tDecoderWeights {
    pub(super) fn bind(
        self,
        runner: &GgmlCpuGraphRunner,
        preflight: &GgufRuntimeSourcePreflight,
        metadata: S2tExecutionMetadata,
    ) -> Result<(GgmlLoadedWeightContext, S2tDecoderWeightHandles), DecoderWeightsError> {
        let (loaded, layers) = self
            .0
            .bind_layers(runner, preflight, metadata.decoder_n_layers)?;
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
            matches!(load_s2t_decoder_weights(&reader, &metadata), Err(DecoderWeightsError::MissingTensor { name }) if name == TOKEN_EMBEDDING)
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
            matches!(load_s2t_decoder_weights(&reader, &metadata), Err(DecoderWeightsError::Dtype { name, .. }) if name == POSITIONS)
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
                Err(DecoderWeightsError::Dtype { name: found, actual })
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
            Err(DecoderWeightsError::SourceMismatch)
        ));
        let (_loaded, handles) = load_s2t_decoder_weights(&reader, &metadata)
            .unwrap()
            .bind(&runner, &preflight, metadata)
            .unwrap();
        assert_eq!(handles.layers.len(), metadata.decoder_n_layers);
        assert!(reader.tensor_index().get("dec.out_proj.weight").is_none());
    }
}
