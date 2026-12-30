//! Decoder weights bound to the admitted GGUF mapping, without tensor uploads.

use crate::ggml_runtime::{
    GgmlCpuGraphRunner, GgmlLoadedTensor, GgmlLoadedWeightContext, GgufRuntimeSourcePreflight,
    GgufTensorDataReader,
};
use crate::models::aed_decoder_support::weights::{
    Affine, DecoderLayerWeights, DecoderMapping, DecoderWeightsError, TOKEN_EMBEDDING, tensor,
};

use super::runtime_contract::{
    CanaryExecutionMetadata, canary_runtime_tensors, canary_tensor_type_allowed,
};

const POSITIONS: &str = "dec.pos.weight";

pub(crate) struct CanaryDecoderWeights(DecoderMapping);

pub(crate) fn load_canary_decoder_weights(
    reader: &GgufTensorDataReader,
    metadata: &CanaryExecutionMetadata,
) -> Result<CanaryDecoderWeights, DecoderWeightsError> {
    DecoderMapping::validate(
        reader,
        canary_runtime_tensors(metadata),
        canary_tensor_type_allowed,
    )
    .map(CanaryDecoderWeights)
}

pub(super) struct CanaryDecoderWeightHandles {
    pub token_embedding: GgmlLoadedTensor,
    pub positions: GgmlLoadedTensor,
    pub emb_ln: Affine,
    pub head: Affine,
    pub layers: Vec<DecoderLayerWeights>,
    pub out_norm_weight: GgmlLoadedTensor,
    pub out_norm_bias: GgmlLoadedTensor,
}

impl CanaryDecoderWeights {
    pub(super) fn bind(
        self,
        runner: &GgmlCpuGraphRunner,
        preflight: &GgufRuntimeSourcePreflight,
        metadata: CanaryExecutionMetadata,
    ) -> Result<(GgmlLoadedWeightContext, CanaryDecoderWeightHandles), DecoderWeightsError> {
        let (loaded, layers) = self
            .0
            .bind_layers(runner, preflight, metadata.decoder_n_layers)?;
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
            matches!(load_canary_decoder_weights(&reader, &metadata), Err(DecoderWeightsError::Dtype { name, .. }) if name == POSITIONS)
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
            Err(DecoderWeightsError::SourceMismatch)
        ));
        let (_loaded, handles) = load_canary_decoder_weights(&reader, &metadata)
            .unwrap()
            .bind(&runner, &preflight, metadata)
            .unwrap();
        assert_eq!(handles.layers.len(), metadata.decoder_n_layers);
        assert!(reader.tensor_index().get("dec.head.weight").is_some());
    }
}
