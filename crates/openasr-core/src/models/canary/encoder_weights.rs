//! Only the FastConformer stem and blocks need staging for the static arena
//! and BatchNorm fold. Both projection tensors bind directly from the pack.

use crate::ggml_runtime::{GgufTensorDataReadError, GgufTensorDataReader};
use crate::models::fastconformer::{
    self, FastConformerLayerWeights, FastConformerWeightsError, NamedTensor,
};
use crate::models::tensor_binding::TensorReadGuard;

use super::runtime_contract::{CanaryExecutionMetadata, canary_encoder_geometry};

#[derive(Debug, thiserror::Error)]
pub(super) enum CanaryEncoderWeightsError {
    #[error("canary encoder tensor read failed: {0}")]
    Read(#[from] GgufTensorDataReadError),
    #[error("canary encoder BatchNorm fold failed: {0}")]
    BatchNorm(String),
    #[error("canary encoder tensor '{0}' is outside the contract")]
    NotInContract(String),
}

impl FastConformerWeightsError for CanaryEncoderWeightsError {
    fn batchnorm_fold(reason: String) -> Self {
        Self::BatchNorm(reason)
    }

    fn not_in_contract(name: String) -> Self {
        Self::NotInContract(name)
    }
}

pub(super) struct CanaryEncoderWeights {
    pub(super) subsampling: Vec<NamedTensor>,
    pub(super) layers: Vec<FastConformerLayerWeights>,
}

pub(super) fn load_canary_encoder_weights(
    reader: &GgufTensorDataReader,
    metadata: &CanaryExecutionMetadata,
) -> Result<CanaryEncoderWeights, CanaryEncoderWeightsError> {
    let geometry = canary_encoder_geometry(metadata);
    let guard = TensorReadGuard::from_descriptors(
        &fastconformer::fastconformer_encoder_tensor_descriptors(&geometry),
    );
    let subsampling =
        fastconformer::load_fastconformer_subsampling::<CanaryEncoderWeightsError>(reader, &guard)?;
    let mut layers = Vec::with_capacity(geometry.n_layers);
    for index in 0..geometry.n_layers {
        layers.push(fastconformer::load_fastconformer_layer::<
            CanaryEncoderWeightsError,
        >(
            reader,
            &guard,
            index,
            geometry.hidden_size,
            geometry.bias_present,
        )?);
    }
    Ok(CanaryEncoderWeights {
        subsampling,
        layers,
    })
}
