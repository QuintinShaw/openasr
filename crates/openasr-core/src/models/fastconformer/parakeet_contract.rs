//! Shared limits and geometry checks. Preserve the order of positive checks,
//! ceilings, subsampling, blank policy, head layout and descriptor admission.
use super::parakeet::Parakeet;
use super::{FastConformerContractGeometry, fastconformer_encoder_descriptor_count};
use crate::models::runtime_contract::{
    MetadataContractError, validate_bounded_usize, validate_positive_usize,
};
use crate::models::tensor_binding::{
    TensorBindingDescriptor, render_shape, validate_tensor_binding_descriptors,
};

/// Three stride-two stages in the graph and frontend frame accounting.
pub(crate) const SUBSAMPLING_FACTOR: usize = 8;

/// Bound descriptor allocation and geometry arithmetic on untrusted input.
pub(crate) const MAX_N_LAYERS: usize = 512;
pub(crate) const MAX_HIDDEN_SIZE: usize = 65_536;
pub(crate) const MAX_FFN_DIM: usize = 262_144;
pub(crate) const MAX_N_HEADS: usize = 1_024;
pub(crate) const MAX_HEAD_DIM: usize = 65_536;
pub(crate) const MAX_CONV_KERNEL: usize = 4_096;
pub(crate) const MAX_N_MELS: usize = 4_096;
pub(crate) const MAX_SUBSAMPLING_CHANNELS: usize = 65_536;
pub(crate) const MAX_VOCAB_SIZE: usize = 1_000_000;
pub(crate) const MAX_TENSOR_OBLIGATIONS: usize = 1_000_000;

pub(crate) struct EncoderKeys {
    pub n_layers: &'static str,
    pub hidden_size: &'static str,
    pub n_heads: &'static str,
    pub head_dim: &'static str,
    pub ffn_dim: &'static str,
    pub conv_kernel: &'static str,
    pub n_mels: &'static str,
    pub subsampling_factor: &'static str,
    pub subsampling_channels: &'static str,
    pub vocab_size: &'static str,
}

impl EncoderKeys {
    pub(crate) fn validate_dimensions(
        &self,
        geometry: &FastConformerContractGeometry,
        subsampling_factor: usize,
        vocab_size: usize,
        extra: &[(&'static str, usize, Option<usize>)],
    ) -> Result<(), MetadataContractError> {
        let dimensions = [
            (self.n_layers, geometry.n_layers, Some(MAX_N_LAYERS)),
            (
                self.hidden_size,
                geometry.hidden_size,
                Some(MAX_HIDDEN_SIZE),
            ),
            (self.n_heads, geometry.n_heads, Some(MAX_N_HEADS)),
            (self.head_dim, geometry.head_dim, Some(MAX_HEAD_DIM)),
            (self.ffn_dim, geometry.ffn_dim, Some(MAX_FFN_DIM)),
            (
                self.conv_kernel,
                geometry.conv_kernel,
                Some(MAX_CONV_KERNEL),
            ),
            (self.n_mels, geometry.n_mels, Some(MAX_N_MELS)),
            (self.subsampling_factor, subsampling_factor, None),
            (
                self.subsampling_channels,
                geometry.subsampling_channels,
                Some(MAX_SUBSAMPLING_CHANNELS),
            ),
            (self.vocab_size, vocab_size, Some(MAX_VOCAB_SIZE)),
        ];
        for &(key, value, _) in dimensions.iter().chain(extra) {
            validate_positive_usize(value, key)?;
        }
        for &(key, value, max) in dimensions.iter().chain(extra) {
            if let Some(max) = max {
                validate_bounded_usize(value, key, max)?;
            }
        }
        // The shared subsampling prelude and the frontend frame bookkeeping
        // hardcode three stride-2 stages; admit no other factor.
        if subsampling_factor != SUBSAMPLING_FACTOR {
            return Err(MetadataContractError::InvalidValue {
                key: self.subsampling_factor,
                reason: format!(
                    "the shared graph fixes three stride-2 subsampling stages (factor \
                 {SUBSAMPLING_FACTOR}), got {subsampling_factor}"
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_heads(
        &self,
        geometry: &FastConformerContractGeometry,
    ) -> Result<(), MetadataContractError> {
        let (head_dim, n_heads, hidden_size) =
            (geometry.head_dim, geometry.n_heads, geometry.hidden_size);
        if head_dim.checked_mul(n_heads) != Some(hidden_size) {
            return Err(MetadataContractError::InvalidValue {
                key: self.head_dim,
                reason: format!(
                    "head_dim {head_dim} * n_heads {n_heads} != hidden_size {hidden_size}"
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_obligations(
        &self,
        geometry: &FastConformerContractGeometry,
        tail: usize,
    ) -> Result<(), MetadataContractError> {
        let total_obligations =
            fastconformer_encoder_descriptor_count(geometry).saturating_add(tail);
        if total_obligations > MAX_TENSOR_OBLIGATIONS {
            return Err(MetadataContractError::InvalidValue {
                key: self.n_layers,
                reason: format!(
                    "geometry constructs {total_obligations} tensor obligations, exceeding the \
                 ceiling {MAX_TENSOR_OBLIGATIONS}"
                ),
            });
        }

        Ok(())
    }
}

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub(crate) enum TensorContractError {
    #[error("{family} runtime tensor contract is missing required tensor '{name}'")]
    MissingRequiredTensor { family: &'static str, name: String },
    #[error("{family} runtime tensor '{name}' has shape {shape}: {reason}")]
    InvalidTensorShape {
        family: &'static str,
        name: String,
        shape: String,
        reason: String,
    },
}

impl Parakeet {
    pub(crate) fn validate_tensors(
        self,
        index: &crate::GgufTensorIndex,
        descriptors: &[TensorBindingDescriptor],
    ) -> Result<(), TensorContractError> {
        let family = self.name();
        validate_tensor_binding_descriptors(
            index,
            descriptors,
            |name| TensorContractError::MissingRequiredTensor {
                family,
                name: name.to_string(),
            },
            |name, shape, reason| TensorContractError::InvalidTensorShape {
                family,
                name: name.to_string(),
                shape: render_shape(shape),
                reason,
            },
        )
    }
}
