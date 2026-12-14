//! Host tensor materialization shared by Whisper encoder and decoder bundles.

use super::ggml_tensor_binding::{WhisperGgufTensorBinding, WhisperGgufTensorSlot};
use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};
use crate::{GgufTensorDataReadError, GgufTensorDataReader};

#[derive(Debug, Clone, PartialEq)]
pub(super) enum WhisperMaterializedTensorPayload {
    F32(Vec<f32>),
    F16Bits(crate::ggml_runtime::HostF16Bits),
    Quantized {
        ggml_type: i32,
        bytes: crate::ggml_runtime::HostTensorBytes,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct WhisperMaterializedTensor {
    pub slot: WhisperGgufTensorSlot,
    pub tensor_name: String,
    pub source_ggml_type: i32,
    pub source_dims: Vec<u64>,
    pub dims: Vec<u64>,
    pub num_elements: usize,
    pub payload: WhisperMaterializedTensorPayload,
}

impl WhisperMaterializedTensor {
    pub(super) fn source_is_f16_input_output(&self, input_dim: usize, output_dim: usize) -> bool {
        let (Ok(input_dim), Ok(output_dim)) = (u64::try_from(input_dim), u64::try_from(output_dim))
        else {
            return false;
        };
        self.source_ggml_type == GGML_TYPE_F16
            && self.source_dims.as_slice() == [input_dim, output_dim]
    }

    pub(super) fn add_retained_system_memory(
        &self,
        bytes: &mut crate::models::system_memory_owner::SystemMemoryCapacity,
        label: &str,
    ) -> Result<(), String> {
        bytes.add_string(&self.tensor_name, label)?;
        bytes.add_vec(&self.source_dims, label)?;
        bytes.add_vec(&self.dims, label)?;
        match &self.payload {
            WhisperMaterializedTensorPayload::F32(values) => bytes.add_vec(values, label),
            WhisperMaterializedTensorPayload::F16Bits(values) => {
                bytes.add_usize(values.retained_bytes(), label)
            }
            WhisperMaterializedTensorPayload::Quantized { bytes: values, .. } => {
                bytes.add_usize(values.retained_bytes(), label)
            }
        }
    }
}

// Each side maps these facts to its existing executor error and diagnostic.
#[derive(Debug)]
pub(super) enum WeightLoadError {
    BindingInvariant {
        reason: String,
    },
    BindingTypeMismatch {
        tensor_name: String,
        expected_type: i32,
        actual_type: i32,
    },
    BindingShapeMismatch {
        tensor_name: String,
        expected_shape: Vec<u64>,
        actual_shape: Vec<u64>,
    },
    UnsupportedTensorType {
        tensor_name: String,
        ggml_type: i32,
        type_name: String,
    },
    TensorRead {
        slot: String,
        tensor_name: String,
        source: Box<GgufTensorDataReadError>,
    },
}

pub(super) fn materialize_binding(
    binding: &WhisperGgufTensorBinding,
    reader: &GgufTensorDataReader,
) -> Result<WhisperMaterializedTensor, WeightLoadError> {
    let tensor_name = &binding.resolved_name;
    if let Some(reader_metadata) = reader.tensor_index().get(tensor_name) {
        if reader_metadata.ggml_type != binding.metadata.ggml_type {
            return Err(WeightLoadError::BindingTypeMismatch {
                tensor_name: tensor_name.clone(),
                expected_type: binding.metadata.ggml_type,
                actual_type: reader_metadata.ggml_type,
            });
        }
        if reader_metadata.dims != binding.metadata.dims {
            return Err(WeightLoadError::BindingShapeMismatch {
                tensor_name: tensor_name.clone(),
                expected_shape: binding.metadata.dims.clone(),
                actual_shape: reader_metadata.dims.clone(),
            });
        }
    }

    let num_elements = binding
        .metadata
        .num_elements()
        .ok_or_else(|| WeightLoadError::BindingInvariant {
            reason: format!(
                "tensor '{}' element count overflow for dims {:?}",
                binding.resolved_name, binding.metadata.dims
            ),
        })
        .and_then(|value| {
            usize::try_from(value).map_err(|_| WeightLoadError::BindingInvariant {
                reason: format!(
                    "tensor '{}' element count {value} does not fit usize",
                    binding.resolved_name
                ),
            })
        })?;

    let payload = match binding.metadata.ggml_type {
        GGML_TYPE_F32 => reader
            .host_tensor_f32_copy_by_name(tensor_name, &binding.metadata.dims)
            .map(WhisperMaterializedTensorPayload::F32),
        GGML_TYPE_F16 => reader
            .host_tensor_f16_bits_by_name(tensor_name, &binding.metadata.dims)
            .map(WhisperMaterializedTensorPayload::F16Bits),
        GGML_TYPE_Q8_0 | GGML_TYPE_Q4_K => {
            reader.host_weight_bytes_by_name(tensor_name).map(|bytes| {
                WhisperMaterializedTensorPayload::Quantized {
                    ggml_type: binding.metadata.ggml_type,
                    bytes,
                }
            })
        }
        _ => {
            return Err(WeightLoadError::UnsupportedTensorType {
                tensor_name: tensor_name.clone(),
                ggml_type: binding.metadata.ggml_type,
                type_name: binding.metadata.type_name.clone(),
            });
        }
    }
    .map_err(|source| WeightLoadError::TensorRead {
        slot: binding.slot.label(),
        tensor_name: tensor_name.clone(),
        source: Box::new(source),
    })?;

    Ok(WhisperMaterializedTensor {
        slot: binding.slot.clone(),
        tensor_name: tensor_name.clone(),
        source_ggml_type: binding.metadata.ggml_type,
        source_dims: binding.metadata.dims.clone(),
        dims: binding.metadata.dims.clone(),
        num_elements,
        payload,
    })
}
