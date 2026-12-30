use super::backend::cstr_lossy;
use super::capabilities::{
    METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS, flash_attn_ext_head_dim_supported_on_backend,
};
use super::execute::map_compute_status;
#[cfg(test)]
use super::outputs::read_tensor_bytes;

use super::{
    F16_WIDTH_BYTES, F32_WIDTH_BYTES, GGML_LSTM_SEQ_MAX_HIDDEN, GgmlCpuGraphBackend,
    GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuTensor, I32_WIDTH_BYTES, NonNull, PhantomData,
    c_int, c_void, ffi, ptr,
};

impl GgmlCpuTensor<'_> {
    pub(super) fn set_accumulation_precision(
        self,
        precision: c_int,
    ) -> Result<(), GgmlCpuGraphError> {
        // SAFETY: the graph owns this live, non-null output during construction.
        if !unsafe { ffi::ggml_prec_set_acc(self.raw.as_ptr(), precision) } {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_prec_set_acc rejected accumulation precision",
            });
        }
        Ok(())
    }
}

impl<'a> GgmlCpuGraphBuilder<'a> {
    #[cfg(test)]
    pub(crate) fn set_f32_1d(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        index: usize,
        value: f32,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let len = self.tensor_len_f32(tensor)?;
        if index >= len {
            return Err(GgmlCpuGraphError::TensorIndexOutOfBounds { index, len });
        }
        let offset =
            index
                .checked_mul(F32_WIDTH_BYTES)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte offset overflow",
                })?;
        unsafe {
            write_tensor_data(
                tensor.raw,
                (&value as *const f32).cast::<c_void>(),
                offset,
                F32_WIDTH_BYTES,
            )?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn get_f32_1d(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        index: usize,
    ) -> Result<f32, GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let len = self.tensor_len_f32(tensor)?;
        if index >= len {
            return Err(GgmlCpuGraphError::TensorIndexOutOfBounds { index, len });
        }
        let offset =
            index
                .checked_mul(F32_WIDTH_BYTES)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte offset overflow",
                })?;
        let mut value = 0.0f32;
        let status = unsafe {
            read_tensor_bytes(
                tensor.raw.as_ptr(),
                (&mut value as *mut f32).cast::<c_void>(),
                offset,
                F32_WIDTH_BYTES,
            )
        };
        map_compute_status(status)?;
        Ok(value)
    }

    pub(crate) fn set_f32_slice(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        values: &[f32],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let expected = values.len().checked_mul(F32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            expected,
            tensor_name,
        )
    }

    pub(crate) fn set_f32_slice_with_offset(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        offset_elements: usize,
        values: &[f32],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let offset_bytes = offset_elements.checked_mul(F32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte offset overflow",
            },
        )?;
        let expected = values.len().checked_mul(F32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            offset_bytes,
            expected,
            tensor_name,
        )
    }

    pub(crate) fn set_f16_bits_slice(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        values: &[u16],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let expected = values.len().checked_mul(F16_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            expected,
            tensor_name,
        )
    }

    pub(crate) fn set_bytes_slice(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        values: &[u8],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            values.len(),
            tensor_name,
        )
    }

    pub(crate) fn set_bytes_slice_with_offset(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        offset_bytes: usize,
        values: &[u8],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            offset_bytes,
            values.len(),
            tensor_name,
        )
    }

    pub(crate) fn set_i32_slice(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        values: &[i32],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        self.ensure_tensor_type(tensor, ffi::GGML_TYPE_I32, "tensor_upload_i32")?;
        let expected = values.len().checked_mul(I32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            expected,
            tensor_name,
        )
    }

    pub(super) fn ensure_can_extend_graph(
        &self,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if self.frozen {
            return Err(GgmlCpuGraphError::GraphFrozenAfterAllocation { step });
        }
        Ok(())
    }

    pub(super) fn ensure_context_tensor_metadata_capacity(
        &self,
        additional_tensors: usize,
        reason: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let required = unsafe { ffi::ggml_tensor_overhead() }
            .checked_mul(additional_tensors)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs { reason })?;
        let used = unsafe { ffi::ggml_used_mem(self.context.as_ptr()) };
        let capacity = unsafe { ffi::ggml_get_mem_size(self.context.as_ptr()) };
        let available = capacity
            .checked_sub(used)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs { reason })?;
        if available < required {
            return Err(GgmlCpuGraphError::UnsupportedInputs { reason });
        }
        Ok(())
    }

    pub(super) fn new_tensor_checked(
        &self,
        raw: *mut c_void,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        NonNull::new(raw)
            .map(|raw| GgmlCpuTensor {
                raw,
                owner_context: Some(self.context),
                _marker: PhantomData,
            })
            .ok_or(GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            })
    }

    fn write_tensor_bytes_checked(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        data_ptr: *const c_void,
        offset_nbytes: usize,
        expected_nbytes: usize,
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let actual_nbytes = self.tensor_nbytes(tensor);
        let end_nbytes = offset_nbytes.checked_add(expected_nbytes).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte range overflow",
            },
        )?;
        if end_nbytes > actual_nbytes {
            return Err(GgmlCpuGraphError::TensorByteRangeOutOfBounds {
                tensor: tensor_name,
                offset: offset_nbytes,
                len: expected_nbytes,
                nbytes: actual_nbytes,
            });
        }
        self.ensure_tensor_contiguous(tensor, "tensor_upload")?;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.refresh_request_collector();
        }
        unsafe {
            write_tensor_data(tensor.raw, data_ptr, offset_nbytes, expected_nbytes)?;
        }
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.input_written(expected_nbytes);
        }
        Ok(())
    }

    pub(super) fn tensor_nbytes(&self, tensor: GgmlCpuTensor<'a>) -> usize {
        unsafe { ffi::ggml_nbytes(tensor.raw.as_ptr()) }
    }

    #[cfg(test)]
    fn tensor_len_f32(&self, tensor: GgmlCpuTensor<'a>) -> Result<usize, GgmlCpuGraphError> {
        let nbytes = self.tensor_nbytes(tensor);
        if !nbytes.is_multiple_of(F32_WIDTH_BYTES) {
            return Err(GgmlCpuGraphError::TensorByteWidthMisaligned { bytes: nbytes });
        }
        Ok(nbytes / F32_WIDTH_BYTES)
    }

    pub(super) fn tensor_nelements(
        &self,
        tensor: GgmlCpuTensor<'a>,
    ) -> Result<usize, GgmlCpuGraphError> {
        let nelements = unsafe { ffi::ggml_nelements(tensor.raw.as_ptr()) };
        usize::try_from(nelements).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "tensor element count exceeds usize boundary",
        })
    }

    pub(super) fn ensure_tensor_contiguous(
        &self,
        tensor: GgmlCpuTensor<'a>,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let is_contiguous = unsafe { ffi::ggml_is_contiguous(tensor.raw.as_ptr()) };
        if !is_contiguous {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: match step {
                    "ggml_reshape_2d" => "reshape_2d requires contiguous input tensor",
                    "ggml_reshape_3d" => "reshape_3d requires contiguous input tensor",
                    "ggml_reshape_4d" => "reshape_4d requires contiguous input tensor",
                    "ggml_view_1d" => "ggml_view_1d requires contiguous input tensor",
                    "ggml_view_2d" => "ggml_view_2d requires contiguous input tensor",
                    "ggml_view_3d" => "ggml_view_3d requires contiguous input tensor",
                    "ggml_view_4d" => "ggml_view_4d requires contiguous input tensor",
                    "ggml_set_rows src" => "ggml_set_rows src requires contiguous input tensor",
                    "ggml_set_rows indices" => {
                        "ggml_set_rows indices requires contiguous input tensor"
                    }
                    "ggml_rope_ext positions" => {
                        "ggml_rope_ext positions requires contiguous input tensor"
                    }
                    "ggml_flash_attn_ext mask" => {
                        "ggml_flash_attn_ext mask requires contiguous input tensor"
                    }
                    "ggml_lstm_seq x" => "ggml_lstm_seq x requires contiguous input tensor",
                    "ggml_lstm_seq w" => "ggml_lstm_seq w requires contiguous input tensor",
                    "ggml_lstm_seq r" => "ggml_lstm_seq r requires contiguous input tensor",
                    "ggml_lstm_seq b" => "ggml_lstm_seq b requires contiguous input tensor",
                    "ggml_cpy src" => "ggml_cpy src requires contiguous tensor",
                    "ggml_cpy dst" => "ggml_cpy dst requires contiguous tensor",
                    _ => "operation requires contiguous input tensor",
                },
            });
        }
        Ok(())
    }

    pub(super) fn ensure_tensor_nelements(
        &self,
        tensor: GgmlCpuTensor<'a>,
        expected_nelements: usize,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let actual_nelements = self.tensor_nelements(tensor)?;
        if actual_nelements != expected_nelements {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: match step {
                    "ggml_reshape_2d" => "reshape_2d target shape element count mismatch",
                    "ggml_reshape_3d" => "reshape_3d target shape element count mismatch",
                    _ => "tensor shape element count mismatch",
                },
            });
        }
        Ok(())
    }

    pub(super) fn ensure_tensor_nelements_at_least(
        &self,
        tensor: GgmlCpuTensor<'a>,
        minimum_nelements: usize,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let actual_nelements = self.tensor_nelements(tensor)?;
        if actual_nelements < minimum_nelements {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: match step {
                    "ggml_view_1d" => "ggml_view_1d span exceeds source tensor elements",
                    "ggml_view_2d" => "ggml_view_2d span exceeds source tensor elements",
                    "ggml_view_3d" => "ggml_view_3d span exceeds source tensor elements",
                    _ => "tensor view span exceeds source tensor elements",
                },
            });
        }
        Ok(())
    }

    fn tensor_layout_prefix(&self, tensor: GgmlCpuTensor<'a>) -> ffi::GgmlTensorLayoutPrefix {
        unsafe { *(tensor.raw.as_ptr() as *const ffi::GgmlTensorLayoutPrefix) }
    }

    /// View the written position axis with the cache's original head strides.
    /// Preserve the native layout, including blocked (Q8) row strides.
    #[cfg(test)]
    pub(crate) fn view_position_prefix(
        &self,
        tensor: GgmlCpuTensor<'a>,
        positions: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("KV position prefix")?;
        self.ensure_tensor_contiguous(tensor, "KV position prefix")?;
        let shape = self.tensor_shape_4d(tensor)?;
        if positions == 0 || positions > shape[1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "KV prefix exceeds arena capacity",
            });
        }
        if positions == shape[1] {
            return Ok(tensor);
        }
        let layout = self.tensor_layout_prefix(tensor);
        let [head, _, heads, slots] = layout.ne;
        let [_, row, plane, slot] = layout.nb;
        // positions <= ne[1], so this narrows a valid i64 tensor dimension.
        let raw = unsafe {
            ffi::ggml_view_4d(
                self.context.as_ptr(),
                tensor.raw.as_ptr(),
                head,
                positions as i64,
                heads,
                slots,
                row,
                plane,
                slot,
                0,
            )
        };
        self.new_tensor_checked(raw, "KV position prefix")
    }

    pub(super) fn tensor_type(&self, tensor: GgmlCpuTensor<'a>) -> i32 {
        self.tensor_layout_prefix(tensor).type_
    }

    pub(super) fn tensor_shape_4d(
        &self,
        tensor: GgmlCpuTensor<'a>,
    ) -> Result<[usize; ffi::GGML_MAX_DIMS], GgmlCpuGraphError> {
        let layout = self.tensor_layout_prefix(tensor);
        let mut shape = [0usize; ffi::GGML_MAX_DIMS];
        for (index, dim) in layout.ne.iter().enumerate() {
            shape[index] =
                usize::try_from(*dim).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor shape dimensions exceed usize boundary",
                })?;
            if shape[index] == 0 {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor shape dimensions must be positive",
                });
            }
        }
        Ok(shape)
    }

    pub(super) fn ensure_tensor_shape_prefix_matches(
        &self,
        tensor: GgmlCpuTensor<'a>,
        expected_prefix: &[usize],
        tensor_name: &str,
    ) -> Result<(), GgmlCpuGraphError> {
        let actual_shape = self.tensor_shape_4d(tensor)?;
        let mut expected_shape = vec![1_usize; ffi::GGML_MAX_DIMS];
        for (index, dim) in expected_prefix.iter().enumerate() {
            if index >= ffi::GGML_MAX_DIMS {
                return Err(GgmlCpuGraphError::TensorUploadShapeMismatch {
                    tensor: tensor_name.to_string(),
                    expected: expected_prefix.to_vec(),
                    actual: actual_shape.to_vec(),
                });
            }
            expected_shape[index] = *dim;
        }

        if actual_shape.as_slice() != expected_shape.as_slice() {
            return Err(GgmlCpuGraphError::TensorUploadShapeMismatch {
                tensor: tensor_name.to_string(),
                expected: expected_prefix.to_vec(),
                actual: actual_shape.to_vec(),
            });
        }
        Ok(())
    }

    pub(super) fn ensure_tensor_type(
        &self,
        tensor: GgmlCpuTensor<'a>,
        expected_type: i32,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        if self.tensor_type(tensor) != expected_type {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: match step {
                    "ggml_mul_mat lhs" => "ggml_mul_mat lhs must be f32",
                    "ggml_mul_mat rhs" => "ggml_mul_mat rhs must be f32",
                    "ggml_add lhs" => "ggml_add lhs must be f32",
                    "ggml_add rhs" => "ggml_add rhs must be f32",
                    "ggml_add_inplace lhs" => "ggml_add_inplace lhs must be f32",
                    "ggml_add_inplace rhs" => "ggml_add_inplace rhs must be f32",
                    "ggml_sub lhs" => "ggml_sub lhs must be f32",
                    "ggml_sub rhs" => "ggml_sub rhs must be f32",
                    "ggml_mul lhs" => "ggml_mul lhs must be f32",
                    "ggml_mul rhs" => "ggml_mul rhs must be f32",
                    "ggml_mul_inplace lhs" => "ggml_mul_inplace lhs must be f32",
                    "ggml_mul_inplace rhs" => "ggml_mul_inplace rhs must be f32",
                    "ggml_div lhs" => "ggml_div lhs must be f32",
                    "ggml_div rhs" => "ggml_div rhs must be f32",
                    "ggml_sqr input" => "ggml_sqr input must be f32",
                    "ggml_sqrt input" => "ggml_sqrt input must be f32",
                    "ggml_log input" => "ggml_log input must be f32",
                    "ggml_scale input" => "ggml_scale input must be f32",
                    "ggml_sum input" => "ggml_sum input must be f32",
                    "ggml_sum_rows input" => "ggml_sum_rows input must be f32",
                    "ggml_mean input" => "ggml_mean input must be f32",
                    "ggml_norm input" => "ggml_norm input must be f32",
                    "ggml_rms_norm input" => "ggml_rms_norm input must be f32",
                    "ggml_softplus input" => "ggml_softplus input must be f32",
                    "ggml_exp input" => "ggml_exp input must be f32",
                    "ggml_silu input" => "ggml_silu input must be f32",
                    "ggml_repeat input" => "ggml_repeat input must be f32",
                    "ggml_repeat target" => "ggml_repeat target must be f32",
                    "ggml_repeat_4d input" => "ggml_repeat_4d input must be f32",
                    "ggml_soft_max input" => "ggml_soft_max input must be f32",
                    "ggml_soft_max_ext input" => "ggml_soft_max_ext input must be f32",
                    "ggml_ssm_conv state_and_input" => "ggml_ssm_conv state_and_input must be f32",
                    "ggml_ssm_conv kernel" => "ggml_ssm_conv kernel must be f32",
                    "ggml_lstm_seq x" => "ggml_lstm_seq x must be f32",
                    "ggml_lstm_seq w" => "ggml_lstm_seq w must be f32",
                    "ggml_lstm_seq r" => "ggml_lstm_seq r must be f32",
                    "ggml_lstm_seq b" => "ggml_lstm_seq b must be f32",
                    "ggml_argmax input" => "ggml_argmax input must be f32",
                    "ggml_top_k input" => "ggml_top_k input must be f32",
                    "ggml_get_rows indices" => "ggml_get_rows indices must be i32",
                    "ggml_set_rows src" => "ggml_set_rows src must be f32",
                    "ggml_set_rows indices" => "ggml_set_rows indices must be i32",
                    "ggml_rope_ext input" => "ggml_rope_ext input must be f32",
                    "ggml_rope_ext positions" => "ggml_rope_ext positions must be i32",
                    "tensor_upload_i32" => "tensor upload expects i32 tensor element type",
                    "ggml_flash_attn_ext q" => "ggml_flash_attn_ext q must be f32",
                    "ggml_flash_attn_ext mask" => "ggml_flash_attn_ext mask must be f16",
                    "compute_output_i32 output" => "compute_output_i32 output must be i32",
                    "weight_upload" => "weight tensor upload type does not match tensor type",
                    _ => "operation requires a specific tensor element type",
                },
            });
        }
        Ok(())
    }

    pub(super) fn ensure_tensor_type_in(
        &self,
        tensor: GgmlCpuTensor<'a>,
        allowed_types: &[i32],
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        if allowed_types.contains(&self.tensor_type(tensor)) {
            return Ok(());
        }
        Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: match step {
                "ggml_mul_mat lhs" => "ggml_mul_mat lhs must be f16/f32/q4_0/q8_0/q4_k",
                "ggml_mul_mat rhs" => "ggml_mul_mat rhs must be f16 or f32",
                "ggml_soft_max_ext mask" => "ggml_soft_max_ext mask must be f16 or f32",
                "ggml_flash_attn_ext k" => "ggml_flash_attn_ext k must be f16, f32, or q8_0",
                "ggml_flash_attn_ext v" => "ggml_flash_attn_ext v must be f16, f32, or q8_0",
                "ggml_get_rows embeddings" => {
                    "ggml_get_rows embeddings must use a supported floating-point or quantized type"
                }
                "ggml_view_1d input" => "ggml_view_1d input type is unsupported",
                "ggml_view_2d input" => "ggml_view_2d input type is unsupported",
                "ggml_view_3d input" => "ggml_view_3d input type is unsupported",
                "ggml_view_4d input" => "ggml_view_4d input type is unsupported",
                "ggml_permute input" => "ggml_permute input type is unsupported",
                "ggml_cast input" => "ggml_cast input type is unsupported",
                "ggml_set_rows dst" => "ggml_set_rows dst must be f16, f32, or q8_0",
                _ => "operation input type is unsupported",
            },
        })
    }

    /// Phase-1 Q8 KV is fail-closed outside CPU/Metal. F16/F32 keep the existing
    /// multi-backend surface; unknown types are rejected by the caller's type list.
    pub(super) fn ensure_kv_element_type_supported_on_backend(
        &self,
        type_: i32,
        op: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        if type_ != ffi::GGML_TYPE_Q8_0 {
            return Ok(());
        }
        let backend = self.backend_kind();
        if matches!(
            backend,
            GgmlCpuGraphBackend::Cpu | GgmlCpuGraphBackend::Metal
        ) {
            return Ok(());
        }
        Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: match op {
                "ggml_flash_attn_ext" => {
                    "ggml_flash_attn_ext q8_0 KV is only supported on CPU/Metal in phase 1"
                }
                "ggml_set_rows" => {
                    "ggml_set_rows q8_0 KV is only supported on CPU/Metal in phase 1"
                }
                _ => "q8_0 KV is only supported on CPU/Metal in phase 1",
            },
        })
    }

    #[allow(dead_code)]
    pub(super) fn ensure_supported_storage_type(
        &self,
        type_: i32,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let supported_quant_type = matches!(
            type_,
            ffi::GGML_TYPE_Q4_0
                | ffi::GGML_TYPE_Q8_0
                | ffi::GGML_TYPE_Q3_K
                | ffi::GGML_TYPE_Q4_K
                | ffi::GGML_TYPE_Q5_K
                | ffi::GGML_TYPE_Q6_K
        ) && ffi::ggml_is_quantized_checked(type_) == Ok(true);
        if matches!(type_, ffi::GGML_TYPE_F16 | ffi::GGML_TYPE_F32) || supported_quant_type {
            return Ok(());
        }
        Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: match step {
                "ggml_cast target" => "ggml_cast target type is unsupported",
                _ => "tensor storage type is unsupported",
            },
        })
    }

    pub(super) fn ensure_tensor_not_transposed(
        &self,
        tensor: GgmlCpuTensor<'a>,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let is_transposed = unsafe { ffi::ggml_is_transposed(tensor.raw.as_ptr()) };
        if is_transposed {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: match step {
                    "ggml_mul_mat lhs" => "ggml_mul_mat lhs must not be transposed",
                    _ => "operation requires non-transposed input tensor",
                },
            });
        }
        Ok(())
    }

    pub(super) fn ensure_tensor_rowwise_contiguous(
        &self,
        tensor: GgmlCpuTensor<'a>,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        if unsafe { ffi::ggml_is_contiguous_rows(tensor.raw.as_ptr()) } {
            return Ok(());
        }
        Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: match step {
                "ggml_set_rows src" => "ggml_set_rows src requires contiguous tensor rows",
                _ => "operation requires contiguous tensor rows",
            },
        })
    }

    pub(super) fn ensure_tensor_contiguous_rows(
        &self,
        tensor: GgmlCpuTensor<'a>,
        step: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let layout = self.tensor_layout_prefix(tensor);
        let element_size = self.element_size_bytes(layout.type_)?;
        let ne = self.tensor_shape_4d(tensor)?;
        let block_size = self.type_block_size(layout.type_)?;
        let expected_nb0 = element_size;
        let expected_nb1 = expected_nb0.checked_mul(ne[0] / block_size).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor stride overflow",
            },
        )?;
        if layout.nb[0] == expected_nb0 && layout.nb[1] == expected_nb1 {
            return Ok(());
        }
        if matches!(
            step,
            "ggml_flash_attn_ext q" | "ggml_flash_attn_ext k" | "ggml_flash_attn_ext v"
        ) && layout.nb[0] == expected_nb0
            && layout.nb[1] >= expected_nb1
            && layout.nb[1].is_multiple_of(expected_nb1)
        {
            return Ok(());
        }
        {
            Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: match step {
                    "ggml_flash_attn_ext q" => "ggml_flash_attn_ext q requires contiguous rows",
                    "ggml_flash_attn_ext k" => "ggml_flash_attn_ext k requires contiguous rows",
                    "ggml_flash_attn_ext v" => "ggml_flash_attn_ext v requires contiguous rows",
                    "ggml_backend_tensor_set_2d" => {
                        "ggml_backend_tensor_set_2d requires contiguous tensor rows"
                    }
                    _ => "operation requires contiguous tensor rows",
                },
            })
        }
    }

    fn type_block_size(&self, type_: i32) -> Result<usize, GgmlCpuGraphError> {
        let block_size = usize::try_from(ffi::ggml_blck_size_checked(type_).map_err(|error| {
            GgmlCpuGraphError::InvalidGgmlType {
                ggml_type: error.raw,
                tensor: String::from("(unknown)"),
            }
        })?)
        .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "tensor block size exceeds usize boundary",
        })?;
        if block_size == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor block size must be positive",
            });
        }
        Ok(block_size)
    }

    pub(super) fn element_size_bytes(&self, type_: i32) -> Result<usize, GgmlCpuGraphError> {
        let size = ffi::ggml_type_size_checked(type_).map_err(|error| {
            GgmlCpuGraphError::InvalidGgmlType {
                ggml_type: error.raw,
                tensor: String::from("(unknown)"),
            }
        })?;
        if size == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor element byte width must be positive",
            });
        }
        Ok(size)
    }

    pub(super) fn ensure_can_mul_mat(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let lhs_shape = self.tensor_shape_4d(lhs)?;
        let rhs_shape = self.tensor_shape_4d(rhs)?;
        if lhs_shape[0] != rhs_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_mul_mat lhs.ne0 must equal rhs.ne0",
            });
        }
        if rhs_shape[2] % lhs_shape[2] != 0 || rhs_shape[3] % lhs_shape[3] != 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_mul_mat batch dims are not broadcast-compatible",
            });
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn ensure_cpy_compatible(
        &self,
        src: GgmlCpuTensor<'a>,
        dst: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let src_shape = self.tensor_shape_4d(src)?;
        let dst_shape = self.tensor_shape_4d(dst)?;
        if src_shape != dst_shape {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_cpy requires src and dst shape match",
            });
        }
        let src_type = self.tensor_type(src);
        let dst_type = self.tensor_type(dst);
        let supported_type_pair = src_type == dst_type
            || (src_type == ffi::GGML_TYPE_F32 && dst_type == ffi::GGML_TYPE_F16)
            || (src_type == ffi::GGML_TYPE_F16 && dst_type == ffi::GGML_TYPE_F32);
        if !supported_type_pair {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_cpy supports matching types or f32/f16 conversion",
            });
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn ensure_set_rows_compatible(
        &self,
        dst: GgmlCpuTensor<'a>,
        src: GgmlCpuTensor<'a>,
        row_indices: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let dst_shape = self.tensor_shape_4d(dst)?;
        let src_shape = self.tensor_shape_4d(src)?;
        let indices_shape = self.tensor_shape_4d(row_indices)?;
        if src_shape[0] != dst_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_set_rows src.ne0 must equal dst.ne0",
            });
        }
        if src_shape[1] != indices_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_set_rows indices.ne0 must equal src.ne1",
            });
        }
        if src_shape[2] != dst_shape[2] || src_shape[3] != dst_shape[3] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_set_rows source and destination batch dims must match",
            });
        }
        if indices_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_set_rows indices.ne3 must equal 1",
            });
        }
        if dst_shape[2] % indices_shape[1] != 0 || dst_shape[3] % indices_shape[2] != 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_set_rows indices batch dims are not broadcast-compatible",
            });
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn ensure_rope_ext_compatible(
        &self,
        input: GgmlCpuTensor<'a>,
        positions: GgmlCpuTensor<'a>,
        n_dims: usize,
    ) -> Result<(), GgmlCpuGraphError> {
        let input_shape = self.tensor_shape_4d(input)?;
        let position_shape = self.tensor_shape_4d(positions)?;
        if n_dims > input_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext n_dims must be <= input.ne0",
            });
        }
        if input_shape[2] != position_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext positions.ne0 must equal input.ne2",
            });
        }
        if position_shape[1] != 1 || position_shape[2] != 1 || position_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext positions must be a 1d tensor",
            });
        }
        Ok(())
    }

    pub(super) fn ensure_soft_max_ext_mask_compatible(
        &self,
        input: GgmlCpuTensor<'a>,
        mask: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let input_shape = self.tensor_shape_4d(input)?;
        let mask_shape = self.tensor_shape_4d(mask)?;
        if mask_shape[0] != input_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_soft_max_ext mask.ne0 must equal input.ne0",
            });
        }
        if mask_shape[1] < input_shape[1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_soft_max_ext mask.ne1 must be >= input.ne1",
            });
        }
        if input_shape[2] % mask_shape[2] != 0 || input_shape[3] % mask_shape[3] != 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_soft_max_ext mask batch dims are not broadcast-compatible",
            });
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn ensure_ssm_conv_compatible(
        &self,
        state_and_input: GgmlCpuTensor<'a>,
        kernel: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let state_shape = self.tensor_shape_4d(state_and_input)?;
        let kernel_shape = self.tensor_shape_4d(kernel)?;
        if state_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_ssm_conv state_and_input must be a 3d tensor",
            });
        }
        if kernel_shape[2] != 1 || kernel_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_ssm_conv kernel must be a 2d tensor",
            });
        }
        if state_shape[1] != kernel_shape[1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_ssm_conv state_and_input.ne1 must equal kernel.ne1",
            });
        }

        let history =
            kernel_shape[0]
                .checked_sub(1)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_ssm_conv kernel.ne0 must be positive",
                })?;
        let n_tokens =
            state_shape[0]
                .checked_sub(history)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_ssm_conv state_and_input.ne0 is shorter than kernel history",
                })?;
        if n_tokens == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_ssm_conv requires at least one output token",
            });
        }
        let expected_state_time =
            history
                .checked_add(n_tokens)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_ssm_conv state_and_input time dimension overflows usize",
                })?;
        if state_shape[0] != expected_state_time {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_ssm_conv state_and_input.ne0 must equal kernel.ne0 - 1 + n_tokens",
            });
        }
        Ok(())
    }

    pub(super) fn ensure_lstm_seq_compatible(
        &self,
        x: GgmlCpuTensor<'a>,
        w: GgmlCpuTensor<'a>,
        r: GgmlCpuTensor<'a>,
        b: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let x_shape = self.tensor_shape_4d(x)?;
        let w_shape = self.tensor_shape_4d(w)?;
        let r_shape = self.tensor_shape_4d(r)?;
        let b_shape = self.tensor_shape_4d(b)?;

        if x_shape[0] == 0 || x_shape[1] == 0 || x_shape[2] == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq x dimensions must be nonzero",
            });
        }
        if x_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq x must be a 3d tensor",
            });
        }
        if w_shape[2] != 1 || w_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq w must be a 2d tensor",
            });
        }
        if r_shape[2] != 1 || r_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq r must be a 2d tensor",
            });
        }
        if b_shape[1] != 1 || b_shape[2] != 1 || b_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq b must be a 1d tensor",
            });
        }
        if x_shape[0] > i32::MAX as usize {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq x.ne0 exceeds ggml int boundary",
            });
        }
        if w_shape[0] != x_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq w.ne0 must equal x.ne0",
            });
        }
        if w_shape[1] % 4 != 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq w.ne1 must be divisible by 4",
            });
        }

        let hidden = w_shape[1] / 4;
        if !(1..=GGML_LSTM_SEQ_MAX_HIDDEN).contains(&hidden) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq hidden size must be in 1..=256",
            });
        }
        let gate_width = hidden
            .checked_mul(4)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq gate width overflows usize",
            })?;
        let recurrent_bias_width =
            gate_width
                .checked_mul(2)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_lstm_seq recurrent bias width overflows usize",
                })?;
        let workspace_width =
            hidden
                .checked_mul(5)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_lstm_seq workspace width overflows usize",
                })?;

        if r_shape != [hidden, gate_width, 1, 1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq r must have shape [hidden, 4 * hidden]",
            });
        }
        if b_shape[0] != gate_width && b_shape[0] != recurrent_bias_width {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_lstm_seq b must have shape [4 * hidden] or [8 * hidden]",
            });
        }
        for dimensions in [
            [x_shape[0], x_shape[1], x_shape[2]],
            [hidden, x_shape[1], x_shape[2]],
            [workspace_width, x_shape[2], 1],
        ] {
            ensure_lstm_f32_extent(dimensions)?;
        }
        Ok(())
    }

    pub(super) fn ensure_flash_attn_ext_compatible(
        &self,
        q: GgmlCpuTensor<'a>,
        k: GgmlCpuTensor<'a>,
        v: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_can_mul_mat(k, q)?;

        let q_shape = self.tensor_shape_4d(q)?;
        let k_shape = self.tensor_shape_4d(k)?;
        let v_shape = self.tensor_shape_4d(v)?;

        if q_shape[3] != k_shape[3] || q_shape[3] != v_shape[3] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext q/k/v ne3 dimensions must match",
            });
        }
        if k_shape[1] != v_shape[1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext k/v ne1 dimensions must match",
            });
        }
        if k_shape[2] != v_shape[2] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext k/v ne2 dimensions must match",
            });
        }
        Ok(())
    }

    pub(super) fn ensure_flash_attn_ext_mask_compatible(
        &self,
        q: GgmlCpuTensor<'a>,
        mask: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let q_shape = self.tensor_shape_4d(q)?;
        let mask_shape = self.tensor_shape_4d(mask)?;
        if q_shape[2] % mask_shape[2] != 0 || q_shape[3] % mask_shape[3] != 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext mask batch dims are not broadcast-compatible",
            });
        }
        Ok(())
    }

    pub(super) fn ensure_flash_attn_rel_pos_compatible(
        &self,
        q_u: GgmlCpuTensor<'a>,
        q_v: GgmlCpuTensor<'a>,
        k: GgmlCpuTensor<'a>,
        r: GgmlCpuTensor<'a>,
        v: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_can_mul_mat(k, q_u)?;
        self.ensure_can_mul_mat(r, q_v)?;

        let q_u_shape = self.tensor_shape_4d(q_u)?;
        let q_v_shape = self.tensor_shape_4d(q_v)?;
        let k_shape = self.tensor_shape_4d(k)?;
        let r_shape = self.tensor_shape_4d(r)?;
        let v_shape = self.tensor_shape_4d(v)?;

        if q_u_shape != q_v_shape {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos q_u/q_v shapes must match",
            });
        }
        if q_u_shape[0] != k_shape[0] || q_u_shape[0] != r_shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos head dims must match across q/k/r",
            });
        }
        if k_shape[1] != v_shape[1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos k/v sequence lengths must match",
            });
        }
        if k_shape[2] != v_shape[2] || k_shape[2] != r_shape[2] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos k/v/r head counts must match",
            });
        }
        if q_u_shape[3] != k_shape[3] || q_u_shape[3] != v_shape[3] || q_u_shape[3] != r_shape[3] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos batch dims must match",
            });
        }
        if q_u_shape[2] % k_shape[2] != 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos query heads must be a multiple of kv heads",
            });
        }
        let nq = q_u_shape[1];
        let nk = k_shape[1];
        let expected_nr = nq
            .checked_add(nk)
            .and_then(|value| value.checked_sub(1))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos relative length overflow",
            })?;
        if r_shape[1] != expected_nr {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos r length must equal Nq + Nk - 1",
            });
        }
        Ok(())
    }

    pub(super) fn ensure_flash_attn_rel_pos_mask_compatible(
        &self,
        q_u: GgmlCpuTensor<'a>,
        k: GgmlCpuTensor<'a>,
        mask: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let q_shape = self.tensor_shape_4d(q_u)?;
        let k_shape = self.tensor_shape_4d(k)?;
        let mask_shape = self.tensor_shape_4d(mask)?;
        if mask_shape[0] < k_shape[1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos mask.ne0 must cover key sequence",
            });
        }
        if q_shape[2] % mask_shape[2] != 0 || q_shape[3] % mask_shape[3] != 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos mask batch dims are not broadcast-compatible",
            });
        }
        Ok(())
    }

    /// Metal's `GGML_OP_FLASH_ATTN_EXT` support check only accepts a fixed
    /// whitelist of head sizes (`METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS`).
    /// Building the op with an unsupported head_dim on Metal degrades into a
    /// backend-scheduler fallback or, on some ggml versions, an assert deep in
    /// the Metal kernel dispatch. Fail closed here with a typed error instead,
    /// so callers (e.g. a future encoder with head_dim 36/52 such as
    /// moonshine) can catch it and fall back to the naive attention path.
    pub(super) fn ensure_flash_attn_ext_metal_head_dim_supported(
        &self,
        q: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        let head_dim = self.tensor_shape_4d(q)?[0];
        if flash_attn_ext_head_dim_supported_on_backend(self.backend_kind, head_dim) {
            return Ok(());
        }
        Err(GgmlCpuGraphError::FlashAttnExtUnsupportedMetalHeadDim {
            head_dim,
            supported: METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS,
        })
    }

    pub(super) fn validate_permute_axes(
        &self,
        axis0: i32,
        axis1: i32,
        axis2: i32,
        axis3: i32,
    ) -> Result<(), GgmlCpuGraphError> {
        let axes = [axis0, axis1, axis2, axis3];
        let mut seen = [false; 4];
        for axis in axes {
            if !(0..=3).contains(&axis) {
                return Err(GgmlCpuGraphError::InvalidPermuteAxes {
                    axis0,
                    axis1,
                    axis2,
                    axis3,
                });
            }
            let axis =
                usize::try_from(axis).map_err(|_| GgmlCpuGraphError::InvalidPermuteAxes {
                    axis0,
                    axis1,
                    axis2,
                    axis3,
                })?;
            if seen[axis] {
                return Err(GgmlCpuGraphError::InvalidPermuteAxes {
                    axis0,
                    axis1,
                    axis2,
                    axis3,
                });
            }
            seen[axis] = true;
        }
        Ok(())
    }
}

pub(super) fn checked_dim_to_i64(value: usize) -> Result<i64, GgmlCpuGraphError> {
    if value == 0 {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "tensor shape dimensions must be positive",
        });
    }
    i64::try_from(value).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
        reason: "tensor length exceeds ggml int64 shape boundary",
    })
}

fn ensure_lstm_f32_extent(dimensions: [usize; 3]) -> Result<(), GgmlCpuGraphError> {
    let elements = dimensions
        .into_iter()
        .try_fold(1usize, |product, dimension| {
            product
                .checked_mul(dimension)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_lstm_seq tensor extent exceeds ggml allocation boundary",
                })
        })?;
    if elements > i64::MAX as usize || elements.checked_mul(F32_WIDTH_BYTES).is_none() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_lstm_seq tensor extent exceeds ggml allocation boundary",
        });
    }
    Ok(())
}

pub(super) fn ggml_type_name_lossy(type_: c_int) -> String {
    match ffi::ggml_type_name_checked(type_) {
        Ok(ptr) => cstr_lossy(ptr),
        Err(_) => format!("unknown-ggml-type-{type_}"),
    }
}

pub(super) unsafe fn write_tensor_data(
    tensor: NonNull<c_void>,
    data_ptr: *const c_void,
    offset: usize,
    actual_nbytes: usize,
) -> Result<(), GgmlCpuGraphError> {
    let layout = unsafe { *(tensor.as_ptr() as *const ffi::GgmlTensorLayoutPrefix) };
    if !layout.buffer.is_null() && unsafe { ffi::ggml_backend_buffer_is_host(layout.buffer) } {
        let dst = unsafe { ffi::ggml_get_data(tensor.as_ptr()) };
        if !dst.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(
                    data_ptr.cast::<u8>(),
                    dst.cast::<u8>().add(offset),
                    actual_nbytes,
                );
            }
            return Ok(());
        }
    }
    let status =
        unsafe { ffi::ggml_backend_tensor_set(tensor.as_ptr(), data_ptr, offset, actual_nbytes) };
    map_compute_status(status)
}
