#[cfg(test)]
use super::GgufWeightTensorPayload;
#[cfg(test)]
use super::c_void;
use super::capabilities::flash_attn_ext_head_dim_supported_on_backend;
#[cfg(target_os = "macos")]
use super::ggml_prec_set_src;
use super::tensor::checked_dim_to_i64;
#[cfg(test)]
use super::tensor::write_tensor_data;
use super::weights::validate_direct_matmul_weight_type;
use super::{
    F32_WIDTH_BYTES, GgmlBackendCapabilities, GgmlCpuGraphBackend, GgmlCpuGraphBuilder,
    GgmlCpuGraphError, GgmlCpuTensor, c_int, ffi, ptr,
};

/// Accumulation contract for `ggml_flash_attn_ext`.
///
/// `Default` preserves each backend's fastest validated implementation. `F32`
/// requests ggml's cross-backend high-precision contract for numerically
/// sensitive attention calls; backends remain responsible for implementing
/// that contract or failing their support check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GgmlFlashAttentionPrecision {
    #[default]
    Default,
    F32,
}

/// Accumulation contract for `ggml_mul_mat`.
///
/// `Default` preserves the backend's fastest validated implementation. `F32`
/// requests ggml's explicit full-precision accumulation contract for
/// numerically sensitive weighted projections. Families must select this from
/// typed execution policy; the shared graph layer never guesses from model ids.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum GgmlMatmulPrecision {
    #[default]
    Default,
    F32,
}

impl GgmlFlashAttentionPrecision {
    const fn ffi_value(self) -> c_int {
        match self {
            Self::Default => ffi::GGML_PREC_UNDEFINED,
            Self::F32 => ffi::GGML_PREC_F32,
        }
    }
}

pub(super) fn mul_mat_requires_f32_precision_to_preserve_range(
    capabilities: GgmlBackendCapabilities,
    lhs_type: i32,
    rhs_type: i32,
) -> bool {
    capabilities.f16_lhs_f32_rhs_mul_mat_requires_f32_precision()
        && lhs_type == ffi::GGML_TYPE_F16
        && rhs_type == ffi::GGML_TYPE_F32
}

/// Gate layout used by a fused LSTM sequence. This domain type deliberately
/// hides ggml's C enum from model graph code; the FFI conversion is explicit at
/// the checked boundary below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum GgmlLstmGateOrder {
    Iofc,
    Ifgo,
}

impl GgmlLstmGateOrder {
    const fn as_ffi(self) -> c_int {
        match self {
            Self::Iofc => ffi::GGML_LSTM_GATE_ORDER_IOFC,
            Self::Ifgo => ffi::GGML_LSTM_GATE_ORDER_IFGO,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlCpuBinaryOp {
    Add,
    Mul,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GgmlRopeExtParams {
    pub n_dims: usize,
    pub mode: i32,
    pub n_ctx_orig: i32,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

#[allow(dead_code)]
impl GgmlRopeExtParams {
    pub(crate) fn qwen_neox(
        n_dims: usize,
        n_ctx_orig: usize,
        rope_theta: f32,
    ) -> Result<Self, GgmlCpuGraphError> {
        let n_ctx_orig =
            i32::try_from(n_ctx_orig).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext n_ctx_orig exceeds ggml int boundary",
            })?;
        Ok(Self {
            n_dims,
            mode: ffi::GGML_ROPE_TYPE_NEOX,
            n_ctx_orig,
            freq_base: rope_theta,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        })
    }

    /// GPT-J / interleaved (HF `repeat_interleave(2)`) partial RoPE.
    ///
    /// `n_dims` is the rotary dimension count (`int(head_dim * partial_rotary_factor)`),
    /// which may be smaller than the head dimension; ggml rotates the leading `n_dims`
    /// of every head and passes the remaining tail through unrotated. This matches the
    /// Moonshine encoder/decoder partial rotary embedding.
    pub(crate) fn moonshine_gptj(
        n_dims: usize,
        n_ctx_orig: usize,
        rope_theta: f32,
    ) -> Result<Self, GgmlCpuGraphError> {
        let n_ctx_orig =
            i32::try_from(n_ctx_orig).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext n_ctx_orig exceeds ggml int boundary",
            })?;
        Ok(Self {
            n_dims,
            mode: ffi::GGML_ROPE_TYPE_NORMAL,
            n_ctx_orig,
            freq_base: rope_theta,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        })
    }
}

impl<'a> GgmlCpuGraphBuilder<'a> {
    pub(crate) fn backend_kind(&self) -> GgmlCpuGraphBackend {
        self.backend_kind
    }

    pub(crate) fn new_tensor_1d_f32(
        &self,
        len: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_new_tensor_1d")?;
        let len_i64 = checked_dim_to_i64(len)?;
        let raw =
            unsafe { ffi::ggml_new_tensor_1d(self.context.as_ptr(), ffi::GGML_TYPE_F32, len_i64) };
        self.new_tensor_checked(raw, tensor_name)
    }

    pub(crate) fn new_tensor_2d_f32(
        &self,
        ne0: usize,
        ne1: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.new_tensor_2d_typed(ne0, ne1, ffi::GGML_TYPE_F32, tensor_name)
    }

    pub(crate) fn new_tensor_2d_typed(
        &self,
        ne0: usize,
        ne1: usize,
        ggml_type: i32,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_new_tensor_2d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let raw =
            unsafe { ffi::ggml_new_tensor_2d(self.context.as_ptr(), ggml_type, ne0_i64, ne1_i64) };
        self.new_tensor_checked(raw, tensor_name)
    }

    pub(crate) fn new_matmul_weight_2d_typed(
        &self,
        ne0: usize,
        ne1: usize,
        ggml_type: i32,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        if self.scheduler.is_none() {
            validate_direct_matmul_weight_type(self.backend, ggml_type, tensor_name)?;
        }
        self.new_tensor_2d_typed(ne0, ne1, ggml_type, tensor_name)
    }

    pub(crate) fn new_tensor_4d_f32(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.new_tensor_4d_typed(ne0, ne1, ne2, ne3, ffi::GGML_TYPE_F32, tensor_name)
    }

    pub(crate) fn new_tensor_4d_f16(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.new_tensor_4d_typed(ne0, ne1, ne2, ne3, ffi::GGML_TYPE_F16, tensor_name)
    }

    pub(crate) fn new_tensor_4d_i32(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.new_tensor_4d_typed(ne0, ne1, ne2, ne3, ffi::GGML_TYPE_I32, tensor_name)
    }

    pub(crate) fn new_tensor_4d_typed(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        ggml_type: i32,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_new_tensor_4d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let ne3_i64 = checked_dim_to_i64(ne3)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_4d(
                self.context.as_ptr(),
                ggml_type,
                ne0_i64,
                ne1_i64,
                ne2_i64,
                ne3_i64,
            )
        };
        self.new_tensor_checked(raw, tensor_name)
    }

    pub(crate) fn new_tensor_1d_i32(
        &self,
        len: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_new_tensor_1d")?;
        let len_i64 = checked_dim_to_i64(len)?;
        let raw =
            unsafe { ffi::ggml_new_tensor_1d(self.context.as_ptr(), ffi::GGML_TYPE_I32, len_i64) };
        self.new_tensor_checked(raw, tensor_name)
    }

    pub(crate) fn new_tensor_3d_f32(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_new_tensor_3d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_3d(
                self.context.as_ptr(),
                ffi::GGML_TYPE_F32,
                ne0_i64,
                ne1_i64,
                ne2_i64,
            )
        };
        self.new_tensor_checked(raw, tensor_name)
    }

    #[cfg(test)]
    pub(crate) fn new_tensor_1d_f16(
        &self,
        len: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_new_tensor_1d")?;
        let len_i64 = checked_dim_to_i64(len)?;
        let raw =
            unsafe { ffi::ggml_new_tensor_1d(self.context.as_ptr(), ffi::GGML_TYPE_F16, len_i64) };
        self.new_tensor_checked(raw, tensor_name)
    }

    pub(crate) fn new_tensor_3d_f16(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_new_tensor_3d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_3d(
                self.context.as_ptr(),
                ffi::GGML_TYPE_F16,
                ne0_i64,
                ne1_i64,
                ne2_i64,
            )
        };
        self.new_tensor_checked(raw, tensor_name)
    }

    pub(crate) fn new_tensor_2d_f16(
        &self,
        ne0: usize,
        ne1: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.new_tensor_2d_typed(ne0, ne1, ffi::GGML_TYPE_F16, tensor_name)
    }

    #[cfg(test)]
    pub(crate) fn set_weight_tensor_from_payload(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
        payload: &GgufWeightTensorPayload<'_>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let tensor_name = payload.metadata.name.clone();
        let expected_type = payload.element_type.ggml_type();
        self.ensure_tensor_type(tensor, expected_type, "weight_upload")?;
        self.ensure_tensor_shape_prefix_matches(tensor, &payload.dims, &tensor_name)?;
        let actual_num_elements = self.tensor_nelements(tensor)?;
        if actual_num_elements != payload.num_elements {
            return Err(GgmlCpuGraphError::TensorUploadElementCountMismatch {
                tensor: tensor_name,
                expected: payload.num_elements,
                actual: actual_num_elements,
            });
        }
        let actual_nbytes = self.tensor_nbytes(tensor);
        let expected_nbytes = payload.bytes.len();
        if actual_nbytes != expected_nbytes {
            return Err(GgmlCpuGraphError::TensorUploadByteSizeMismatch {
                tensor: payload.metadata.name.clone(),
                expected: expected_nbytes,
                actual: actual_nbytes,
            });
        }
        let contiguous = unsafe { ffi::ggml_is_contiguous(tensor.raw.as_ptr()) };
        if !contiguous {
            return Err(GgmlCpuGraphError::TensorUploadRequiresContiguous {
                tensor: payload.metadata.name.clone(),
            });
        }
        unsafe {
            write_tensor_data(
                tensor.raw,
                payload.bytes.as_ptr().cast::<c_void>(),
                0,
                actual_nbytes,
            )?;
        }
        Ok(())
    }

    pub(crate) fn set_input(&mut self, tensor: GgmlCpuTensor<'a>) -> Result<(), GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_set_input")?;
        unsafe { ffi::ggml_set_input(tensor.raw.as_ptr()) };
        Ok(())
    }

    pub(crate) fn set_output(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_set_output")?;
        self.preserve_output_storage(tensor);
        self.declared_output_tensors
            .insert(tensor.raw.as_ptr() as usize);
        Ok(())
    }

    pub(super) fn preserve_output_storage(&self, tensor: GgmlCpuTensor<'a>) {
        // External arenas/loaded weights are pinned by their Rust owners and
        // may be shared across graph threads. Do not mutate their metadata.
        if tensor.owner_context != Some(self.context) {
            return;
        }
        let mut raw = tensor.raw.as_ptr();
        while !raw.is_null() {
            // ggml's liveness allocator frees a consumed view's storage owner
            // independently of the view's OUTPUT flag. Keep that allocation
            // alive through readback too, without copying the output payload.
            // These pointers belong to the live graph; ggml view chains are
            // acyclic and terminate at the owning tensor.
            unsafe {
                let layout = raw.cast::<ffi::GgmlTensorAllocPrefix>();
                if raw != tensor.raw.as_ptr()
                    && (!(*layout).buffer.is_null() || !(*layout).data.is_null())
                {
                    break;
                }
                let view_src = (*layout).view_src;
                // ggml_set_output now walks the entire view chain, including
                // shared weights. Mark only this graph-owned tensor and let
                // the ownership check above stop at the external boundary.
                (*layout).flags |= ffi::GGML_TENSOR_FLAG_OUTPUT;
                raw = view_src;
            }
        }
    }

    pub(crate) fn add(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_add")?;
        self.ensure_tensor_type(lhs, ffi::GGML_TYPE_F32, "ggml_add lhs")?;
        self.ensure_tensor_type(rhs, ffi::GGML_TYPE_F32, "ggml_add rhs")?;
        let can_repeat = unsafe { ffi::ggml_can_repeat(rhs.raw.as_ptr(), lhs.raw.as_ptr()) };
        if !can_repeat {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_add rhs cannot broadcast to lhs shape",
            });
        }
        let raw =
            unsafe { ffi::ggml_add(self.context.as_ptr(), lhs.raw.as_ptr(), rhs.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_add")
    }

    #[allow(dead_code)]
    pub(crate) fn sub(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_sub")?;
        self.ensure_tensor_type(lhs, ffi::GGML_TYPE_F32, "ggml_sub lhs")?;
        self.ensure_tensor_type(rhs, ffi::GGML_TYPE_F32, "ggml_sub rhs")?;
        let can_repeat = unsafe { ffi::ggml_can_repeat(rhs.raw.as_ptr(), lhs.raw.as_ptr()) };
        if !can_repeat {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_sub rhs cannot broadcast to lhs shape",
            });
        }
        let raw =
            unsafe { ffi::ggml_sub(self.context.as_ptr(), lhs.raw.as_ptr(), rhs.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_sub")
    }

    pub(crate) fn mul(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_mul")?;
        self.ensure_tensor_type(lhs, ffi::GGML_TYPE_F32, "ggml_mul lhs")?;
        self.ensure_tensor_type(rhs, ffi::GGML_TYPE_F32, "ggml_mul rhs")?;
        let can_repeat = unsafe { ffi::ggml_can_repeat(rhs.raw.as_ptr(), lhs.raw.as_ptr()) };
        if !can_repeat {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_mul rhs cannot broadcast to lhs shape",
            });
        }
        let raw =
            unsafe { ffi::ggml_mul(self.context.as_ptr(), lhs.raw.as_ptr(), rhs.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_mul")
    }

    #[allow(dead_code)]
    pub(crate) fn div(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_div")?;
        self.ensure_tensor_type(lhs, ffi::GGML_TYPE_F32, "ggml_div lhs")?;
        self.ensure_tensor_type(rhs, ffi::GGML_TYPE_F32, "ggml_div rhs")?;
        let can_repeat = unsafe { ffi::ggml_can_repeat(rhs.raw.as_ptr(), lhs.raw.as_ptr()) };
        if !can_repeat {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_div rhs cannot broadcast to lhs shape",
            });
        }
        let raw =
            unsafe { ffi::ggml_div(self.context.as_ptr(), lhs.raw.as_ptr(), rhs.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_div")
    }

    #[allow(dead_code)]
    pub(crate) fn sqr(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_sqr")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_sqr input")?;
        let raw = unsafe { ffi::ggml_sqr(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_sqr")
    }

    #[allow(dead_code)]
    pub(crate) fn sqrt(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_sqrt")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_sqrt input")?;
        let raw = unsafe { ffi::ggml_sqrt(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_sqrt")
    }

    pub(crate) fn abs(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_abs")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_abs input")?;
        let raw = unsafe { ffi::ggml_abs(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_abs")
    }

    #[allow(dead_code)]
    pub(crate) fn log(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_log")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_log input")?;
        let raw = unsafe { ffi::ggml_log(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_log")
    }

    pub(crate) fn sin(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_sin")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_sin input")?;
        let raw = unsafe { ffi::ggml_sin(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_sin")
    }

    pub(crate) fn cos(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_cos")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_cos input")?;
        let raw = unsafe { ffi::ggml_cos(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_cos")
    }

    pub(crate) fn mul_mat(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.mul_mat_impl(lhs, rhs, false)
    }

    /// Multiply contiguous F32 values by the masked probabilities of one token.
    /// The query heads for each KV head occupy adjacent blocks. View them as
    /// columns so each KV head gets a strided product without duplicating KV.
    pub(crate) fn mul_mat_grouped_values(
        &self,
        values: GgmlCpuTensor<'a>,
        probabilities: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        if !self.backend_capabilities.prefer_strided_gqa
            || self.tensor_type(values) != ffi::GGML_TYPE_F32
            || self.tensor_type(probabilities) != ffi::GGML_TYPE_F32
        {
            return self.mul_mat(values, probabilities);
        }
        let [span, rows, kv_heads, a] = self.tensor_shape_4d(values)?;
        let [_, queries, heads, b] = self.tensor_shape_4d(probabilities)?;
        // Even spans already admit the vector kernel. Keep prefill unchanged:
        // a different GEMM layout there can perturb quantized decoder logits.
        if queries != 1 || span.is_multiple_of(2) || heads == kv_heads || a != 1 || b != 1 {
            return self.mul_mat(values, probabilities);
        }
        self.ensure_can_mul_mat(values, probabilities)?;
        let grouped = self.reshape_3d(probabilities, span, heads / kv_heads, kv_heads)?;
        let product = self.mul_mat(values, grouped)?;
        self.reshape_3d(product, rows, 1, heads)
    }

    /// The accumulator setting alone does not prevent Metal from staging both
    /// F32 operands as half in its tiled matrix kernel. On macOS, source 1
    /// selects the full-width variant for an F32 x F32 product; the marker is
    /// only read by the statically linked Apple Metal backend.
    pub(crate) fn mul_mat_f32(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_tensor_type(lhs, ffi::GGML_TYPE_F32, "F32 projection lhs")?;
        self.ensure_tensor_type(rhs, ffi::GGML_TYPE_F32, "F32 projection rhs")?;
        let output = self.mul_mat_with_precision(lhs, rhs, GgmlMatmulPrecision::F32)?;
        #[cfg(target_os = "macos")]
        {
            // SAFETY: output is a live MUL_MAT; 1 is its supported source index.
            if !unsafe { ggml_prec_set_src(output.raw.as_ptr(), ffi::GGML_PREC_F32, 1) } {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_prec_set_src rejected F32 source precision",
                });
            }
        }
        Ok(output)
    }

    pub(crate) fn mul_mat_with_precision(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
        precision: GgmlMatmulPrecision,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.mul_mat_impl(lhs, rhs, precision == GgmlMatmulPrecision::F32)
    }

    /// Preserve the F32 activation range on both sides of an F16 matmul.
    /// CUDA-like kernels may narrow the RHS or store a temporary F16 output.
    /// The backend policy keeps the default on CPU, Metal and Vulkan.
    pub(crate) fn mul_mat_preserving_f32_range(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        let force_f32 = mul_mat_requires_f32_precision_to_preserve_range(
            self.backend_capabilities,
            self.tensor_type(lhs),
            self.tensor_type(rhs),
        );
        self.mul_mat_impl(lhs, rhs, force_f32)
    }

    fn mul_mat_impl(
        &self,
        lhs: GgmlCpuTensor<'a>,
        rhs: GgmlCpuTensor<'a>,
        force_f32: bool,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_mul_mat")?;
        self.ensure_tensor_type_in(
            lhs,
            &[
                ffi::GGML_TYPE_F16,
                ffi::GGML_TYPE_F32,
                ffi::GGML_TYPE_Q4_0,
                ffi::GGML_TYPE_Q8_0,
                ffi::GGML_TYPE_Q3_K,
                ffi::GGML_TYPE_Q4_K,
                ffi::GGML_TYPE_Q5_K,
                ffi::GGML_TYPE_Q6_K,
            ],
            "ggml_mul_mat lhs",
        )?;
        self.ensure_tensor_type_in(
            rhs,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32],
            "ggml_mul_mat rhs",
        )?;
        self.ensure_tensor_not_transposed(lhs, "ggml_mul_mat lhs")?;
        self.ensure_can_mul_mat(lhs, rhs)?;
        let raw =
            unsafe { ffi::ggml_mul_mat(self.context.as_ptr(), lhs.raw.as_ptr(), rhs.raw.as_ptr()) };
        let output = self.new_tensor_checked(raw, "ggml_mul_mat")?;
        if force_f32 {
            output.set_accumulation_precision(ffi::GGML_PREC_F32)?;
        }
        Ok(output)
    }

    pub(crate) fn get_rows(
        &self,
        embeddings: GgmlCpuTensor<'a>,
        row_indices: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_get_rows")?;
        self.ensure_tensor_type_in(
            embeddings,
            &[
                ffi::GGML_TYPE_F16,
                ffi::GGML_TYPE_F32,
                ffi::GGML_TYPE_Q4_0,
                ffi::GGML_TYPE_Q8_0,
                ffi::GGML_TYPE_Q3_K,
                ffi::GGML_TYPE_Q4_K,
                ffi::GGML_TYPE_Q5_K,
                ffi::GGML_TYPE_Q6_K,
            ],
            "ggml_get_rows embeddings",
        )?;
        self.ensure_tensor_type(row_indices, ffi::GGML_TYPE_I32, "ggml_get_rows indices")?;
        self.ensure_tensor_contiguous(row_indices, "ggml_get_rows indices")?;

        let embeddings_shape = self.tensor_shape_4d(embeddings)?;
        let indices_shape = self.tensor_shape_4d(row_indices)?;
        if indices_shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_get_rows indices.ne3 must equal 1",
            });
        }
        if embeddings_shape[2] != indices_shape[1] || embeddings_shape[3] != indices_shape[2] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_get_rows batch dimensions are incompatible",
            });
        }

        let raw = unsafe {
            ffi::ggml_get_rows(
                self.context.as_ptr(),
                embeddings.raw.as_ptr(),
                row_indices.raw.as_ptr(),
            )
        };
        self.new_tensor_checked(raw, "ggml_get_rows")
    }

    #[allow(dead_code)] // last-max primitive; unused until a native last-max lane is authorized
    pub(crate) fn top1_argmax(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        let shape = self.tensor_shape_4d(input)?;
        if shape[2] != 1 || shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_top1_argmax input must be a rank-2 row matrix",
            });
        }
        self.ensure_can_extend_graph("ggml_argmax")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_argmax input")?;
        let raw = unsafe { ffi::ggml_argmax(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_argmax")
    }

    /// An in-graph proposal is only an embedding index. Map the native -1
    /// sentinel to a safe row even for an all-NaN/-infinity score vector.
    /// The host still selects every committed token from the original logits.
    pub(crate) fn greedy_proposal_index(
        &self,
        scores: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        let width = self.tensor_shape_4d(scores)?[0];
        if width == 0 || width > 1 << 24 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "proposed vocabulary indices must be exactly representable as f32",
            });
        }
        let index = self.top1_argmax(scores)?;
        let raw = unsafe {
            ffi::ggml_cast(
                self.context.as_ptr(),
                index.raw.as_ptr(),
                ffi::GGML_TYPE_F32,
            )
        };
        let converted = self.new_tensor_checked(raw, "cast proposal index to f32")?;
        let raw = unsafe {
            ffi::ggml_clamp(
                self.context.as_ptr(),
                converted.raw.as_ptr(),
                0.,
                (width - 1) as f32,
            )
        };
        let safe = self.new_tensor_checked(raw, "bound speculative embedding index")?;
        let raw =
            unsafe { ffi::ggml_cast(self.context.as_ptr(), safe.raw.as_ptr(), ffi::GGML_TYPE_I32) };
        self.new_tensor_checked(raw, "cast safe proposal index to i32")
    }

    /// Returns the lowest column index whose value is maximal in each row.
    /// A row containing any NaN or infinity returns the `-1` fail-closed
    /// sentinel; family token validation rejects it before decode can continue.
    pub(crate) fn top1_argmax_first_max(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        let shape = self.tensor_shape_4d(input)?;
        if shape[2] != 1 || shape[3] != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_argmax_first input must be a rank-2 row matrix",
            });
        }
        self.ensure_can_extend_graph("ggml_argmax_first")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_argmax_first input")?;
        self.ensure_tensor_contiguous(input, "ggml_argmax_first input")?;
        let raw = unsafe { ffi::ggml_argmax_first(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_argmax_first")
    }

    #[cfg(test)]
    pub(crate) fn top_k(
        &self,
        input: GgmlCpuTensor<'a>,
        k: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_top_k")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_top_k input")?;
        let shape = self.tensor_shape_4d(input)?;
        if k == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_top_k requires k > 0",
            });
        }
        if k > shape[0] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_top_k requires input.ne0 >= k",
            });
        }
        let k = i32::try_from(k).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_top_k k exceeds ggml int boundary",
        })?;
        let raw = unsafe { ffi::ggml_top_k(self.context.as_ptr(), input.raw.as_ptr(), k) };
        self.new_tensor_checked(raw, "ggml_top_k")
    }

    pub(crate) fn scale(
        &self,
        input: GgmlCpuTensor<'a>,
        scalar: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_scale")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_scale input")?;
        self.ensure_tensor_contiguous(input, "ggml_scale")?;
        let raw = unsafe { ffi::ggml_scale(self.context.as_ptr(), input.raw.as_ptr(), scalar) };
        self.new_tensor_checked(raw, "ggml_scale")
    }

    #[allow(dead_code)]
    pub(crate) fn sum(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_sum")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_sum input")?;
        let raw = unsafe { ffi::ggml_sum(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_sum")
    }

    #[allow(dead_code)]
    pub(crate) fn sum_rows(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_sum_rows")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_sum_rows input")?;
        let raw = unsafe { ffi::ggml_sum_rows(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_sum_rows")
    }

    #[allow(dead_code)]
    pub(crate) fn mean_rows(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_mean")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_mean input")?;
        let raw = unsafe { ffi::ggml_mean(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_mean")
    }

    pub(crate) fn norm(
        &self,
        input: GgmlCpuTensor<'a>,
        eps: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_norm")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_norm input")?;
        if !(eps.is_finite() && eps > 0.0) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_norm epsilon must be finite and positive",
            });
        }
        let raw = unsafe { ffi::ggml_norm(self.context.as_ptr(), input.raw.as_ptr(), eps) };
        self.new_tensor_checked(raw, "ggml_norm")
    }

    /// GroupNorm over `ne0*ne1*n_groups` (ggml semantics): the channel axis is
    /// `ne2`, split into `n_groups` groups. wav2vec2 base's first feature-extractor
    /// conv layer uses `feat_extract_norm=="group"` with `n_groups == n_channels`
    /// (per-channel instance norm). The gamma/beta affine is applied separately by
    /// the caller. Input must be f32.
    pub(crate) fn group_norm(
        &self,
        input: GgmlCpuTensor<'a>,
        n_groups: usize,
        eps: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_group_norm")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_group_norm input")?;
        if n_groups == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_group_norm n_groups must be positive",
            });
        }
        if !(eps.is_finite() && eps > 0.0) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_group_norm epsilon must be finite and positive",
            });
        }
        let n_groups =
            i32::try_from(n_groups).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_group_norm n_groups exceeds ggml int boundary",
            })?;
        let raw = unsafe {
            ffi::ggml_group_norm(self.context.as_ptr(), input.raw.as_ptr(), n_groups, eps)
        };
        self.new_tensor_checked(raw, "ggml_group_norm")
    }

    /// Concatenate two tensors along `dim`. Used both to stitch f32 activation
    /// shards and to pack i32 index rows produced by device-side argmax. Both
    /// inputs must have the same supported type, be contiguous, and match in
    /// every axis except `dim`.
    pub(crate) fn concat(
        &self,
        a: GgmlCpuTensor<'a>,
        b: GgmlCpuTensor<'a>,
        dim: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_concat")?;
        self.ensure_tensor_type_in(
            a,
            &[ffi::GGML_TYPE_F32, ffi::GGML_TYPE_I32],
            "ggml_concat a",
        )?;
        self.ensure_tensor_type(b, self.tensor_type(a), "ggml_concat b")?;
        self.ensure_tensor_contiguous(a, "ggml_concat a")?;
        self.ensure_tensor_contiguous(b, "ggml_concat b")?;
        if dim >= ffi::GGML_MAX_DIMS {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_concat dim out of range",
            });
        }
        let shape_a = self.tensor_shape_4d(a)?;
        let shape_b = self.tensor_shape_4d(b)?;
        for axis in 0..ffi::GGML_MAX_DIMS {
            if axis != dim && shape_a[axis] != shape_b[axis] {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_concat inputs must match in every axis except `dim`",
                });
            }
        }
        let dim = i32::try_from(dim).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "ggml_concat dim exceeds ggml int boundary",
        })?;
        let raw =
            unsafe { ffi::ggml_concat(self.context.as_ptr(), a.raw.as_ptr(), b.raw.as_ptr(), dim) };
        self.new_tensor_checked(raw, "ggml_concat")
    }

    #[allow(dead_code)]
    pub(crate) fn rms_norm(
        &self,
        input: GgmlCpuTensor<'a>,
        eps: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_rms_norm")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_rms_norm input")?;
        if !(eps.is_finite() && eps > 0.0) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rms_norm epsilon must be finite and positive",
            });
        }
        let raw = unsafe { ffi::ggml_rms_norm(self.context.as_ptr(), input.raw.as_ptr(), eps) };
        self.new_tensor_checked(raw, "ggml_rms_norm")
    }

    #[allow(dead_code)]
    pub(crate) fn repeat(
        &self,
        input: GgmlCpuTensor<'a>,
        target: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_repeat")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_repeat input")?;
        self.ensure_tensor_type(target, ffi::GGML_TYPE_F32, "ggml_repeat target")?;
        let can_repeat = unsafe { ffi::ggml_can_repeat(input.raw.as_ptr(), target.raw.as_ptr()) };
        if !can_repeat {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_repeat input cannot broadcast to target shape",
            });
        }
        let raw = unsafe {
            ffi::ggml_repeat(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                target.raw.as_ptr(),
            )
        };
        self.new_tensor_checked(raw, "ggml_repeat")
    }

    #[allow(dead_code)]
    pub(crate) fn repeat_4d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_repeat_4d")?;
        // F16 is exercised by f16 KV caches on the non-native-GQA expand path;
        // the vendored CPU op handles both (ggml_compute_forward_repeat_f16).
        self.ensure_tensor_type_in(
            input,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32],
            "ggml_repeat_4d input",
        )?;
        let input_shape = self.tensor_shape_4d(input)?;
        let target_shape = [ne0, ne1, ne2, ne3];
        if target_shape
            .iter()
            .zip(input_shape.iter())
            .any(|(target, source)| *target % *source != 0)
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_repeat_4d target shape must be a multiple of input shape",
            });
        }
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let ne3_i64 = checked_dim_to_i64(ne3)?;
        let raw = unsafe {
            ffi::ggml_repeat_4d(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                ne0_i64,
                ne1_i64,
                ne2_i64,
                ne3_i64,
            )
        };
        self.new_tensor_checked(raw, "ggml_repeat_4d")
    }

    pub(crate) fn soft_max(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_soft_max")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_soft_max input")?;
        self.ensure_tensor_contiguous(input, "ggml_soft_max")?;
        let raw = unsafe { ffi::ggml_soft_max(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_soft_max")
    }

    pub(crate) fn soft_max_ext(
        &self,
        input: GgmlCpuTensor<'a>,
        mask: Option<GgmlCpuTensor<'a>>,
        scale: f32,
        max_bias: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_soft_max_ext")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_soft_max_ext input")?;
        self.ensure_tensor_contiguous(input, "ggml_soft_max_ext")?;
        if !scale.is_finite() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_soft_max_ext scale must be finite",
            });
        }
        if !max_bias.is_finite() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_soft_max_ext max_bias must be finite",
            });
        }
        if max_bias > 0.0 && mask.is_none() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_soft_max_ext max_bias > 0 requires a mask tensor",
            });
        }

        let mask_raw = if let Some(mask) = mask {
            self.ensure_tensor_contiguous(mask, "ggml_soft_max_ext mask")?;
            self.ensure_tensor_type_in(
                mask,
                &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32],
                "ggml_soft_max_ext mask",
            )?;
            self.ensure_soft_max_ext_mask_compatible(input, mask)?;
            mask.raw.as_ptr()
        } else {
            ptr::null_mut()
        };

        let raw = unsafe {
            ffi::ggml_soft_max_ext(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                mask_raw,
                scale,
                max_bias,
            )
        };
        self.new_tensor_checked(raw, "ggml_soft_max_ext")
    }

    pub(crate) fn flash_attn_ext(
        &self,
        q: GgmlCpuTensor<'a>,
        k: GgmlCpuTensor<'a>,
        v: GgmlCpuTensor<'a>,
        mask: Option<GgmlCpuTensor<'a>>,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.flash_attn_ext_with_precision(
            q,
            k,
            v,
            mask,
            scale,
            max_bias,
            logit_softcap,
            GgmlFlashAttentionPrecision::Default,
        )
    }

    pub(crate) fn flash_attn_ext_with_precision(
        &self,
        q: GgmlCpuTensor<'a>,
        k: GgmlCpuTensor<'a>,
        v: GgmlCpuTensor<'a>,
        mask: Option<GgmlCpuTensor<'a>>,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
        precision: GgmlFlashAttentionPrecision,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_flash_attn_ext")?;
        self.ensure_tensor_type(q, ffi::GGML_TYPE_F32, "ggml_flash_attn_ext q")?;
        self.ensure_tensor_type_in(
            k,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_Q8_0],
            "ggml_flash_attn_ext k",
        )?;
        self.ensure_tensor_type_in(
            v,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_Q8_0],
            "ggml_flash_attn_ext v",
        )?;
        if self.tensor_type(k) != self.tensor_type(v) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext requires matching k/v tensor types",
            });
        }
        self.ensure_kv_element_type_supported_on_backend(
            self.tensor_type(k),
            "ggml_flash_attn_ext",
        )?;
        self.ensure_tensor_contiguous_rows(q, "ggml_flash_attn_ext q")?;
        self.ensure_tensor_contiguous_rows(k, "ggml_flash_attn_ext k")?;
        self.ensure_tensor_contiguous_rows(v, "ggml_flash_attn_ext v")?;

        if !(scale.is_finite() && max_bias.is_finite() && logit_softcap.is_finite()) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext params must be finite",
            });
        }
        if max_bias > 0.0 && mask.is_none() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_ext max_bias > 0 requires a mask tensor",
            });
        }
        self.ensure_flash_attn_ext_compatible(q, k, v)?;
        self.ensure_flash_attn_ext_metal_head_dim_supported(q)?;

        let mask_raw = if let Some(mask) = mask {
            self.ensure_tensor_type(mask, ffi::GGML_TYPE_F16, "ggml_flash_attn_ext mask")?;
            self.ensure_tensor_contiguous(mask, "ggml_flash_attn_ext mask")?;
            self.ensure_flash_attn_ext_mask_compatible(q, mask)?;
            mask.raw.as_ptr()
        } else {
            ptr::null_mut()
        };

        let raw = unsafe {
            ffi::ggml_flash_attn_ext(
                self.context.as_ptr(),
                q.raw.as_ptr(),
                k.raw.as_ptr(),
                v.raw.as_ptr(),
                mask_raw,
                scale,
                max_bias,
                logit_softcap,
            )
        };
        let output = self.new_tensor_checked(raw, "ggml_flash_attn_ext")?;
        output.set_accumulation_precision(precision.ffi_value())?;
        Ok(output)
    }

    /// CPU-only fused Transformer-XL relative-position attention
    /// (`ggml_flash_attn_rel_pos`). Fails closed on non-CPU backends so callers
    /// must keep the naive mul_mat + rel_shift path rather than claiming the
    /// fused op is supported on Metal/GPU.
    pub(crate) fn flash_attn_rel_pos(
        &self,
        q_u: GgmlCpuTensor<'a>,
        q_v: GgmlCpuTensor<'a>,
        k: GgmlCpuTensor<'a>,
        r: GgmlCpuTensor<'a>,
        v: GgmlCpuTensor<'a>,
        mask: Option<GgmlCpuTensor<'a>>,
        scale: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_flash_attn_rel_pos")?;
        if self.backend_kind != GgmlCpuGraphBackend::Cpu {
            return Err(GgmlCpuGraphError::FlashAttnRelPosCpuOnly {
                backend: self.backend_kind,
            });
        }
        self.ensure_tensor_type(q_u, ffi::GGML_TYPE_F32, "ggml_flash_attn_rel_pos q_u")?;
        self.ensure_tensor_type(q_v, ffi::GGML_TYPE_F32, "ggml_flash_attn_rel_pos q_v")?;
        self.ensure_tensor_type(k, ffi::GGML_TYPE_F32, "ggml_flash_attn_rel_pos k")?;
        self.ensure_tensor_type(r, ffi::GGML_TYPE_F32, "ggml_flash_attn_rel_pos r")?;
        self.ensure_tensor_type(v, ffi::GGML_TYPE_F32, "ggml_flash_attn_rel_pos v")?;
        self.ensure_tensor_contiguous_rows(q_u, "ggml_flash_attn_rel_pos q_u")?;
        self.ensure_tensor_contiguous_rows(q_v, "ggml_flash_attn_rel_pos q_v")?;
        self.ensure_tensor_contiguous_rows(k, "ggml_flash_attn_rel_pos k")?;
        self.ensure_tensor_contiguous_rows(r, "ggml_flash_attn_rel_pos r")?;
        self.ensure_tensor_contiguous_rows(v, "ggml_flash_attn_rel_pos v")?;
        if !scale.is_finite() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_flash_attn_rel_pos scale must be finite",
            });
        }
        self.ensure_flash_attn_rel_pos_compatible(q_u, q_v, k, r, v)?;

        let mask_raw = if let Some(mask) = mask {
            self.ensure_tensor_type(mask, ffi::GGML_TYPE_F32, "ggml_flash_attn_rel_pos mask")?;
            self.ensure_flash_attn_rel_pos_mask_compatible(q_u, k, mask)?;
            mask.raw.as_ptr()
        } else {
            ptr::null_mut()
        };

        let raw = unsafe {
            ffi::ggml_flash_attn_rel_pos(
                self.context.as_ptr(),
                q_u.raw.as_ptr(),
                q_v.raw.as_ptr(),
                k.raw.as_ptr(),
                r.raw.as_ptr(),
                v.raw.as_ptr(),
                mask_raw,
                scale,
            )
        };
        self.new_tensor_checked(raw, "ggml_flash_attn_rel_pos")
    }

    /// Predicate used by shared relative-position attention wrappers: the fused
    /// op is only emitted on the plain CPU backend.
    pub(crate) fn supports_flash_attn_rel_pos(&self) -> bool {
        self.backend_kind == GgmlCpuGraphBackend::Cpu
    }

    /// Reports whether `flash_attn_ext` can execute the requested head width
    /// on this graph's backend. High-level attention builders use this before
    /// choosing flash-specific tensor layouts so unsupported Metal widths can
    /// take their existing naive attention path instead of failing at build.
    pub(crate) fn supports_flash_attn_ext_head_dim(&self, head_dim: usize) -> bool {
        flash_attn_ext_head_dim_supported_on_backend(self.backend_kind, head_dim)
    }

    pub(crate) fn gelu(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_gelu")?;
        let raw = unsafe { ffi::ggml_gelu(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_gelu")
    }

    pub(crate) fn gelu_erf(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_gelu_erf")?;
        let raw = unsafe { ffi::ggml_gelu_erf(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_gelu_erf")
    }

    pub(crate) fn tanh(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_tanh")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_tanh input")?;
        let raw = unsafe { ffi::ggml_tanh(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_tanh")
    }

    pub(crate) fn relu(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_relu")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_relu input")?;
        let raw = unsafe { ffi::ggml_relu(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_relu")
    }

    pub(crate) fn leaky_relu(
        &self,
        input: GgmlCpuTensor<'a>,
        negative_slope: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_leaky_relu")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_leaky_relu input")?;
        if !(negative_slope.is_finite() && negative_slope >= 0.0) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_leaky_relu slope must be finite and non-negative",
            });
        }
        let raw = unsafe {
            ffi::ggml_leaky_relu(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                negative_slope,
                false,
            )
        };
        self.new_tensor_checked(raw, "ggml_leaky_relu")
    }

    pub(crate) fn sigmoid(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_sigmoid")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_sigmoid input")?;
        let raw = unsafe { ffi::ggml_sigmoid(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_sigmoid")
    }

    #[allow(dead_code)]
    pub(crate) fn softplus(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_softplus")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_softplus input")?;
        let raw = unsafe { ffi::ggml_softplus(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_softplus")
    }

    pub(crate) fn swoosh(
        &self,
        input: GgmlCpuTensor<'a>,
        offset: f32,
        shift: f32,
        linear_scale: f32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_swoosh")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_swoosh input")?;
        self.ensure_tensor_contiguous(input, "ggml_swoosh input")?;
        if !offset.is_finite() || !shift.is_finite() || !linear_scale.is_finite() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_swoosh parameters must be finite",
            });
        }
        let raw = unsafe {
            ffi::ggml_swoosh(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                offset,
                shift,
                linear_scale,
            )
        };
        self.new_tensor_checked(raw, "ggml_swoosh")
    }

    #[allow(dead_code)]
    pub(crate) fn exp(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_exp")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_exp input")?;
        let raw = unsafe { ffi::ggml_exp(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_exp")
    }

    pub(crate) fn pad_first_axis_f32(
        &self,
        tensor: GgmlCpuTensor<'a>,
        extra: i32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("zero-pad first axis")?;
        self.ensure_tensor_type(tensor, ffi::GGML_TYPE_F32, "zero-pad first axis")?;
        if extra < 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "padding cannot be negative",
            });
        }
        self.new_tensor_checked(
            unsafe { ffi::ggml_pad(self.context.as_ptr(), tensor.raw.as_ptr(), extra, 0, 0, 0) },
            "zero-pad first axis",
        )
    }

    /// A 3x3 single-channel patch has nine coefficients. Zero-padding that dot
    /// product to 64 enables the Metal simdgroup matrix kernel. The transpose
    /// restores the spatial-major layout used by subsequent convolutions.
    pub(crate) fn conv_3x3_single_channel_stride2_mm(
        &self,
        kernel: GgmlCpuTensor<'a>,
        src: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("patch projection")?;
        let [k0, k1, ic, channels] = self.tensor_shape_4d(kernel)?;
        let [w, h, c, n] = self.tensor_shape_4d(src)?;
        if [k0, k1, ic, c, n] != [3, 3, 1, 1, 1] {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "patch projection requires a single-channel 3x3 convolution",
            });
        }
        self.ensure_tensor_type(kernel, ffi::GGML_TYPE_F16, "patch projection kernel")?;
        self.ensure_tensor_type(src, ffi::GGML_TYPE_F32, "patch projection source")?;
        let (w, h) = (w.div_ceil(2), h.div_ceil(2));
        let patches = unsafe {
            ffi::ggml_im2col(
                self.context.as_ptr(),
                kernel.raw.as_ptr(),
                src.raw.as_ptr(),
                2,
                2,
                1,
                1,
                1,
                1,
                true,
                ffi::GGML_TYPE_F32,
            )
        };
        let patches = self.new_tensor_checked(patches, "extract stride-two 3x3 patches")?;
        let patches = self.reshape_2d(
            patches,
            9,
            w.checked_mul(h)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "patch count overflow",
                })?,
        )?;
        let pad = |x| self.pad_first_axis_f32(x, 55);
        let kernel = self.reshape_2d(kernel, 9, channels)?;
        let kernel = self.cast(kernel, ffi::GGML_TYPE_F32)?;
        let result = self.mul_mat(self.cast_to_f16(pad(kernel)?)?, pad(patches)?)?;
        self.reshape_4d(self.cont(self.transpose(result)?)?, w, h, channels, 1)
    }

    /// Compute SiLU(gate) times up from adjacent halves of each packed row.
    pub(crate) fn swiglu(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_swiglu")?;
        self.ensure_tensor_contiguous(input, "ggml_swiglu input")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_swiglu input")?;
        if !self.tensor_shape_4d(input)?[0].is_multiple_of(2) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "packed SwiGLU rows must have even width",
            });
        }
        let raw = unsafe { ffi::ggml_swiglu(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_swiglu")
    }

    pub(crate) fn silu(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_silu")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_silu input")?;
        let raw = unsafe { ffi::ggml_silu(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_silu")
    }

    #[allow(dead_code)]
    pub(crate) fn cast(
        &self,
        input: GgmlCpuTensor<'a>,
        target_type: i32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_cast")?;
        self.ensure_tensor_type_in(
            input,
            &[
                ffi::GGML_TYPE_F16,
                ffi::GGML_TYPE_F32,
                ffi::GGML_TYPE_Q8_0,
                ffi::GGML_TYPE_Q4_K,
            ],
            "ggml_cast input",
        )?;
        self.ensure_supported_storage_type(target_type, "ggml_cast target")?;
        let raw = unsafe { ffi::ggml_cast(self.context.as_ptr(), input.raw.as_ptr(), target_type) };
        self.new_tensor_checked(raw, "ggml_cast")
    }

    /// `cast` specialized to an F16 target, exposed so callers outside this
    /// module (`ffi::GGML_TYPE_F16` is private to `ggml_runtime`) can convert
    /// an additive f32 attention mask to the F16 type `flash_attn_ext`
    /// requires without reaching into the ffi layer themselves.
    pub(crate) fn cast_to_f16(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.cast(input, ffi::GGML_TYPE_F16)
    }

    pub(crate) fn cont(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_cont")?;
        let raw = unsafe { ffi::ggml_cont(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_cont")
    }

    pub(crate) fn reshape_2d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        ne1: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_reshape_2d")?;
        self.ensure_tensor_contiguous(input, "ggml_reshape_2d")?;
        let expected_nelements =
            ne0.checked_mul(ne1)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "reshape_2d target shape overflows usize",
                })?;
        self.ensure_tensor_nelements(input, expected_nelements, "ggml_reshape_2d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let raw = unsafe {
            ffi::ggml_reshape_2d(self.context.as_ptr(), input.raw.as_ptr(), ne0_i64, ne1_i64)
        };
        self.new_tensor_checked(raw, "ggml_reshape_2d")
    }

    pub(crate) fn reshape_1d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_reshape_1d")?;
        self.ensure_tensor_contiguous(input, "ggml_reshape_1d")?;
        self.ensure_tensor_nelements(input, ne0, "ggml_reshape_1d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let raw =
            unsafe { ffi::ggml_reshape_1d(self.context.as_ptr(), input.raw.as_ptr(), ne0_i64) };
        self.new_tensor_checked(raw, "ggml_reshape_1d")
    }

    pub(crate) fn reshape_3d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        ne1: usize,
        ne2: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_reshape_3d")?;
        self.ensure_tensor_contiguous(input, "ggml_reshape_3d")?;
        let expected_nelements = ne0
            .checked_mul(ne1)
            .and_then(|value| value.checked_mul(ne2))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "reshape_3d target shape overflows usize",
            })?;
        self.ensure_tensor_nelements(input, expected_nelements, "ggml_reshape_3d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let raw = unsafe {
            ffi::ggml_reshape_3d(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                ne0_i64,
                ne1_i64,
                ne2_i64,
            )
        };
        self.new_tensor_checked(raw, "ggml_reshape_3d")
    }

    pub(crate) fn reshape_4d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_reshape_4d")?;
        self.ensure_tensor_contiguous(input, "ggml_reshape_4d")?;
        let expected_nelements = ne0
            .checked_mul(ne1)
            .and_then(|value| value.checked_mul(ne2))
            .and_then(|value| value.checked_mul(ne3))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "reshape_4d target shape overflows usize",
            })?;
        self.ensure_tensor_nelements(input, expected_nelements, "ggml_reshape_4d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let ne3_i64 = checked_dim_to_i64(ne3)?;
        let raw = unsafe {
            ffi::ggml_reshape_4d(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                ne0_i64,
                ne1_i64,
                ne2_i64,
                ne3_i64,
            )
        };
        self.new_tensor_checked(raw, "ggml_reshape_4d")
    }

    pub(crate) fn view_1d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        offset: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_view_1d")?;
        self.ensure_tensor_contiguous(input, "ggml_view_1d")?;
        self.ensure_tensor_type_in(
            input,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_I32],
            "ggml_view_1d input",
        )?;
        let element_size = self.element_size_bytes(self.tensor_type(input))?;
        if !offset.is_multiple_of(element_size) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_1d offset must align to tensor element size",
            });
        }
        let start = offset / element_size;
        let span = ne0
            .checked_add(start)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_1d span overflows usize",
            })?;
        self.ensure_tensor_nelements_at_least(input, span, "ggml_view_1d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let raw = unsafe {
            ffi::ggml_view_1d(self.context.as_ptr(), input.raw.as_ptr(), ne0_i64, offset)
        };
        self.new_tensor_checked(raw, "ggml_view_1d")
    }

    pub(crate) fn view_3d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        nb1: usize,
        nb2: usize,
        offset: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_view_3d")?;
        self.ensure_tensor_contiguous(input, "ggml_view_3d")?;
        self.ensure_tensor_type_in(
            input,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_I32],
            "ggml_view_3d input",
        )?;
        let element_size = self.element_size_bytes(self.tensor_type(input))?;
        let min_nb1 =
            ne0.checked_mul(element_size)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_view_3d nb1 overflows usize",
                })?;
        if nb1 < min_nb1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_3d row stride overlaps rows",
            });
        }
        let min_nb2 = ne1
            .checked_mul(nb1)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_3d nb2 overflows usize",
            })?;
        if nb2 < min_nb2 && nb2 < min_nb1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_3d plane stride overlaps planes",
            });
        }
        if !offset.is_multiple_of(element_size) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_3d offset must align to tensor element size",
            });
        }
        let last_byte_offset = offset
            .checked_add((ne0.saturating_sub(1)).checked_mul(element_size).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_view_3d shape overflows usize",
                },
            )?)
            .and_then(|value| value.checked_add((ne1.saturating_sub(1)).checked_mul(nb1)?))
            .and_then(|value| value.checked_add((ne2.saturating_sub(1)).checked_mul(nb2)?))
            .and_then(|value| value.checked_add(element_size))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_3d span overflows usize",
            })?;
        if last_byte_offset > self.tensor_nbytes(input) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_3d span exceeds source tensor bytes",
            });
        }
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let raw = unsafe {
            ffi::ggml_view_3d(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                ne0_i64,
                ne1_i64,
                ne2_i64,
                nb1,
                nb2,
                offset,
            )
        };
        self.new_tensor_checked(raw, "ggml_view_3d")
    }

    #[allow(dead_code)]
    pub(crate) fn view_4d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_view_4d")?;
        self.ensure_tensor_contiguous(input, "ggml_view_4d")?;
        self.ensure_tensor_type_in(
            input,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_I32],
            "ggml_view_4d input",
        )?;
        let element_size = self.element_size_bytes(self.tensor_type(input))?;
        let min_nb1 =
            ne0.checked_mul(element_size)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_view_4d nb1 overflows usize",
                })?;
        if nb1 < min_nb1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d row stride overlaps rows",
            });
        }
        let min_nb2 = ne1
            .checked_mul(nb1)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d nb2 overflows usize",
            })?;
        if nb2 < min_nb2 && nb2 < min_nb1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d plane stride overlaps planes",
            });
        }
        let min_nb3 = ne2
            .checked_mul(nb2)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d nb3 overflows usize",
            })?;
        if nb3 < min_nb3 && nb3 < min_nb2 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d hyperplane stride overlaps hyperplanes",
            });
        }
        if !offset.is_multiple_of(element_size) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d offset must align to tensor element size",
            });
        }
        let last_byte_offset = offset
            .checked_add((ne0.saturating_sub(1)).checked_mul(element_size).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_view_4d shape overflows usize",
                },
            )?)
            .and_then(|value| value.checked_add((ne1.saturating_sub(1)).checked_mul(nb1)?))
            .and_then(|value| value.checked_add((ne2.saturating_sub(1)).checked_mul(nb2)?))
            .and_then(|value| value.checked_add((ne3.saturating_sub(1)).checked_mul(nb3)?))
            .and_then(|value| value.checked_add(element_size))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d span overflows usize",
            })?;
        if last_byte_offset > self.tensor_nbytes(input) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_4d span exceeds source tensor bytes",
            });
        }
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let ne3_i64 = checked_dim_to_i64(ne3)?;
        let raw = unsafe {
            ffi::ggml_view_4d(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                ne0_i64,
                ne1_i64,
                ne2_i64,
                ne3_i64,
                nb1,
                nb2,
                nb3,
                offset,
            )
        };
        self.new_tensor_checked(raw, "ggml_view_4d")
    }

    pub(crate) fn view_2d(
        &self,
        input: GgmlCpuTensor<'a>,
        ne0: usize,
        ne1: usize,
        nb1: usize,
        offset: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_view_2d")?;
        self.ensure_tensor_contiguous(input, "ggml_view_2d")?;
        self.ensure_tensor_type_in(
            input,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_I32],
            "ggml_view_2d input",
        )?;
        let element_size = self.element_size_bytes(self.tensor_type(input))?;
        let min_nb1 =
            ne0.checked_mul(element_size)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_view_2d row stride overflows usize",
                })?;
        if nb1 < min_nb1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d row stride overlaps rows",
            });
        }
        if !offset.is_multiple_of(element_size) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d offset must align to tensor element size",
            });
        }
        let last_byte_offset = offset
            .checked_add((ne0.saturating_sub(1)).checked_mul(element_size).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_view_2d shape overflows usize",
                },
            )?)
            .and_then(|value| value.checked_add((ne1.saturating_sub(1)).checked_mul(nb1)?))
            .and_then(|value| value.checked_add(element_size))
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d span overflows usize",
            })?;
        if last_byte_offset > self.tensor_nbytes(input) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d span exceeds source tensor bytes",
            });
        }
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let raw = unsafe {
            ffi::ggml_view_2d(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                ne0_i64,
                ne1_i64,
                nb1,
                offset,
            )
        };
        self.new_tensor_checked(raw, "ggml_view_2d")
    }

    pub(crate) fn cpy(
        &self,
        src: GgmlCpuTensor<'a>,
        dst: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_cpy")?;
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
        self.ensure_tensor_contiguous(src, "ggml_cpy src")?;
        self.ensure_tensor_contiguous(dst, "ggml_cpy dst")?;
        let raw =
            unsafe { ffi::ggml_cpy(self.context.as_ptr(), src.raw.as_ptr(), dst.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_cpy")
    }

    #[allow(dead_code)]
    pub(crate) fn cpy_into_view(
        &self,
        src: GgmlCpuTensor<'a>,
        dst: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_cpy")?;
        self.ensure_cpy_compatible(src, dst)?;
        self.ensure_tensor_contiguous(src, "ggml_cpy src")?;
        let raw =
            unsafe { ffi::ggml_cpy(self.context.as_ptr(), src.raw.as_ptr(), dst.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_cpy")
    }

    #[allow(dead_code)]
    pub(crate) fn set_rows(
        &self,
        dst: GgmlCpuTensor<'a>,
        src: GgmlCpuTensor<'a>,
        row_indices: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_set_rows")?;
        self.ensure_tensor_type_in(
            dst,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_Q8_0],
            "ggml_set_rows dst",
        )?;
        self.ensure_kv_element_type_supported_on_backend(self.tensor_type(dst), "ggml_set_rows")?;
        self.ensure_tensor_type(src, ffi::GGML_TYPE_F32, "ggml_set_rows src")?;
        self.ensure_tensor_type(row_indices, ffi::GGML_TYPE_I32, "ggml_set_rows indices")?;
        self.ensure_tensor_rowwise_contiguous(src, "ggml_set_rows src")?;
        self.ensure_tensor_contiguous(row_indices, "ggml_set_rows indices")?;
        self.ensure_set_rows_compatible(dst, src, row_indices)?;
        let raw = unsafe {
            ffi::ggml_set_rows(
                self.context.as_ptr(),
                dst.raw.as_ptr(),
                src.raw.as_ptr(),
                row_indices.raw.as_ptr(),
            )
        };
        self.new_tensor_checked(raw, "ggml_set_rows")
    }

    /// Build one row-indexed persistent K/V-cache write and register its
    /// successful graph compute as a KV commit. Callers whose write tensor is
    /// already transitively reachable from an output do not add another root.
    pub(crate) fn set_kv_rows(
        &mut self,
        dst: GgmlCpuTensor<'a>,
        src: GgmlCpuTensor<'a>,
        row_indices: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        let write = self.set_rows(dst, src, row_indices)?;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle
                .kv_write_tensors
                .insert(write.raw.as_ptr() as usize);
            lifecycle.kv_write_graph_addr = None;
            lifecycle.kv_write_graph_reached = false;
        }
        Ok(write)
    }

    pub(crate) fn add_side_effect_root(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_build_forward_expand(side_effect)")?;
        self.side_effect_roots.push(tensor.raw);
        Ok(())
    }

    /// Declare a side-effect root that commits decoder K/V rows. Together with
    /// [`Self::set_kv_rows`], this typed semantic marker is the only path that
    /// emits `kv_write_committed`; ordinary `cpy`/`set_rows` roots are never
    /// guessed to be K/V.
    pub(crate) fn add_kv_write_root(
        &mut self,
        tensor: GgmlCpuTensor<'a>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.add_side_effect_root(tensor)?;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle
                .kv_write_tensors
                .insert(tensor.raw.as_ptr() as usize);
            lifecycle.kv_write_graph_addr = None;
            lifecycle.kv_write_graph_reached = false;
        }
        Ok(())
    }

    /// Reserves the complete side-effect root set before a persistent graph is
    /// assembled. Model runtimes use the matching capacity in their retained
    /// host-memory quote, avoiding allocator-growth capacity that appears only
    /// after the actor has already passed admission.
    pub(crate) fn reserve_side_effect_roots(
        &mut self,
        additional: usize,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_can_extend_graph("reserve side-effect roots")?;
        self.side_effect_roots
            .try_reserve_exact(additional)
            .map_err(|_| GgmlCpuGraphError::AllocationFailed)
    }

    pub(crate) fn transpose(
        &self,
        input: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_transpose")?;
        self.ensure_tensor_type_in(
            input,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_I32],
            "ggml_transpose input",
        )?;
        let raw = unsafe { ffi::ggml_transpose(self.context.as_ptr(), input.raw.as_ptr()) };
        self.new_tensor_checked(raw, "ggml_transpose")
    }

    pub(crate) fn permute(
        &self,
        input: GgmlCpuTensor<'a>,
        axis0: i32,
        axis1: i32,
        axis2: i32,
        axis3: i32,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_permute")?;
        self.ensure_tensor_type_in(
            input,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32, ffi::GGML_TYPE_I32],
            "ggml_permute input",
        )?;
        self.validate_permute_axes(axis0, axis1, axis2, axis3)?;
        let raw = unsafe {
            ffi::ggml_permute(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                axis0,
                axis1,
                axis2,
                axis3,
            )
        };
        self.new_tensor_checked(raw, "ggml_permute")
    }

    #[allow(dead_code)]
    pub(crate) fn rope_ext(
        &self,
        input: GgmlCpuTensor<'a>,
        positions: GgmlCpuTensor<'a>,
        params: GgmlRopeExtParams,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_rope_ext")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_rope_ext input")?;
        self.ensure_tensor_type(positions, ffi::GGML_TYPE_I32, "ggml_rope_ext positions")?;
        self.ensure_tensor_contiguous(positions, "ggml_rope_ext positions")?;
        if params.n_dims == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext n_dims must be positive",
            });
        }
        let n_dims =
            i32::try_from(params.n_dims).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext n_dims exceeds ggml int boundary",
            })?;
        if ![
            params.freq_base,
            params.freq_scale,
            params.ext_factor,
            params.attn_factor,
            params.beta_fast,
            params.beta_slow,
        ]
        .iter()
        .all(|value| value.is_finite())
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext float params must be finite",
            });
        }
        if !(params.freq_base > 0.0 && params.freq_scale > 0.0 && params.attn_factor > 0.0) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_rope_ext frequency and attention params must be positive",
            });
        }
        self.ensure_rope_ext_compatible(input, positions, params.n_dims)?;
        let raw = unsafe {
            ffi::ggml_rope_ext(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                positions.raw.as_ptr(),
                ptr::null_mut(),
                n_dims,
                params.mode,
                params.n_ctx_orig,
                params.freq_base,
                params.freq_scale,
                params.ext_factor,
                params.attn_factor,
                params.beta_fast,
                params.beta_slow,
            )
        };
        self.new_tensor_checked(raw, "ggml_rope_ext")
    }

    fn conv_stride(value: usize) -> Result<i32, GgmlCpuGraphError> {
        i32::try_from(value).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "conv stride exceeds ggml int boundary",
        })
    }

    fn conv_padding(value: usize) -> Result<i32, GgmlCpuGraphError> {
        i32::try_from(value).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "conv padding exceeds ggml int boundary",
        })
    }

    fn conv_dilation(value: usize) -> Result<i32, GgmlCpuGraphError> {
        i32::try_from(value).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "conv dilation exceeds ggml int boundary",
        })
    }

    /// Valid 1-D convolution expressed as F32 patches times F32 filters.
    /// ggml_conv_1d otherwise creates F16 patches even with F32 weights.
    pub(crate) fn conv_1d_valid_f32(
        &self,
        kernel: GgmlCpuTensor<'a>,
        data: GgmlCpuTensor<'a>,
        stride: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("F32 patch projection")?;
        self.ensure_tensor_type(kernel, ffi::GGML_TYPE_F32, "F32 patch kernel")?;
        self.ensure_tensor_type(data, ffi::GGML_TYPE_F32, "F32 patch data")?;
        self.ensure_tensor_contiguous(kernel, "F32 patch kernel")?;
        self.ensure_tensor_contiguous(data, "F32 patch data")?;
        let [width, height, channels, filters] = self.tensor_shape_4d(kernel)?;
        let [samples, rows, inputs, batch] = self.tensor_shape_4d(data)?;
        let invalid = GgmlCpuGraphError::UnsupportedInputs {
            reason: "invalid F32 1D convolution geometry",
        };
        if [height, rows, batch, inputs] != [1, 1, 1, channels] || samples < width || stride == 0 {
            return Err(invalid);
        }
        let count = (samples - width) / stride + 1;
        let Some(patch) = width.checked_mul(channels) else {
            return Err(invalid);
        };
        // Metal's im2col indexes each axis and the flattened patch with i32.
        if [samples, patch, filters]
            .iter()
            .any(|&dim| dim > i32::MAX as usize)
            || [patch, filters].iter().any(|dim| {
                dim.checked_mul(count)
                    .and_then(|n| n.checked_mul(F32_WIDTH_BYTES))
                    .is_none()
            })
        {
            return Err(invalid);
        }
        let stride_i32 = Self::conv_stride(stride)?;
        let patches = if channels == 1 {
            // A single-channel patch is already contiguous. The overlapping
            // view stays private to this read-only product, never a copy target.
            let Some(step) = stride.checked_mul(F32_WIDTH_BYTES) else {
                return Err(invalid);
            };
            // ggml_view_2d also stores the next dimension's stride.
            if step.checked_mul(count).is_none() {
                return Err(invalid);
            }
            // SAFETY: count = 1 + (samples - width) / stride, so the last
            // row ends within the contiguous input. No padding is requested.
            let raw = unsafe {
                ffi::ggml_view_2d(
                    self.context.as_ptr(),
                    data.raw.as_ptr(),
                    checked_dim_to_i64(width)?,
                    checked_dim_to_i64(count)?,
                    step,
                    0,
                )
            };
            self.new_tensor_checked(raw, "view F32 patches")?
        } else {
            // SAFETY: matching input channels, valid spatial extents and positive
            // strides are checked before entering ggml's asserting im2col API.
            let raw = unsafe {
                ffi::ggml_im2col(
                    self.context.as_ptr(),
                    kernel.raw.as_ptr(),
                    data.raw.as_ptr(),
                    stride_i32,
                    1,
                    0,
                    0,
                    1,
                    1,
                    true,
                    ffi::GGML_TYPE_F32,
                )
            };
            let patches = self.new_tensor_checked(raw, "extract F32 patches")?;
            self.reshape_2d(patches, patch, count)?
        };
        let weights = self.reshape_2d(kernel, patch, filters)?;
        self.mul_mat_f32(patches, weights)
    }

    pub(crate) fn conv_1d(
        &self,
        kernel: GgmlCpuTensor<'a>,
        data: GgmlCpuTensor<'a>,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_conv_1d")?;
        let raw = unsafe {
            ffi::ggml_conv_1d(
                self.context.as_ptr(),
                kernel.raw.as_ptr(),
                data.raw.as_ptr(),
                Self::conv_stride(stride)?,
                Self::conv_padding(padding)?,
                Self::conv_dilation(dilation)?,
            )
        };
        self.new_tensor_checked(raw, "ggml_conv_1d")
    }

    pub(crate) fn max_pool_1d(
        &self,
        input: GgmlCpuTensor<'a>,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_pool_1d")?;
        self.ensure_tensor_type(input, ffi::GGML_TYPE_F32, "ggml_pool_1d input")?;
        if kernel == 0 || stride == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "pool kernel and stride must be positive",
            });
        }
        let kernel = i32::try_from(kernel).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "pool kernel exceeds ggml int boundary",
        })?;
        let stride = i32::try_from(stride).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "pool stride exceeds ggml int boundary",
        })?;
        let padding = i32::try_from(padding).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "pool padding exceeds ggml int boundary",
        })?;
        let raw = unsafe {
            ffi::ggml_pool_1d(
                self.context.as_ptr(),
                input.raw.as_ptr(),
                ffi::GGML_OP_POOL_MAX,
                kernel,
                stride,
                padding,
            )
        };
        self.new_tensor_checked(raw, "ggml_pool_1d")
    }

    /// Builds ggml's depthwise state-space convolution. `state_and_input` is
    /// `[d_conv - 1 + n_t, d_inner, n_s]` and `kernel` is
    /// `[d_conv, d_inner]`; the result is `[d_inner, n_t, n_s]`.
    ///
    /// ggml validates this contract with native assertions. Keep those
    /// assertions behind this checked boundary so malformed model graphs fail
    /// closed instead of terminating the process.
    #[allow(dead_code)]
    pub(crate) fn ssm_conv(
        &self,
        state_and_input: GgmlCpuTensor<'a>,
        kernel: GgmlCpuTensor<'a>,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_ssm_conv")?;
        self.ensure_tensor_type(
            state_and_input,
            ffi::GGML_TYPE_F32,
            "ggml_ssm_conv state_and_input",
        )?;
        self.ensure_tensor_type(kernel, ffi::GGML_TYPE_F32, "ggml_ssm_conv kernel")?;
        self.ensure_tensor_contiguous(state_and_input, "ggml_ssm_conv state_and_input")?;
        self.ensure_tensor_contiguous(kernel, "ggml_ssm_conv kernel")?;
        self.ensure_ssm_conv_compatible(state_and_input, kernel)?;

        let raw = unsafe {
            ffi::ggml_ssm_conv(
                self.context.as_ptr(),
                state_and_input.raw.as_ptr(),
                kernel.raw.as_ptr(),
            )
        };
        self.new_tensor_checked(raw, "ggml_ssm_conv")
    }

    /// Builds ggml's fused LSTM sequence op. The native constructor creates
    /// its graph-owned gate/cell workspace; callers only provide model inputs.
    ///
    /// Keep ggml's assertion-heavy contract behind this checked boundary so
    /// malformed model graphs fail closed rather than terminating the process.
    #[allow(dead_code)]
    pub(crate) fn lstm_seq(
        &self,
        x: GgmlCpuTensor<'a>,
        w: GgmlCpuTensor<'a>,
        r: GgmlCpuTensor<'a>,
        b: GgmlCpuTensor<'a>,
        gate_order: GgmlLstmGateOrder,
        reverse: bool,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_lstm_seq")?;
        self.ensure_tensor_type(x, ffi::GGML_TYPE_F32, "ggml_lstm_seq x")?;
        self.ensure_tensor_type(w, ffi::GGML_TYPE_F32, "ggml_lstm_seq w")?;
        self.ensure_tensor_type(r, ffi::GGML_TYPE_F32, "ggml_lstm_seq r")?;
        self.ensure_tensor_type(b, ffi::GGML_TYPE_F32, "ggml_lstm_seq b")?;
        self.ensure_tensor_contiguous(x, "ggml_lstm_seq x")?;
        self.ensure_tensor_contiguous(w, "ggml_lstm_seq w")?;
        self.ensure_tensor_contiguous(r, "ggml_lstm_seq r")?;
        self.ensure_tensor_contiguous(b, "ggml_lstm_seq b")?;
        for tensor in [x, w, r, b] {
            let layout = unsafe { *(tensor.raw.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
            if layout.view_offs % std::mem::size_of::<f32>() != 0 {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_lstm_seq inputs must be f32 element aligned",
                });
            }
        }
        self.ensure_lstm_seq_compatible(x, w, r, b)?;
        self.ensure_context_tensor_metadata_capacity(
            2,
            "ggml_lstm_seq context lacks metadata for result and workspace",
        )?;

        let raw = unsafe {
            ffi::ggml_lstm_seq(
                self.context.as_ptr(),
                x.raw.as_ptr(),
                w.raw.as_ptr(),
                r.raw.as_ptr(),
                b.raw.as_ptr(),
                gate_order.as_ffi(),
                reverse,
            )
        };
        self.new_tensor_checked(raw, "ggml_lstm_seq")
    }

    pub(crate) fn conv_2d(
        &self,
        kernel: GgmlCpuTensor<'a>,
        data: GgmlCpuTensor<'a>,
        stride0: usize,
        stride1: usize,
        padding0: usize,
        padding1: usize,
        dilation0: usize,
        dilation1: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_conv_2d")?;
        self.ensure_tensor_type_in(
            kernel,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32],
            "ggml_conv_2d kernel",
        )?;
        self.ensure_tensor_type(data, ffi::GGML_TYPE_F32, "ggml_conv_2d data")?;
        let raw = unsafe {
            ffi::ggml_conv_2d(
                self.context.as_ptr(),
                kernel.raw.as_ptr(),
                data.raw.as_ptr(),
                Self::conv_stride(stride0)?,
                Self::conv_stride(stride1)?,
                Self::conv_padding(padding0)?,
                Self::conv_padding(padding1)?,
                Self::conv_dilation(dilation0)?,
                Self::conv_dilation(dilation1)?,
            )
        };
        self.new_tensor_checked(raw, "ggml_conv_2d")
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_2d_direct(
        &self,
        kernel: GgmlCpuTensor<'a>,
        data: GgmlCpuTensor<'a>,
        stride0: usize,
        stride1: usize,
        padding0: usize,
        padding1: usize,
        dilation0: usize,
        dilation1: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_conv_2d_direct")?;
        self.ensure_tensor_type_in(
            kernel,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32],
            "ggml_conv_2d_direct kernel",
        )?;
        self.ensure_tensor_type(data, ffi::GGML_TYPE_F32, "ggml_conv_2d_direct data")?;
        let raw = unsafe {
            ffi::ggml_conv_2d_direct(
                self.context.as_ptr(),
                kernel.raw.as_ptr(),
                data.raw.as_ptr(),
                Self::conv_stride(stride0)?,
                Self::conv_stride(stride1)?,
                Self::conv_padding(padding0)?,
                Self::conv_padding(padding1)?,
                Self::conv_dilation(dilation0)?,
                Self::conv_dilation(dilation1)?,
            )
        };
        self.new_tensor_checked(raw, "ggml_conv_2d_direct")
    }

    pub(crate) fn conv_2d_dw_direct(
        &self,
        kernel: GgmlCpuTensor<'a>,
        data: GgmlCpuTensor<'a>,
        stride0: usize,
        stride1: usize,
        padding0: usize,
        padding1: usize,
        dilation0: usize,
        dilation1: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.ensure_can_extend_graph("ggml_conv_2d_dw_direct")?;
        self.ensure_tensor_type_in(
            kernel,
            &[ffi::GGML_TYPE_F16, ffi::GGML_TYPE_F32],
            "ggml_conv_2d_dw_direct kernel",
        )?;
        self.ensure_tensor_type(data, ffi::GGML_TYPE_F32, "ggml_conv_2d_dw_direct data")?;
        let raw = unsafe {
            ffi::ggml_conv_2d_dw_direct(
                self.context.as_ptr(),
                kernel.raw.as_ptr(),
                data.raw.as_ptr(),
                Self::conv_stride(stride0)?,
                Self::conv_stride(stride1)?,
                Self::conv_padding(padding0)?,
                Self::conv_padding(padding1)?,
                Self::conv_dilation(dilation0)?,
                Self::conv_dilation(dilation1)?,
            )
        };
        self.new_tensor_checked(raw, "ggml_conv_2d_dw_direct")
    }

    /// Depthwise 2D conv via the fused `GGML_OP_CONV_2D_DW` op
    /// (`ggml_conv_2d_dw_direct`). The Metal backend has a native CONV_2D_DW kernel
    /// (F16 or F32 kernel weights), so this is a single direct op on every backend
    /// -- no F32->F16 cast and no IM2COL + MUL_MAT expansion. Callers stay
    /// backend-agnostic.
    pub(crate) fn depthwise_conv_2d(
        &self,
        kernel: GgmlCpuTensor<'a>,
        data: GgmlCpuTensor<'a>,
        stride0: usize,
        stride1: usize,
        padding0: usize,
        padding1: usize,
        dilation0: usize,
        dilation1: usize,
    ) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
        self.conv_2d_dw_direct(
            kernel, data, stride0, stride1, padding0, padding1, dilation0, dilation1,
        )
    }
}
