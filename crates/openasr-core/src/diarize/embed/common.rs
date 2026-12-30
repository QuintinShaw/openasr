//! Two-phase ggml weight declaration and upload for speaker backbones.

use super::ggml_affine;
use super::weights::{Weights, WeightsError};
use crate::ggml_runtime::{
    GgmlCpuGraphError, GgmlCpuTensor, GgmlStaticTensor, GgmlStaticTensorArena,
};
use std::borrow::Cow;

/// Pack tensors borrow resident buffers; only derived values need owned storage.
pub(super) struct Pending<'p> {
    pub(super) handle: GgmlStaticTensor,
    pub(super) data: Cow<'p, [f32]>,
}

/// Declare all handles before the first upload freezes the arena. Each model
/// supplies its own error constructor and static ggml diagnostic names.
pub(super) struct WeightBuilder<'p, E> {
    pub(super) weights: &'p Weights,
    pub(super) pending: Vec<Pending<'p>>,
    pub(super) shape_error: fn(String) -> E,
    pub(super) weight: &'static str,
    pub(super) bn_scale: &'static str,
    pub(super) bn_shift: &'static str,
    pub(super) scalar_name: &'static str,
}

impl<'p, E: From<WeightsError> + From<GgmlCpuGraphError>> WeightBuilder<'p, E> {
    /// Fetch a tensor's flat f32 data and assert its pack shape (ne-order)
    /// against the caller's expectation before it is ever bound to a
    /// graph-tensor shape -- a mismatch here is a converter/name-formula bug,
    /// and must fail closed instead of silently reinterpreting bytes.
    pub(super) fn fetch(&self, name: &str, expect_ne: &[usize]) -> Result<&'p [f32], E> {
        let shape = self.weights.shape(name)?;
        if shape != expect_ne {
            return Err((self.shape_error)(format!(
                "tensor '{name}' has pack shape {shape:?}, expected ne {expect_ne:?}"
            )));
        }
        Ok(self.weights.get(name)?)
    }

    pub(super) fn tensor_1d<'a>(
        &mut self,
        arena: &GgmlStaticTensorArena,
        name: &str,
        len: usize,
    ) -> Result<GgmlCpuTensor<'a>, E> {
        let data = self.fetch(name, &[len])?;
        let handle = arena.new_tensor_1d_f32(len, self.weight)?;
        self.pending.push(Pending {
            handle,
            data: Cow::Borrowed(data),
        });
        Ok(arena.graph_tensor(handle))
    }

    pub(super) fn tensor_2d<'a>(
        &mut self,
        arena: &GgmlStaticTensorArena,
        name: &str,
        ne0: usize,
        ne1: usize,
    ) -> Result<GgmlCpuTensor<'a>, E> {
        let data = self.fetch(name, &[ne0, ne1])?;
        let handle = arena.new_tensor_2d_f32(ne0, ne1, self.weight)?;
        self.pending.push(Pending {
            handle,
            data: Cow::Borrowed(data),
        });
        Ok(arena.graph_tensor(handle))
    }

    pub(super) fn tensor_4d<'a>(
        &mut self,
        arena: &GgmlStaticTensorArena,
        name: &str,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
    ) -> Result<GgmlCpuTensor<'a>, E> {
        let data = self.fetch(name, &[ne0, ne1, ne2, ne3])?;
        let handle = arena.new_tensor_4d_f32(ne0, ne1, ne2, ne3, self.weight)?;
        self.pending.push(Pending {
            handle,
            data: Cow::Borrowed(data),
        });
        Ok(arena.graph_tensor(handle))
    }

    /// Precomputes a BatchNorm's eval-mode affine on the host from the four
    /// pack tensors (`{prefix}.weight/.bias/.running_mean/.running_var`) and
    /// uploads the two resulting `ne=[channels]` (`scale`,`shift`) tensors.
    pub(super) fn batchnorm_affine<'a>(
        &mut self,
        arena: &GgmlStaticTensorArena,
        prefix: &str,
        channels: usize,
        eps: f32,
    ) -> Result<(GgmlCpuTensor<'a>, GgmlCpuTensor<'a>), E> {
        let gamma = self.fetch(&format!("{prefix}.weight"), &[channels])?;
        let beta = self.fetch(&format!("{prefix}.bias"), &[channels])?;
        let mean = self.fetch(&format!("{prefix}.running_mean"), &[channels])?;
        let var = self.fetch(&format!("{prefix}.running_var"), &[channels])?;
        let (scale, shift) = ggml_affine::batchnorm_affine(gamma, beta, mean, var, eps);
        let scale_handle = arena.new_tensor_1d_f32(channels, self.bn_scale)?;
        let shift_handle = arena.new_tensor_1d_f32(channels, self.bn_shift)?;
        self.pending.push(Pending {
            handle: scale_handle,
            data: Cow::Owned(scale),
        });
        self.pending.push(Pending {
            handle: shift_handle,
            data: Cow::Owned(shift),
        });
        Ok((
            arena.graph_tensor(scale_handle),
            arena.graph_tensor(shift_handle),
        ))
    }

    pub(super) fn scalar<'a>(
        &mut self,
        arena: &GgmlStaticTensorArena,
        value: f32,
    ) -> Result<GgmlCpuTensor<'a>, E> {
        let handle = arena.new_tensor_2d_f32(1, 1, self.scalar_name)?;
        self.pending.push(Pending {
            handle,
            data: Cow::Owned(vec![value]),
        });
        Ok(arena.graph_tensor(handle))
    }

    pub(super) fn upload(&self, arena: &mut GgmlStaticTensorArena) -> Result<(), E> {
        for p in &self.pending {
            arena.set_f32_slice(p.handle, &p.data, self.weight)?;
        }
        Ok(())
    }
}
