//! One-shot construction of immutable WEIGHTS buffers. Loaded pack views stay
//! with their existing owner; mutable state uses the separate state arena.

use std::borrow::BorrowMut;

use super::{
    ArenaAllocError, GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError as Error,
    GgmlCpuGraphRunner, GgmlStaticTensor as Tensor, GgmlStaticTensorArena, alloc_static_f32, ffi,
};

/// Drop graph-visible handles before their arena, and the arena before its
/// backend. A per-call owner can borrow the runner instead of moving it in.
pub(crate) struct StaticWeights<T, R = GgmlCpuGraphRunner> {
    tensors: T,
    _arena: GgmlStaticTensorArena,
    runner: R,
}

impl<T, R: BorrowMut<GgmlCpuGraphRunner>> StaticWeights<T, R> {
    pub(crate) fn build<'w, E>(
        mut runner: R,
        tensor_count: usize,
        map_error: impl Fn(&'static str, Error) -> E,
        declare: impl FnOnce(&mut StaticWeightBuilder<'_, 'w>) -> Result<T, E>,
    ) -> Result<Self, E> {
        let mut uploads = Vec::new();
        uploads.try_reserve_exact(tensor_count).map_err(|_| {
            map_error(
                "static_tensor_arena",
                Error::UnsupportedInputs {
                    reason: "static weight upload capacity exceeded",
                },
            )
        })?;
        let context = GgmlCpuGraphConfig::metadata_context_bytes(tensor_count);
        let mut arena = runner
            .borrow_mut()
            .start_static_tensor_arena(context)
            .map_err(|e| map_error("static_tensor_arena", e))?;
        let mut builder = StaticWeightBuilder {
            arena: &mut arena,
            uploads,
            tensor_count,
        };
        let tensors = declare(&mut builder)?;
        builder.finish().map_err(|(stage, e)| map_error(stage, e))?;
        Ok(Self {
            tensors,
            _arena: arena,
            runner,
        })
    }

    pub(crate) fn start_graph(&mut self) -> (&T, GgmlCpuGraphBuilder<'_>) {
        (&self.tensors, self.runner.borrow_mut().start_graph())
    }

    pub(crate) fn tensors(&self) -> &T {
        &self.tensors
    }

    pub(crate) fn release_transient_scheduler_working_set(&mut self) -> Result<(), Error> {
        self.runner
            .borrow_mut()
            .release_transient_scheduler_working_set()
    }
}

enum Upload<'w> {
    F32(Tensor, &'w [f32], &'static str),
    F16(Tensor, &'w [u16], &'static str),
    Native(Tensor, &'w [u8], &'static str),
}

/// Only declaration methods can enqueue a handle. No caller can supply a
/// destination arena, submit a foreign handle, or flush the queue twice.
pub(crate) struct StaticWeightBuilder<'a, 'w> {
    arena: &'a mut GgmlStaticTensorArena,
    uploads: Vec<Upload<'w>>,
    tensor_count: usize,
}

impl<'w> StaticWeightBuilder<'_, 'w> {
    pub(crate) const UPLOAD_BYTES: usize = size_of::<Upload<'static>>();

    fn check(&self, dims: &[usize]) -> Result<usize, Error> {
        if self.uploads.len() >= self.tensor_count || dims.is_empty() || dims.contains(&0) {
            return Err(Error::UnsupportedInputs {
                reason: "invalid static weight count or dimensions",
            });
        }
        dims.iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n <= i64::MAX as usize)
            .ok_or(Error::UnsupportedInputs {
                reason: "static weight dimensions overflow",
            })
    }

    pub(crate) fn f32(
        &mut self,
        dims: &[usize],
        data: &'w [f32],
        name: &'static str,
    ) -> Result<Tensor, Error> {
        let expected = self.check(dims)?;
        if expected != data.len() {
            return Err(Error::TensorUploadElementCountMismatch {
                tensor: name.into(),
                expected,
                actual: data.len(),
            });
        }
        let tensor =
            alloc_static_f32(self.arena, dims, expected, name, true).map_err(|e| match e {
                ArenaAllocError::Graph(e) => e,
                ArenaAllocError::UnsupportedRank(_) => Error::UnsupportedWeightTensorRank {
                    tensor: name.into(),
                    rank: dims.len(),
                },
            })?;
        self.uploads.push(Upload::F32(tensor, data, name));
        Ok(tensor)
    }

    pub(crate) fn f16_3d(
        &mut self,
        dims: [usize; 3],
        data: &'w [u16],
        name: &'static str,
    ) -> Result<Tensor, Error> {
        let expected = self.check(&dims)?;
        if expected != data.len() {
            return Err(Error::TensorUploadElementCountMismatch {
                tensor: name.into(),
                expected,
                actual: data.len(),
            });
        }
        let [x, y, z] = dims;
        let tensor = self.arena.new_tensor_3d_f16(x, y, z, name)?;
        self.uploads.push(Upload::F16(tensor, data, name));
        Ok(tensor)
    }

    pub(crate) fn native_matmul(
        &mut self,
        dims: [usize; 2],
        ty: i32,
        data: &'w [u8],
        name: &'static str,
    ) -> Result<Tensor, Error> {
        let elements = self.check(&dims)?;
        let [cols, rows] = dims;
        // ggml asserts on partial quantization blocks. Reject bad rows before
        // entering the allocator, even if the total byte count would match.
        let block = ffi::ggml_blck_size_checked(ty)
            .ok()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0 && cols.is_multiple_of(n))
            .ok_or(Error::UnsupportedInputs {
                reason: "invalid static matmul block layout",
            })?;
        let expected = ffi::ggml_type_size_checked(ty)
            .ok()
            .and_then(|n| n.checked_mul(elements / block))
            .filter(|&n| n != 0)
            .ok_or(Error::UnsupportedInputs {
                reason: "invalid static matmul byte size",
            })?;
        if expected != data.len() {
            return Err(Error::TensorUploadByteSizeMismatch {
                tensor: name.into(),
                expected,
                actual: data.len(),
            });
        }
        let tensor = self
            .arena
            .new_matmul_weight_2d_typed(cols, rows, ty, name)?;
        self.uploads.push(Upload::Native(tensor, data, name));
        Ok(tensor)
    }

    // The first write freezes ggml metadata. All descriptors must therefore
    // be present, even when the caller interleaves different storage types.
    fn finish(self) -> Result<(), (&'static str, Error)> {
        for upload in self.uploads {
            match upload {
                Upload::F32(t, data, name) => self
                    .arena
                    .set_f32_slice(t, data, name)
                    .map_err(|e| ("upload_weight", e))?,
                Upload::F16(t, data, name) => self
                    .arena
                    .set_f16_bits_slice(t, data, name)
                    .map_err(|e| ("upload_weight_f16", e))?,
                Upload::Native(t, data, name) => self
                    .arena
                    .set_bytes_slice(t, data, name)
                    .map_err(|e| ("upload_weight_native", e))?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_weights_borrow_payloads_until_one_flush_then_reuse_the_buffer() {
        let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let mut weights = {
            let mut q8 = [1u8; 34];
            q8[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            let bias = [3.0];
            StaticWeights::build(runner, 2, |_, e| e, |b| {
                let matrix = b.native_matmul([32, 1], ffi::GGML_TYPE_Q8_0, &q8, "matrix")?;
                let offset = b.f32(&[1], &bias, "bias")?;
                assert!(matches!(b.uploads[0], Upload::Native(_, raw, _) if std::ptr::eq(raw, &q8[..])));
                assert!(matches!(b.uploads[1], Upload::F32(_, raw, _) if std::ptr::eq(raw, &bias[..])));
                assert_eq!(b.arena.backend_buffer_capacity_bytes(), None);
                Ok((matrix, offset))
            }).unwrap()
        };
        let capacity = weights._arena.backend_buffer_capacity_bytes().unwrap();
        assert!(capacity >= 38);
        for value in [1.0, 2.0] {
            let ((matrix, bias), mut graph) = weights.start_graph();
            let input = graph.new_tensor_2d_f32(32, 1, "input").unwrap();
            graph.set_input(input).unwrap();
            let product = graph.mul_mat(matrix.as_graph_tensor(), input).unwrap();
            let output = graph.add(product, bias.as_graph_tensor()).unwrap();
            graph.set_output(output).unwrap();
            graph.set_f32_slice(input, &[value; 32], "input").unwrap();
            let result = graph.compute_output_f32(output, 1).unwrap();
            assert!((result[0] - (32.0 * value + 3.0)).abs() < 0.1);
        }
        assert_eq!(
            weights._arena.backend_buffer_capacity_bytes(),
            Some(capacity)
        );
    }

    #[test]
    fn static_weights_reject_bad_declarations_before_upload_and_release_runner() {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let failed = StaticWeights::build(
            &mut runner,
            2,
            |_, e| e,
            |b| {
                b.f32(&[1], &[1.0], "first")?;
                assert!(b.f32(&[0], &[], "zero").is_err());
                assert!(b.f32(&[usize::MAX, 2], &[], "overflow").is_err());
                assert!(b.f32(&[1; 5], &[0.0], "rank").is_err());
                assert!(b.f16_3d([1, 2, 3], &[0; 5], "short").is_err());
                assert!(
                    b.native_matmul([16, 2], ffi::GGML_TYPE_Q8_0, &[0; 34], "row")
                        .is_err()
                );
                assert!(b.native_matmul([32, 1], -1, &[0; 34], "type").is_err());
                assert_eq!(b.arena.backend_buffer_capacity_bytes(), None);
                b.native_matmul([32, 1], ffi::GGML_TYPE_Q8_0, &[0; 33], "short")
            },
        );
        assert!(matches!(
            failed,
            Err(Error::TensorUploadByteSizeMismatch {
                expected: 34,
                actual: 33,
                ..
            })
        ));
        drop(failed);
        StaticWeights::build(
            &mut runner,
            1,
            |_, e| e,
            |b| {
                let weight = b.f32(&[1], &[2.0], "retry")?;
                assert!(b.f32(&[1], &[3.0], "over budget").is_err());
                Ok(weight)
            },
        )
        .unwrap();
    }
}
