#[cfg(test)]
use super::execute::{TEST_TENSOR_READBACK_COUNT, take_test_tensor_readback_status_override};
use super::{
    F32_WIDTH_BYTES, GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuTensor, HashSet,
    I32_WIDTH_BYTES, c_int, c_void, ffi,
};

/// Typed, lifecycle-bound declaration for one graph output. This is the only
/// heterogeneous readback surface: callers declare each already-marked output
/// before execution and receive values in the same order after one compute.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) enum GgmlCpuGraphOutputSpec<'a> {
    F32 {
        tensor: GgmlCpuTensor<'a>,
        expected_len: usize,
    },
    I32 {
        tensor: GgmlCpuTensor<'a>,
        expected_len: usize,
    },
}

/// Value returned by [`GgmlCpuGraphBuilder::compute_declared_outputs`].
#[derive(Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) enum GgmlCpuGraphOutputValue {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

type MixedOutputs = (Vec<Vec<f32>>, Vec<Vec<i32>>);

enum IndexReadback {
    Independent,
    GreedyInputs,
}

/// A graph output paired with proof minted only after the corresponding
/// native compute completed and its output readback succeeded. Evidence is
/// absent when no request-local graph lifecycle collector is installed.
pub(crate) struct GgmlComputeOutput<T> {
    value: T,
    evidence: Option<crate::ggml_runtime::GgmlComputeEvidenceRef>,
}

impl<T> GgmlComputeOutput<T> {
    fn into_raw_parts(self) -> (T, Option<crate::ggml_runtime::GgmlComputeEvidenceRef>) {
        (self.value, self.evidence)
    }

    pub(crate) fn into_parts(self) -> (T, Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>) {
        let (value, evidence) = self.into_raw_parts();
        (
            value,
            evidence.and_then(|evidence| evidence.selection(0, 1)),
        )
    }
}

/// A row-partitioned native output. Each logical row carries a witness minted
/// by the readback layer from the actual buffer length; model code cannot
/// attach an arbitrary row index to a compute after the fact.
pub(crate) struct GgmlComputeRowsOutput<T> {
    value: T,
    evidence: Option<Vec<crate::ggml_runtime::GgmlSelectionEvidenceRef>>,
}

impl<T> GgmlComputeRowsOutput<T> {
    pub(crate) fn into_parts(
        self,
    ) -> (
        T,
        Option<Vec<crate::ggml_runtime::GgmlSelectionEvidenceRef>>,
    ) {
        (self.value, self.evidence)
    }
}

impl<'a> GgmlCpuGraphBuilder<'a> {
    pub(crate) fn compute_output_f32(
        &mut self,
        output: GgmlCpuTensor<'a>,
        expected_len: usize,
    ) -> Result<Vec<f32>, GgmlCpuGraphError> {
        Ok(self
            .compute_output_f32_with_evidence(output, expected_len)?
            .value)
    }

    pub(crate) fn compute_output_f32_with_evidence(
        &mut self,
        output: GgmlCpuTensor<'a>,
        expected_len: usize,
    ) -> Result<GgmlComputeOutput<Vec<f32>>, GgmlCpuGraphError> {
        let output = self.compute_outputs_f32_with_evidence(&[(output, expected_len)])?;
        let (mut values, evidence) = output.into_raw_parts();
        Ok(GgmlComputeOutput {
            value: values.remove(0),
            evidence,
        })
    }

    pub(crate) fn compute_output_f32_rows_with_evidence(
        &mut self,
        output: GgmlCpuTensor<'a>,
        row_width: usize,
        row_count: usize,
    ) -> Result<GgmlComputeRowsOutput<Vec<f32>>, GgmlCpuGraphError> {
        if row_width == 0 || row_count == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "row-partitioned output dimensions must be positive",
            });
        }
        let expected_len =
            row_width
                .checked_mul(row_count)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "row-partitioned output element count overflow",
                })?;
        let output = self.compute_output_f32_with_evidence(output, expected_len)?;
        self.bind_output_rows(output, row_count)
    }

    fn bind_output_rows<T>(
        &mut self,
        output: GgmlComputeOutput<T>,
        row_count: usize,
    ) -> Result<GgmlComputeRowsOutput<T>, GgmlCpuGraphError> {
        let (value, compute) = output.into_raw_parts();
        let evidence = if let Some(compute) = compute {
            let mut rows = Vec::with_capacity(row_count);
            for output_index in 0..row_count {
                let Some(row) = compute.selection(output_index, row_count) else {
                    return Err(self.fail_output_evidence(
                        "readback layer could not mint a bounded output-row witness",
                    ));
                };
                rows.push(row);
            }
            Some(rows)
        } else {
            None
        };
        Ok(GgmlComputeRowsOutput { value, evidence })
    }

    /// One `ggml_backend_tensor_get` per CTC/argmax row waits on a discrete
    /// GPU fence per frame. Cap the host transfer so PeakWS does not hold the
    /// full logit matrix beside live compute buffers, but batch enough rows
    /// that Vulkan/HIP pay one copy+fence per chunk. The visitor still sees
    /// exactly one row.
    const ROW_READBACK_CHUNK_BYTES: usize = 4 * 1024 * 1024;

    /// Computes once, then visits each output row from a reused host buffer.
    /// Callers that can consume a row immediately (CTC greedy, argmax) must
    /// use this instead of materializing the full host matrix while backend
    /// compute buffers are still live.
    pub(crate) fn compute_output_f32_rows_for_each<F>(
        &mut self,
        output: GgmlCpuTensor<'a>,
        row_width: usize,
        row_count: usize,
        mut visit: F,
    ) -> Result<Option<Vec<crate::ggml_runtime::GgmlSelectionEvidenceRef>>, GgmlCpuGraphError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), GgmlCpuGraphError>,
    {
        if row_width == 0 || row_count == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "row-partitioned output dimensions must be positive",
            });
        }
        let expected_len =
            row_width
                .checked_mul(row_count)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "row-partitioned output element count overflow",
                })?;
        let row_nbytes =
            row_width
                .checked_mul(F32_WIDTH_BYTES)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "row byte width overflow",
                })?;
        let expected_nbytes = expected_len.checked_mul(F32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.ensure_not_poisoned()?;
        self.ensure_tensor_type(
            output,
            ffi::GGML_TYPE_F32,
            "compute_output_f32_rows_for_each",
        )?;
        let actual_nbytes = self.tensor_nbytes(output);
        if actual_nbytes != expected_nbytes {
            return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                expected: expected_nbytes,
                actual: actual_nbytes,
            });
        }

        let graph_prepared = self.prepared_graph.is_some();
        let graph = if let Some(graph) = self.prepared_graph {
            graph
        } else {
            self.ensure_backend_buffer()?;
            self.build_forward_graph(&[output])?
        };
        if self.scheduler.is_some() && !graph_prepared {
            self.allocate_scheduler_graph_for_compute(graph)?;
        }
        self.compute_graph_with_memory_gate(graph)?;

        let rows_per_chunk = Self::ROW_READBACK_CHUNK_BYTES
            .checked_div(row_nbytes)
            .filter(|&rows| rows > 0)
            .unwrap_or(1)
            .min(row_count);
        let chunk_len =
            row_width
                .checked_mul(rows_per_chunk)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "row-partitioned output element count overflow",
                })?;
        let mut chunk = vec![0.0f32; chunk_len];
        let mut compute_evidence = None;
        let mut evidence_rows = if self.lifecycle.is_some() {
            Some(Vec::with_capacity(row_count))
        } else {
            None
        };
        let mut row_index = 0usize;
        while row_index < row_count {
            let rows_this = (row_count - row_index).min(rows_per_chunk);
            let offset =
                row_index
                    .checked_mul(row_nbytes)
                    .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "row byte offset overflow",
                    })?;
            let chunk_nbytes =
                rows_this
                    .checked_mul(row_nbytes)
                    .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "row-partitioned output byte width overflow",
                    })?;
            let status = unsafe {
                read_tensor_bytes(
                    output.raw.as_ptr(),
                    chunk.as_mut_ptr().cast::<c_void>(),
                    offset,
                    chunk_nbytes,
                )
            };
            if row_index == 0 {
                let output_evidence = self.finish_output_read(status, expected_nbytes)?;
                if self.lifecycle.is_some() && output_evidence.is_none() {
                    return Err(self.fail_output_evidence(
                        "successful output readback did not produce a compute evidence ref",
                    ));
                }
                compute_evidence = output_evidence;
            } else {
                self.finish_readback_status(status)?;
            }
            for local_index in 0..rows_this {
                let abs_index = row_index + local_index;
                let start = local_index * row_width;
                let row = &chunk[start..start + row_width];
                if let Some(rows) = evidence_rows.as_mut() {
                    let Some(row_evidence) = compute_evidence
                        .as_ref()
                        .and_then(|compute| compute.selection(abs_index, row_count))
                    else {
                        return Err(self.fail_output_evidence(
                            "readback layer could not mint a bounded output-row witness",
                        ));
                    };
                    rows.push(row_evidence);
                }
                visit(abs_index, row)?;
            }
            row_index += rows_this;
        }
        Ok(evidence_rows)
    }

    /// Executes the graph once and reads every declared output in declaration
    /// order. The declaration is checked before allocation/compute, so a bad
    /// type, shape, ownership, output flag, or duplicate cannot trigger a
    /// partial execution or a second retry.
    #[allow(dead_code)]
    pub(crate) fn compute_declared_outputs(
        &mut self,
        outputs: &[GgmlCpuGraphOutputSpec<'a>],
    ) -> Result<Vec<GgmlCpuGraphOutputValue>, GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if outputs.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "at least one output tensor is required",
            });
        }

        let mut validated = Vec::with_capacity(outputs.len());
        let mut seen = HashSet::with_capacity(outputs.len());
        for output in outputs {
            let (tensor, expected_type, expected_len) = match *output {
                GgmlCpuGraphOutputSpec::F32 {
                    tensor,
                    expected_len,
                } => (tensor, ffi::GGML_TYPE_F32, expected_len),
                GgmlCpuGraphOutputSpec::I32 {
                    tensor,
                    expected_len,
                } => (tensor, ffi::GGML_TYPE_I32, expected_len),
            };
            self.validate_declared_output(tensor, expected_type, expected_len, &mut seen)?;
            let element_width = if expected_type == ffi::GGML_TYPE_F32 {
                F32_WIDTH_BYTES
            } else {
                I32_WIDTH_BYTES
            };
            let expected_nbytes = expected_len.checked_mul(element_width).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte width overflow",
                },
            )?;
            validated.push((tensor, expected_type, expected_len, expected_nbytes));
        }

        let graph_prepared = self.prepared_graph.is_some();
        let graph = if let Some(graph) = self.prepared_graph {
            graph
        } else {
            self.ensure_backend_buffer()?;
            self.build_forward_graph_iter(validated.iter().map(|(tensor, _, _, _)| *tensor))?
        };
        if self.scheduler.is_some() && !graph_prepared {
            self.allocate_scheduler_graph_for_compute(graph)?;
        }
        self.compute_graph_with_memory_gate(graph)?;

        let mut results = Vec::with_capacity(validated.len());
        for (tensor, expected_type, expected_len, expected_nbytes) in validated {
            if expected_type == ffi::GGML_TYPE_F32 {
                let mut values = vec![0.0_f32; expected_len];
                let status = unsafe {
                    read_tensor_bytes(
                        tensor.raw.as_ptr(),
                        values.as_mut_ptr().cast::<c_void>(),
                        0,
                        expected_nbytes,
                    )
                };
                self.finish_output_read(status, expected_nbytes)?;
                results.push(GgmlCpuGraphOutputValue::F32(values));
            } else {
                let mut values = vec![0_i32; expected_len];
                let status = unsafe {
                    read_tensor_bytes(
                        tensor.raw.as_ptr(),
                        values.as_mut_ptr().cast::<c_void>(),
                        0,
                        expected_nbytes,
                    )
                };
                self.finish_output_read(status, expected_nbytes)?;
                results.push(GgmlCpuGraphOutputValue::I32(values));
            }
        }
        Ok(results)
    }

    pub(crate) fn compute_outputs_f32(
        &mut self,
        outputs: &[(GgmlCpuTensor<'a>, usize)],
    ) -> Result<Vec<Vec<f32>>, GgmlCpuGraphError> {
        Ok(self.compute_outputs_f32_with_evidence(outputs)?.value)
    }

    /// The first output is the primary buffer bound by the returned witness.
    /// Later outputs are auxiliary state/attention: checked readbacks, never
    /// additional selection buffers under that same compute identity.
    pub(crate) fn compute_outputs_f32_with_evidence(
        &mut self,
        outputs: &[(GgmlCpuTensor<'a>, usize)],
    ) -> Result<GgmlComputeOutput<Vec<Vec<f32>>>, GgmlCpuGraphError> {
        self.read_f32_outputs(outputs, None)
    }

    /// A fused set of homogeneous logits matrices. Read every tensor in
    /// forward order before sealing a single row partition. This is distinct
    /// from a primary tensor followed by unrelated auxiliary state.
    pub(crate) fn compute_logits_matrices_with_evidence(
        &mut self,
        outputs: &[(GgmlCpuTensor<'a>, usize)],
        vocab: usize,
    ) -> Result<GgmlComputeRowsOutput<Vec<Vec<f32>>>, GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        let mut bytes = 0usize;
        for (index, &(tensor, len)) in outputs.iter().enumerate() {
            let [width, rows, planes, batches] = self.tensor_shape_4d(tensor)?;
            if width != vocab
                || planes != 1
                || batches != 1
                || width.checked_mul(rows) != Some(len)
                || outputs[..index]
                    .iter()
                    .any(|(prior, _)| prior.raw == tensor.raw)
            {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "expected distinct complete logits matrices of one vocabulary",
                });
            }
            self.ensure_tensor_contiguous(tensor, "logits matrix readback")?;
            bytes = bytes.checked_add(self.tensor_nbytes(tensor)).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "combined logits byte count overflow",
                },
            )?;
        }
        // read_f32_outputs rejects empty sets and checks every f32 shape and
        // byte count before executing the graph. All native dimensions are positive.
        let output = self.read_f32_outputs(outputs, Some(bytes))?;
        self.bind_output_rows(output, bytes / F32_WIDTH_BYTES / vocab)
    }

    fn read_f32_outputs(
        &mut self,
        outputs: &[(GgmlCpuTensor<'a>, usize)],
        matrix_bytes: Option<usize>,
    ) -> Result<GgmlComputeOutput<Vec<Vec<f32>>>, GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if outputs.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "at least one output tensor is required",
            });
        }
        let mut output_nbytes = Vec::with_capacity(outputs.len());
        for (output, expected_len) in outputs {
            self.ensure_tensor_type(*output, ffi::GGML_TYPE_F32, "compute_outputs_f32 output")?;
            let expected_nbytes = expected_len.checked_mul(F32_WIDTH_BYTES).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte width overflow",
                },
            )?;
            let actual_nbytes = self.tensor_nbytes(*output);
            if actual_nbytes != expected_nbytes {
                return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                    expected: expected_nbytes,
                    actual: actual_nbytes,
                });
            }
            output_nbytes.push(actual_nbytes);
        }

        let output_tensors = outputs
            .iter()
            .map(|(output, _)| *output)
            .collect::<Vec<_>>();
        let graph_prepared = self.prepared_graph.is_some();
        let graph = if let Some(graph) = self.prepared_graph {
            graph
        } else {
            self.ensure_backend_buffer()?;
            self.build_forward_graph(&output_tensors)?
        };

        if self.scheduler.is_some() && !graph_prepared {
            self.allocate_scheduler_graph_for_compute(graph)?;
        }
        self.compute_graph_with_memory_gate(graph)?;

        let mut results = Vec::with_capacity(outputs.len());
        let mut compute_evidence = None;
        for (index, ((output, expected_len), output_nbytes)) in
            outputs.iter().zip(output_nbytes).enumerate()
        {
            let mut values = vec![0.0f32; *expected_len];
            let status = unsafe {
                read_tensor_bytes(
                    output.raw.as_ptr(),
                    values.as_mut_ptr().cast::<c_void>(),
                    0,
                    output_nbytes,
                )
            };
            if matrix_bytes.map_or(index == 0, |_| index + 1 == outputs.len()) {
                compute_evidence =
                    self.finish_output_read(status, matrix_bytes.unwrap_or(output_nbytes))?;
                if self.lifecycle.is_some() && compute_evidence.is_none() {
                    return Err(self.fail_output_evidence(
                        "successful f32 readback did not produce a compute evidence ref",
                    ));
                }
            } else {
                self.finish_readback_status(status)?;
            }
            results.push(values);
        }
        Ok(GgmlComputeOutput {
            value: results,
            evidence: compute_evidence,
        })
    }

    /// Computes one graph and reads each f32 output directly into storage
    /// admitted and allocated by the caller. This path never creates a
    /// per-output payload `Vec`; it is intended for large decoder-state taps
    /// whose host owner must exist before backend graph admission begins.
    ///
    /// Every tensor/target shape is validated before native compute. No target
    /// is touched unless that one compute returns success, preserving the same
    /// zero-readback-on-terminal-failure contract as `compute_outputs_f32`.
    pub(crate) fn compute_outputs_into_f32(
        &mut self,
        outputs: &mut [(GgmlCpuTensor<'a>, &mut [f32])],
    ) -> Result<(), GgmlCpuGraphError> {
        let _ = self.compute_outputs_into_f32_with_evidence(outputs)?;
        Ok(())
    }

    /// Same direct-into-caller-storage readback as [`Self::compute_outputs_into_f32`],
    /// but keeps the compute witness minted by reading the first output.
    /// That primary buffer contains the selection logits; later buffers are
    /// auxiliary state and cannot borrow its selection witness. Any failed
    /// auxiliary read still poisons the graph and fails the entire operation.
    /// Seq2seq token-step receipts must use this; dropping the ref is how
    /// growing-KV Granite steps recorded tokens with `compute: None`.
    pub(crate) fn compute_outputs_into_f32_with_evidence(
        &mut self,
        outputs: &mut [(GgmlCpuTensor<'a>, &mut [f32])],
    ) -> Result<Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>, GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if outputs.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "at least one output tensor is required",
            });
        }
        for (output, target) in outputs.iter() {
            self.ensure_tensor_type(
                *output,
                ffi::GGML_TYPE_F32,
                "compute_outputs_into_f32 output",
            )?;
            let expected_nbytes = target.len().checked_mul(F32_WIDTH_BYTES).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte width overflow",
                },
            )?;
            let actual_nbytes = self.tensor_nbytes(*output);
            if actual_nbytes != expected_nbytes {
                return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                    expected: expected_nbytes,
                    actual: actual_nbytes,
                });
            }
        }

        let graph_prepared = self.prepared_graph.is_some();
        let graph = if let Some(graph) = self.prepared_graph {
            graph
        } else {
            self.ensure_backend_buffer()?;
            self.build_forward_graph_iter(outputs.iter().map(|(output, _)| *output))?
        };
        if self.scheduler.is_some() && !graph_prepared {
            self.allocate_scheduler_graph_for_compute(graph)?;
        }
        self.compute_graph_with_memory_gate(graph)?;

        let mut compute_evidence = None;
        for (index, (output, target)) in outputs.iter_mut().enumerate() {
            let nbytes = target.len() * F32_WIDTH_BYTES;
            let status = unsafe {
                read_tensor_bytes(
                    output.raw.as_ptr(),
                    target.as_mut_ptr().cast::<c_void>(),
                    0,
                    nbytes,
                )
            };
            if index == 0 {
                compute_evidence = self.finish_output_read(status, nbytes)?;
                if self.lifecycle.is_some() && compute_evidence.is_none() {
                    return Err(self.fail_output_evidence(
                        "successful primary readback did not produce a compute evidence ref",
                    ));
                }
            } else {
                self.finish_readback_status(status)?;
            }
        }
        Ok(compute_evidence.and_then(|evidence| evidence.selection(0, 1)))
    }

    /// Compatibility surface for existing family graphs. Unlike
    /// `compute_declared_outputs`, these tensors may be persistent external
    /// state taps that ggml intentionally does not mark as outputs. It still
    /// validates every requested type/byte width before one graph compute and
    /// never exposes a raw readback operation.
    pub(crate) fn compute_outputs_f32_i32(
        &mut self,
        f32_outputs: &[(GgmlCpuTensor<'a>, usize)],
        i32_outputs: &[(GgmlCpuTensor<'a>, usize)],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<i32>>), GgmlCpuGraphError> {
        Ok(self
            .compute_mixed_outputs(f32_outputs, i32_outputs, IndexReadback::Independent)?
            .value)
    }

    /// Bind each vocabulary row to the compute that produced it. The
    /// auxiliary indices are the actual inputs selected inside that graph.
    pub(crate) fn compute_greedy_block(
        &mut self,
        logits: GgmlCpuTensor<'a>,
        inputs: GgmlCpuTensor<'a>,
        vocab: usize,
        count: usize,
    ) -> Result<(GgmlComputeRowsOutput<Vec<f32>>, Vec<i32>), GgmlCpuGraphError> {
        self.ensure_tensor_shape_prefix_matches(logits, &[vocab, count], "greedy block logits")?;
        self.ensure_tensor_shape_prefix_matches(inputs, &[count], "greedy block inputs")?;
        let length = vocab
            .checked_mul(count)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "greedy block logit count overflow",
            })?;
        let output = self.compute_mixed_outputs(
            &[(logits, length)],
            &[(inputs, count)],
            IndexReadback::GreedyInputs,
        )?;
        let ((mut rows, mut ids), evidence) = output.into_raw_parts();
        if self.lifecycle.is_some() && evidence.is_none() {
            return Err(
                self.fail_output_evidence("greedy block primary readback missing compute evidence")
            );
        }
        let rows = self.bind_output_rows(
            GgmlComputeOutput {
                value: rows.remove(0),
                evidence,
            },
            count,
        )?;
        Ok((rows, ids.remove(0)))
    }

    fn compute_mixed_outputs(
        &mut self,
        f32_outputs: &[(GgmlCpuTensor<'a>, usize)],
        i32_outputs: &[(GgmlCpuTensor<'a>, usize)],
        index_readback: IndexReadback,
    ) -> Result<GgmlComputeOutput<MixedOutputs>, GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if f32_outputs.is_empty() && i32_outputs.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "at least one output tensor is required",
            });
        }

        let mut f32_output_nbytes = Vec::with_capacity(f32_outputs.len());
        for (output, expected_len) in f32_outputs {
            self.ensure_tensor_type(
                *output,
                ffi::GGML_TYPE_F32,
                "compute_outputs_f32_i32 f32 output",
            )?;
            let expected_nbytes = expected_len.checked_mul(F32_WIDTH_BYTES).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte width overflow",
                },
            )?;
            let actual_nbytes = self.tensor_nbytes(*output);
            if actual_nbytes != expected_nbytes {
                return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                    expected: expected_nbytes,
                    actual: actual_nbytes,
                });
            }
            f32_output_nbytes.push(actual_nbytes);
        }

        let mut i32_output_nbytes = Vec::with_capacity(i32_outputs.len());
        for (output, expected_len) in i32_outputs {
            self.ensure_tensor_type(
                *output,
                ffi::GGML_TYPE_I32,
                "compute_outputs_f32_i32 i32 output",
            )?;
            let expected_nbytes = expected_len.checked_mul(I32_WIDTH_BYTES).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte width overflow",
                },
            )?;
            let actual_nbytes = self.tensor_nbytes(*output);
            if actual_nbytes != expected_nbytes {
                return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                    expected: expected_nbytes,
                    actual: actual_nbytes,
                });
            }
            i32_output_nbytes.push(actual_nbytes);
        }

        let mut output_tensors = Vec::with_capacity(f32_outputs.len() + i32_outputs.len());
        output_tensors.extend(f32_outputs.iter().map(|(output, _)| *output));
        output_tensors.extend(i32_outputs.iter().map(|(output, _)| *output));
        let graph_prepared = self.prepared_graph.is_some();
        let graph = if let Some(graph) = self.prepared_graph {
            graph
        } else {
            self.ensure_backend_buffer()?;
            self.build_forward_graph(&output_tensors)?
        };

        if self.scheduler.is_some() && !graph_prepared {
            self.allocate_scheduler_graph_for_compute(graph)?;
        }
        self.compute_graph_with_memory_gate(graph)?;

        let mut primary_evidence = None;
        let mut f32_results = Vec::with_capacity(f32_outputs.len());
        for ((output, expected_len), output_nbytes) in f32_outputs.iter().zip(f32_output_nbytes) {
            let mut values = vec![0.0f32; *expected_len];
            let status = unsafe {
                read_tensor_bytes(
                    output.raw.as_ptr(),
                    values.as_mut_ptr().cast::<c_void>(),
                    0,
                    output_nbytes,
                )
            };
            let evidence = self.finish_output_read(status, output_nbytes)?;
            if f32_results.is_empty() {
                primary_evidence = evidence;
            }
            f32_results.push(values);
        }

        let mut i32_results = Vec::with_capacity(i32_outputs.len());
        for ((output, expected_len), output_nbytes) in i32_outputs.iter().zip(i32_output_nbytes) {
            let mut values = vec![0_i32; *expected_len];
            let status = unsafe {
                read_tensor_bytes(
                    output.raw.as_ptr(),
                    values.as_mut_ptr().cast::<c_void>(),
                    0,
                    output_nbytes,
                )
            };
            // Greedy IDs are decoder inputs. Only the logits are a selection buffer.
            match index_readback {
                IndexReadback::Independent => {
                    self.finish_output_read(status, output_nbytes)?;
                }
                IndexReadback::GreedyInputs => self.finish_readback_status(status)?,
            }
            i32_results.push(values);
        }

        Ok(GgmlComputeOutput {
            value: (f32_results, i32_results),
            evidence: primary_evidence,
        })
    }

    pub(crate) fn compute_side_effects(&mut self) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if self.side_effect_roots.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "at least one side-effect root is required",
            });
        }
        let graph_prepared = self.prepared_graph.is_some();
        let graph = if let Some(graph) = self.prepared_graph {
            graph
        } else {
            self.ensure_backend_buffer()?;
            self.build_forward_graph(&[])?
        };

        if self.scheduler.is_some() && !graph_prepared {
            self.allocate_scheduler_graph_for_compute(graph)?;
        }
        self.compute_graph_with_memory_gate(graph)?;
        Ok(())
    }

    pub(crate) fn compute_output_i32(
        &mut self,
        output: GgmlCpuTensor<'a>,
        expected_len: usize,
    ) -> Result<Vec<i32>, GgmlCpuGraphError> {
        Ok(self
            .compute_output_i32_with_evidence(output, expected_len)?
            .value)
    }

    pub(crate) fn compute_output_i32_with_evidence(
        &mut self,
        output: GgmlCpuTensor<'a>,
        expected_len: usize,
    ) -> Result<GgmlComputeOutput<Vec<i32>>, GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        self.ensure_tensor_type(output, ffi::GGML_TYPE_I32, "compute_output_i32 output")?;
        let expected_nbytes = expected_len.checked_mul(I32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        let output_nbytes = self.tensor_nbytes(output);
        if output_nbytes != expected_nbytes {
            return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                expected: expected_nbytes,
                actual: output_nbytes,
            });
        }

        let graph_prepared = self.prepared_graph.is_some();
        let graph = if let Some(graph) = self.prepared_graph {
            graph
        } else {
            self.ensure_backend_buffer()?;
            self.build_forward_graph(&[output])?
        };

        if self.scheduler.is_some() && !graph_prepared {
            self.allocate_scheduler_graph_for_compute(graph)?;
        }
        self.compute_graph_with_memory_gate(graph)?;

        let mut values = vec![0_i32; expected_len];
        let status = unsafe {
            read_tensor_bytes(
                output.raw.as_ptr(),
                values.as_mut_ptr().cast::<c_void>(),
                0,
                output_nbytes,
            )
        };
        let evidence = self.finish_output_read(status, output_nbytes)?;
        if self.lifecycle.is_some() && evidence.is_none() {
            return Err(self.fail_output_evidence(
                "successful i32 output readback did not produce a compute evidence ref",
            ));
        }
        Ok(GgmlComputeOutput {
            value: values,
            evidence,
        })
    }
}

/// Thin wrapper around `ggml_backend_tensor_get` used by every production
/// readback call site, so the terminal-failure regression tests can observe
/// how many actual tensor reads happen (must be zero after a poisoned graph
/// compute -- see `finish_compute_result`/`ensure_not_poisoned`).
pub(super) unsafe fn read_tensor_bytes(
    tensor: *mut c_void,
    data: *mut c_void,
    offset: usize,
    size: usize,
) -> c_int {
    #[cfg(test)]
    {
        TEST_TENSOR_READBACK_COUNT.with(|count| count.set(count.get() + 1));
        if let Some(status) = take_test_tensor_readback_status_override() {
            return status;
        }
    }
    unsafe { ffi::ggml_backend_tensor_get(tensor, data, offset, size) }
}
