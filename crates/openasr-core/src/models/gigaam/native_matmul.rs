//! Native ggml binding for encoder matmul payloads. Pack admission is external.
use crate::ggml_runtime::{
    GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GgmlCpuGraphBuilder, GgmlCpuGraphError as Error,
    GgmlCpuGraphRunner, GgmlCpuTensor, GgmlStaticTensor, GgmlStaticTensorArena,
    GgufWeightTensorPayload, ggml_row_size_bytes,
};
use crate::models::pack_quant::{PackQuant, QuantizedAxis, TensorRole, classify_quant_tensor_role};

#[derive(Clone, Copy)]
pub(crate) enum EncoderMatmulRole {
    Acoustic,
    FeedForward,
    TiedStackProjection,
}

/// Owns the arena throughout allocation, upload and graph use. No raw tensor
/// handle or mutable arena escapes this boundary. All leaves are allocated
/// before `finish` commits the backend buffer and uploads their payloads.
pub(crate) struct EncoderMatmulBuilder<'a, 'p> {
    // Keep the runner alive until after the arena on every failure path.
    arena: GgmlStaticTensorArena,
    runner: GgmlCpuGraphRunner,
    pending:
        std::collections::BTreeMap<String, (GgmlStaticTensor, &'a GgufWeightTensorPayload<'p>)>,
}
pub(crate) struct EncoderMatmulOwner {
    // Rust drops fields in declaration order: arena before its backend runner.
    arena: GgmlStaticTensorArena,
    runner: std::cell::RefCell<GgmlCpuGraphRunner>,
    tensors: std::collections::BTreeMap<String, GgmlStaticTensor>,
}
impl<'a, 'p> EncoderMatmulBuilder<'a, 'p> {
    pub(crate) fn new(runner: GgmlCpuGraphRunner, context_bytes: usize) -> Result<Self, Error> {
        let arena = runner.start_static_tensor_arena(context_bytes)?;
        Ok(Self {
            arena,
            runner,
            pending: std::collections::BTreeMap::new(),
        })
    }
    pub(crate) fn add(
        &mut self,
        payload: &'a GgufWeightTensorPayload<'p>,
        input: usize,
        output: usize,
        tier: PackQuant,
        role: EncoderMatmulRole,
    ) -> Result<(), Error> {
        validate(payload, input, output, tier, role)?;
        if self.pending.contains_key(&payload.metadata.name) {
            return Err(Error::UnsupportedInputs {
                reason: "duplicate gigaam encoder matmul name",
            });
        }
        let tensor = self.arena.new_matmul_weight_2d_typed(
            input,
            output,
            payload.element_type.ggml_type(),
            "gigaam_encoder_matmul",
        )?;
        self.pending
            .insert(payload.metadata.name.clone(), (tensor, payload));
        Ok(())
    }
    pub(crate) fn finish(mut self) -> Result<EncoderMatmulOwner, Error> {
        let mut tensors = std::collections::BTreeMap::new();
        for (name, (tensor, payload)) in self.pending {
            self.arena.set_weight_tensor_from_payload(tensor, payload)?;
            tensors.insert(name, tensor);
        }
        Ok(EncoderMatmulOwner {
            arena: self.arena,
            runner: std::cell::RefCell::new(self.runner),
            tensors,
        })
    }
}
impl EncoderMatmulOwner {
    pub(crate) fn execution(&self) -> Result<EncoderMatmulExecution<'_>, Error> {
        let runner = self
            .runner
            .try_borrow_mut()
            .map_err(|_| Error::UnsupportedInputs {
                reason: "gigaam encoder runner already in use",
            })?;
        Ok(EncoderMatmulExecution { runner })
    }
    pub(crate) fn len(&self) -> usize {
        self.tensors.len()
    }
    /// Use the returned view with a graph from this owner's execution guard.
    /// The shared graph API does not itself prove cross-backend provenance.
    pub(crate) fn tensor<'a>(&'a self, name: &str) -> Result<GgmlCpuTensor<'a>, Error> {
        let tensor = *self.tensors.get(name).ok_or(Error::UnsupportedInputs {
            reason: "unknown gigaam encoder matmul name",
        })?;
        Ok(self.arena.graph_tensor(tensor))
    }
}

/// An execution borrow deliberately exposes no mutable runner reference, so
/// the backend backing the arena cannot be replaced while the owner lives.
pub(crate) struct EncoderMatmulExecution<'a> {
    runner: std::cell::RefMut<'a, GgmlCpuGraphRunner>,
}
impl EncoderMatmulExecution<'_> {
    pub(crate) fn start_graph(&mut self) -> GgmlCpuGraphBuilder<'_> {
        self.runner.start_graph()
    }
}

fn uses_q4(tier: PackQuant, role: EncoderMatmulRole, input: usize) -> bool {
    tier == PackQuant::Q4_K
        && matches!(role, EncoderMatmulRole::FeedForward)
        && input.is_multiple_of(256)
}

fn validate(
    payload: &GgufWeightTensorPayload<'_>,
    input: usize,
    output: usize,
    tier: PackQuant,
    role: EncoderMatmulRole,
) -> Result<(), Error> {
    if input == 0 || output == 0 || payload.dims.as_slice() != [input, output] {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam encoder matmul expects [input, output] dimensions",
        });
    }
    let elements = input.checked_mul(output).ok_or(Error::UnsupportedInputs {
        reason: "gigaam encoder matmul element count overflow",
    })?;
    let in64 = u64::try_from(input).map_err(|_| Error::UnsupportedInputs {
        reason: "gigaam encoder input width overflow",
    })?;
    let out64 = u64::try_from(output).map_err(|_| Error::UnsupportedInputs {
        reason: "gigaam encoder output width overflow",
    })?;
    if payload.num_elements != elements
        || payload.metadata.dims.as_slice() != [in64, out64]
        || payload.metadata.ggml_type != payload.element_type.ggml_type()
    {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam encoder matmul payload metadata mismatch",
        });
    }
    let expected = match (tier, role) {
        (PackQuant::Q3_K, _) => {
            return Err(Error::UnsupportedInputs {
                reason: "gigaam Q3 tier is not part of this binding",
            });
        }
        (PackQuant::Fp16, _) | (_, EncoderMatmulRole::TiedStackProjection) => GGML_TYPE_F16,
        _ if uses_q4(tier, role, input) => GGML_TYPE_Q4_K,
        (
            PackQuant::Q8_0 | PackQuant::Q4_K,
            EncoderMatmulRole::Acoustic | EncoderMatmulRole::FeedForward,
        ) => {
            let policy = classify_quant_tensor_role(
                &[in64, out64],
                tier,
                TensorRole::AcousticEncoderMatrix,
                QuantizedAxis::First,
            );
            if policy.map(|t| t.ggml_type()) != Some(GGML_TYPE_Q8_0) {
                return Err(Error::UnsupportedInputs {
                    reason: "gigaam acoustic matmul is not eligible for native Q8",
                });
            }
            GGML_TYPE_Q8_0
        }
    };
    let canonical = match expected {
        GGML_TYPE_F16 => matches!(
            payload.element_type,
            crate::ggml_runtime::GgufWeightTensorElementType::F16
        ),
        GGML_TYPE_Q8_0 | GGML_TYPE_Q4_K => matches!(
            payload.element_type,
            crate::ggml_runtime::GgufWeightTensorElementType::RawGgml {
                ggml_type: GGML_TYPE_Q8_0 | GGML_TYPE_Q4_K
            }
        ),
        _ => false,
    };
    if !canonical || payload.element_type.ggml_type() != expected {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam encoder matmul type does not match tier or tied projection policy",
        });
    }
    let row = ggml_row_size_bytes(expected, input).ok_or(Error::UnsupportedInputs {
        reason: "gigaam encoder matmul invalid row layout",
    })?;
    let bytes = row.checked_mul(output).ok_or(Error::UnsupportedInputs {
        reason: "gigaam encoder matmul byte count overflow",
    })?;
    if payload.bytes.len() != bytes || payload.metadata.size_bytes != bytes as u64 {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam encoder matmul payload byte count mismatch",
        });
    }
    // Q4_K stores two little-endian binary16 scales (d, dmin) per 256 weights.
    let (stride, scale_bytes) = match expected {
        GGML_TYPE_Q4_K => (144, 4),
        GGML_TYPE_Q8_0 => (34, 2),
        _ => (2, 2),
    };
    if payload.bytes.chunks_exact(stride).any(|block| {
        block[..scale_bytes]
            .chunks_exact(2)
            .any(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7c00 == 0x7c00)
    }) {
        return Err(Error::UnsupportedInputs {
            reason: "gigaam encoder matmul contains non-finite weight or block scale",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{
        GgmlCpuGraphConfig, GgmlCpuGraphRunner, GgufTensorMetadata, GgufWeightTensorElementType,
        GgufWriteTensorType, quantize_f32_to_ggml_tensor_data,
    };
    fn metadata(dims: &[u64], ty: i32, n: usize) -> GgufTensorMetadata {
        GgufTensorMetadata {
            name: "test.weight".into(),
            dims: dims.to_vec(),
            ggml_type: ty,
            type_name: "test".into(),
            size_bytes: n as u64,
            offset_bytes: 0,
        }
    }
    #[test]
    fn feed_forward_q4_checks_both_scales_in_every_block() {
        let bytes =
            quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q4_K, &[512, 2], &[1.; 1024])
                .unwrap();
        let meta = metadata(&[512, 2], GGML_TYPE_Q4_K, bytes.len());
        let check = |data: &[u8], tier, role| {
            validate(
                &GgufWeightTensorPayload {
                    metadata: &meta,
                    bytes: data,
                    dims: vec![512, 2],
                    num_elements: 1024,
                    element_type: GgufWeightTensorElementType::RawGgml {
                        ggml_type: GGML_TYPE_Q4_K,
                    },
                },
                512,
                2,
                tier,
                role,
            )
        };
        let role = EncoderMatmulRole::FeedForward;
        check(&bytes, PackQuant::Q4_K, role).unwrap();
        assert!(check(&bytes, PackQuant::Q8_0, role).is_err());
        assert!(
            check(
                &bytes,
                PackQuant::Q4_K,
                EncoderMatmulRole::TiedStackProjection
            )
            .is_err()
        );
        for block in 0..4 {
            for offset in [0, 2] {
                for bits in [0x7c00_u16, 0xfc00, 0x7e00, 0xfe01] {
                    let mut bad = bytes.clone();
                    let start = block * 144 + offset;
                    bad[start..start + 2].copy_from_slice(&bits.to_le_bytes());
                    assert!(check(&bad, PackQuant::Q4_K, role).is_err());
                }
            }
        }
    }
    #[test]
    fn rejects_nonfinite_f16_and_every_q8_scale_at_binding() {
        let good: Vec<f32> = (0..512).map(|v| (v as f32 * 0.01).sin()).collect();
        let q8 =
            quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q8_0, &[256, 2], &good).unwrap();
        let meta = metadata(&[256, 2], GGML_TYPE_Q8_0, q8.len());
        for bits in [0x7c00_u16, 0xfc00, 0x7e00, 0xfe01] {
            for block in [0, q8.len() / 68, q8.len() / 34 - 1] {
                let mut bad = q8.clone();
                bad[block * 34..block * 34 + 2].copy_from_slice(&bits.to_le_bytes());
                let payload = GgufWeightTensorPayload {
                    metadata: &meta,
                    bytes: &bad,
                    dims: vec![256, 2],
                    num_elements: 512,
                    element_type: GgufWeightTensorElementType::RawGgml {
                        ggml_type: GGML_TYPE_Q8_0,
                    },
                };
                let mut builder = EncoderMatmulBuilder::new(
                    GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap(),
                    1024 * 1024,
                )
                .unwrap();
                assert!(
                    builder
                        .add(
                            &payload,
                            256,
                            2,
                            PackQuant::Q8_0,
                            EncoderMatmulRole::Acoustic
                        )
                        .is_err()
                );
                assert_eq!(builder.finish().unwrap().len(), 0);
            }
        }
        let mut finite_q8 = q8.clone();
        for (block, bits) in [0x0001_u16, 0x8000, 0x7bff, 0xfbff].into_iter().enumerate() {
            finite_q8[block * 34..block * 34 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let finite_q8_payload = GgufWeightTensorPayload {
            metadata: &meta,
            bytes: &finite_q8,
            dims: vec![256, 2],
            num_elements: 512,
            element_type: GgufWeightTensorElementType::RawGgml {
                ggml_type: GGML_TYPE_Q8_0,
            },
        };
        assert!(
            validate(
                &finite_q8_payload,
                256,
                2,
                PackQuant::Q8_0,
                EncoderMatmulRole::Acoustic
            )
            .is_ok()
        );
        let fmeta = metadata(&[256, 2], GGML_TYPE_F16, 1024);
        for bits in [0x7c00_u16, 0xfc00, 0x7e00, 0xfe01] {
            for index in [0, 256, 511] {
                let mut bad = vec![0u8; 1024];
                bad[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                let payload = GgufWeightTensorPayload {
                    metadata: &fmeta,
                    bytes: &bad,
                    dims: vec![256, 2],
                    num_elements: 512,
                    element_type: GgufWeightTensorElementType::F16,
                };
                let mut builder = EncoderMatmulBuilder::new(
                    GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap(),
                    1024 * 1024,
                )
                .unwrap();
                assert!(
                    builder
                        .add(
                            &payload,
                            256,
                            2,
                            PackQuant::Q8_0,
                            EncoderMatmulRole::TiedStackProjection
                        )
                        .is_err()
                );
                assert_eq!(builder.finish().unwrap().len(), 0);
            }
        }
        // Finite subnormals, negative zero and maximum finite half stay legal.
        let mut finite = vec![0u8; 1024];
        for (i, bits) in [0x0001_u16, 0x8000, 0x7bff, 0xfbff].into_iter().enumerate() {
            finite[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let payload = GgufWeightTensorPayload {
            metadata: &fmeta,
            bytes: &finite,
            dims: vec![256, 2],
            num_elements: 512,
            element_type: GgufWeightTensorElementType::F16,
        };
        assert!(
            validate(
                &payload,
                256,
                2,
                PackQuant::Q8_0,
                EncoderMatmulRole::TiedStackProjection
            )
            .is_ok()
        );
        let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut builder = EncoderMatmulBuilder::new(runner, 1024 * 1024).unwrap();
        builder
            .add(
                &payload,
                256,
                2,
                PackQuant::Q8_0,
                EncoderMatmulRole::TiedStackProjection,
            )
            .unwrap();
        assert_eq!(builder.finish().unwrap().len(), 1);
    }
    #[test]
    fn runner_is_owned_through_pending_upload_and_graph_execution() {
        let bytes = vec![0u8; 128];
        let meta = metadata(&[32, 2], GGML_TYPE_F16, bytes.len());
        let payload = GgufWeightTensorPayload {
            metadata: &meta,
            bytes: &bytes,
            dims: vec![32, 2],
            num_elements: 64,
            element_type: GgufWeightTensorElementType::F16,
        };
        let builder = {
            let runner =
                GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
            let mut builder = EncoderMatmulBuilder::new(runner, 1024 * 1024).unwrap();
            builder
                .add(
                    &payload,
                    32,
                    2,
                    PackQuant::Fp16,
                    EncoderMatmulRole::Acoustic,
                )
                .unwrap();
            builder
        };
        // The caller's runner scope ended before this upload.
        let owner = builder.finish().unwrap();
        {
            let mut runner = owner.execution().unwrap();
            let mut graph = runner.start_graph();
            let x = graph.new_tensor_2d_f32(32, 1, "x").unwrap();
            graph.set_input(x).unwrap();
            let y = graph
                .mul_mat(owner.tensor("test.weight").unwrap(), x)
                .unwrap();
            graph.set_output(y).unwrap();
            graph.set_f32_slice(x, &[1.; 32], "x").unwrap();
            assert_eq!(graph.compute_output_f32(y, 2).unwrap(), [0., 0.]);
        }
        // The owner can be destroyed after the graph and runner borrow end.
        drop(owner);
    }
    #[test]
    fn separate_arena_owners_cannot_exchange_bindings() {
        let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let bytes = vec![0u8; 128];
        let mut a = metadata(&[32, 2], GGML_TYPE_F16, bytes.len());
        a.name = "owner-a".into();
        let mut b = a.clone();
        b.name = "owner-b".into();
        let payload_a = GgufWeightTensorPayload {
            metadata: &a,
            bytes: &bytes,
            dims: vec![32, 2],
            num_elements: 64,
            element_type: GgufWeightTensorElementType::F16,
        };
        let payload_b = GgufWeightTensorPayload {
            metadata: &b,
            ..payload_a.clone()
        };
        let mut builder_a = EncoderMatmulBuilder::new(runner, 1024 * 1024).unwrap();
        let mut builder_b = EncoderMatmulBuilder::new(
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap(),
            1024 * 1024,
        )
        .unwrap();
        builder_a
            .add(
                &payload_a,
                32,
                2,
                PackQuant::Fp16,
                EncoderMatmulRole::Acoustic,
            )
            .unwrap();
        builder_b
            .add(
                &payload_b,
                32,
                2,
                PackQuant::Fp16,
                EncoderMatmulRole::Acoustic,
            )
            .unwrap();
        assert!(
            builder_a
                .add(
                    &payload_a,
                    32,
                    2,
                    PackQuant::Fp16,
                    EncoderMatmulRole::Acoustic
                )
                .is_err()
        );
        let owner_a = builder_a.finish().unwrap();
        let owner_b = builder_b.finish().unwrap();
        assert!(owner_a.tensor("owner-b").is_err());
        assert!(owner_b.tensor("owner-a").is_err());
        drop(owner_b);
        let mut runner = owner_a.execution().unwrap();
        assert!(owner_a.execution().is_err());
        let mut graph = runner.start_graph();
        let x = graph.new_tensor_2d_f32(32, 1, "x").unwrap();
        graph.set_input(x).unwrap();
        let y = graph
            .mul_mat(owner_a.tensor("owner-a").unwrap(), x)
            .unwrap();
        graph.set_output(y).unwrap();
        graph.set_f32_slice(x, &[1.; 32], "x").unwrap();
        assert_eq!(graph.compute_output_f32(y, 2).unwrap(), [0., 0.]);
    }
    #[test]
    fn acoustic_tiers_enforce_q8_layout_and_tied_projection_f16() {
        let values: Vec<f32> = (0..512).map(|i| (i as f32 * 0.03).sin()).collect();
        let bytes = quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q8_0, &[256, 2], &values)
            .unwrap();
        let meta = metadata(&[256, 2], GGML_TYPE_Q8_0, bytes.len());
        let payload = GgufWeightTensorPayload {
            metadata: &meta,
            bytes: &bytes,
            dims: vec![256, 2],
            num_elements: 512,
            element_type: GgufWeightTensorElementType::RawGgml {
                ggml_type: GGML_TYPE_Q8_0,
            },
        };
        for tier in [PackQuant::Q8_0, PackQuant::Q4_K] {
            assert!(validate(&payload, 256, 2, tier, EncoderMatmulRole::Acoustic).is_ok());
        }
        assert!(
            validate(
                &payload,
                2,
                256,
                PackQuant::Q8_0,
                EncoderMatmulRole::Acoustic
            )
            .is_err()
        );
        assert!(
            validate(
                &payload,
                256,
                2,
                PackQuant::Fp16,
                EncoderMatmulRole::Acoustic
            )
            .is_err()
        );
        assert!(
            validate(
                &payload,
                256,
                2,
                PackQuant::Q8_0,
                EncoderMatmulRole::TiedStackProjection
            )
            .is_err()
        );
        let wrong = GgufWeightTensorPayload {
            num_elements: 511,
            ..payload.clone()
        };
        assert!(validate(&wrong, 256, 2, PackQuant::Q8_0, EncoderMatmulRole::Acoustic).is_err());
        let truncated = GgufWeightTensorPayload {
            bytes: &bytes[..bytes.len() - 1],
            ..payload.clone()
        };
        assert!(
            validate(
                &truncated,
                256,
                2,
                PackQuant::Q8_0,
                EncoderMatmulRole::Acoustic
            )
            .is_err()
        );
        let q4 = quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q4_K, &[256, 2], &values)
            .unwrap();
        let mq4 = metadata(&[256, 2], crate::ggml_runtime::GGML_TYPE_Q4_K, q4.len());
        let pq4 = GgufWeightTensorPayload {
            metadata: &mq4,
            bytes: &q4,
            dims: vec![256, 2],
            num_elements: 512,
            element_type: GgufWeightTensorElementType::RawGgml {
                ggml_type: crate::ggml_runtime::GGML_TYPE_Q4_K,
            },
        };
        assert!(validate(&pq4, 256, 2, PackQuant::Q4_K, EncoderMatmulRole::Acoustic).is_err());
        let unaligned_meta = metadata(&[257, 2], GGML_TYPE_Q8_0, 0);
        let unaligned = GgufWeightTensorPayload {
            metadata: &unaligned_meta,
            bytes: &[],
            dims: vec![257, 2],
            num_elements: 514,
            element_type: GgufWeightTensorElementType::RawGgml {
                ggml_type: GGML_TYPE_Q8_0,
            },
        };
        assert!(
            validate(
                &unaligned,
                257,
                2,
                PackQuant::Q8_0,
                EncoderMatmulRole::Acoustic
            )
            .is_err()
        );
        let mut incorrect_metadata = meta.clone();
        incorrect_metadata.dims = vec![2, 256];
        let incorrect = GgufWeightTensorPayload {
            metadata: &incorrect_metadata,
            ..payload.clone()
        };
        assert!(
            validate(
                &incorrect,
                256,
                2,
                PackQuant::Q8_0,
                EncoderMatmulRole::Acoustic
            )
            .is_err()
        );
        let f16 = vec![0_u8; 512 * 2];
        let m16 = metadata(&[256, 2], GGML_TYPE_F16, f16.len());
        let p16 = GgufWeightTensorPayload {
            metadata: &m16,
            bytes: &f16,
            dims: vec![256, 2],
            num_elements: 512,
            element_type: GgufWeightTensorElementType::F16,
        };
        assert!(
            validate(
                &p16,
                256,
                2,
                PackQuant::Q4_K,
                EncoderMatmulRole::TiedStackProjection
            )
            .is_ok()
        );
        assert!(validate(&p16, 256, 2, PackQuant::Q4_K, EncoderMatmulRole::Acoustic).is_err());
        assert!(
            validate(
                &p16,
                256,
                2,
                PackQuant::Q3_K,
                EncoderMatmulRole::TiedStackProjection
            )
            .is_err()
        );
        let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut builder = EncoderMatmulBuilder::new(runner, 1024 * 1024).unwrap();
        builder
            .add(
                &payload,
                256,
                2,
                PackQuant::Q4_K,
                EncoderMatmulRole::Acoustic,
            )
            .unwrap();
        let owner = builder.finish().unwrap();
        let mut runner = owner.execution().unwrap();
        let mut graph = runner.start_graph();
        let x = graph.new_tensor_2d_f32(256, 1, "x").unwrap();
        graph.set_input(x).unwrap();
        let y = graph
            .mul_mat(owner.tensor("test.weight").unwrap(), x)
            .unwrap();
        graph.set_output(y).unwrap();
        graph.set_f32_slice(x, &vec![1.; 256], "x").unwrap();
        let out = graph.compute_output_f32(y, 2).unwrap();
        assert!(out.iter().all(|x| x.is_finite()));
    }
}

#[cfg(test)]
pub(in crate::models::gigaam) mod real_weight_tests {
    use super::*;
    use crate::ggml_runtime::{
        GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphRunner, GgufTensorMetadata,
        GgufWeightTensorElementType, GgufWriteTensorType, dequantize_ggml_row_to_f32,
        quantize_f32_to_ggml_tensor_data,
    };
    use crate::models::local_source_import::{SafetensorsFile, decode_safetensors_payload_as_f32};

    struct Fixture {
        metadata: GgufTensorMetadata,
        bytes: Vec<u8>,
        role: EncoderMatmulRole,
        input: usize,
        output: usize,
    }
    fn matrix_names() -> Vec<(String, usize, usize, EncoderMatmulRole)> {
        let mut out = vec![(
            "model.encoder.encoder_embed.out.weight".into(),
            960,
            768,
            EncoderMatmulRole::Acoustic,
        )];
        for (stack, dim, count, heads, kernel, input_dim) in [
            (0, 768, 4, 12, true, 768),
            (1, 1024, 11, 16, false, 1536),
            (2, 768, 4, 12, true, 768),
        ] {
            out.push((
                format!("model.encoder.encoder.encoders.{stack}.proj.weight"),
                input_dim,
                dim,
                EncoderMatmulRole::TiedStackProjection,
            ));
            for layer in 0..count {
                let p = format!("model.encoder.encoder.encoders.{stack}.layers.{layer}.");
                for (name, input, output) in [
                    ("feed_forward1.in_proj.weight", dim, 4 * dim),
                    ("feed_forward1.out_proj.weight", 4 * dim, dim),
                    ("self_attn.qk_in_proj.weight", dim, 2 * heads * 32),
                    ("self_attn.vg_in_proj.weight", dim, 3 * heads * 32),
                    ("self_attn.out_proj.weight", heads * 32, dim),
                ] {
                    out.push((
                        format!("{p}{name}"),
                        input,
                        output,
                        if name.starts_with("feed_forward") {
                            EncoderMatmulRole::FeedForward
                        } else {
                            EncoderMatmulRole::Acoustic
                        },
                    ));
                }
                if kernel {
                    for (name, input, output) in [
                        ("feed_forward2.in_proj.weight", dim, 4 * dim),
                        ("feed_forward2.out_proj.weight", 4 * dim, dim),
                        ("conv_module.in_proj.weight", dim, 2 * dim),
                        ("conv_module.out_proj.weight", dim, dim),
                    ] {
                        out.push((
                            format!("{p}{name}"),
                            input,
                            output,
                            if name.starts_with("feed_forward") {
                                EncoderMatmulRole::FeedForward
                            } else {
                                EncoderMatmulRole::Acoustic
                            },
                        ));
                    }
                }
            }
        }
        out
    }
    fn values(path: &SafetensorsFile, name: &str, input: usize, output: usize) -> Vec<f32> {
        let tensor = path
            .tensor(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(tensor.shape, &[output as u64, input as u64]);
        assert_eq!(tensor.dtype, "F16");
        decode_safetensors_payload_as_f32(name, &tensor.dtype, path.tensor_data(tensor).unwrap())
            .unwrap()
    }
    fn inputs(width: usize) -> Vec<f32> {
        (0..width * 2)
            .map(|i| ((i as f32) * 0.019).sin() * 0.4)
            .collect()
    }
    fn matmul(weight: &[f32], input: usize, output: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.; output * 2];
        for frame in 0..2 {
            for r in 0..output {
                let mut acc = 0.;
                for k in 0..input {
                    acc += weight[r * input + k] * x[frame * input + k];
                }
                y[frame * output + r] = acc;
            }
        }
        y
    }
    fn rms_error(a: &[f32], b: &[f32]) -> f64 {
        let error: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| ((x - y) as f64).powi(2))
            .sum();
        let denom: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum();
        (error / denom.max(1e-30)).sqrt()
    }

    fn fixtures(file: &SafetensorsFile, tier: PackQuant) -> Vec<Fixture> {
        let names = matrix_names();
        let expected: std::collections::BTreeSet<_> =
            names.iter().map(|(name, _, _, _)| name.as_str()).collect();
        let actual: std::collections::BTreeSet<_> = file
            .header()
            .tensors
            .iter()
            .filter(|t| {
                t.name.starts_with("model.encoder.")
                    && t.name.ends_with(".weight")
                    && t.shape.len() == 2
            })
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(
            actual, expected,
            "every encoder rank-2 weight must have one binding"
        );
        let mut fixtures = Vec::new();
        for (name, input, output, role) in names {
            let source = file.tensor(&name).unwrap();
            assert_eq!(source.shape, &[output as u64, input as u64]);
            assert_eq!(source.dtype, "F16");
            let group = std::env::var("GIGAAM_DIAG_Q8_GROUP").unwrap_or_else(|_| "all".to_string());
            let frontend = name == "model.encoder.encoder_embed.out.weight";
            let selected = match group.as_str() {
                "all" => true,
                "none" => false,
                "frontend" => frontend,
                "layers" => !frontend,
                _ if group.starts_with("only:") => name.contains(&group[5..]),
                _ if group.starts_with("except:") => !name.contains(&group[7..]),
                _ => panic!("unknown GIGAAM_DIAG_Q8_GROUP"),
            };
            let (ty, bytes) = match role {
                EncoderMatmulRole::TiedStackProjection => {
                    (GGML_TYPE_F16, file.tensor_data(source).unwrap().to_vec())
                }
                _ if !selected => (GGML_TYPE_F16, file.tensor_data(source).unwrap().to_vec()),
                EncoderMatmulRole::Acoustic | EncoderMatmulRole::FeedForward => {
                    let target = if uses_q4(tier, role, input) {
                        GgufWriteTensorType::Q4_K
                    } else {
                        classify_quant_tensor_role(
                            &[input as u64, output as u64],
                            tier,
                            TensorRole::AcousticEncoderMatrix,
                            QuantizedAxis::First,
                        )
                        .unwrap()
                    };
                    let f32 = values(file, &name, input, output);
                    let bytes = quantize_f32_to_ggml_tensor_data(
                        target,
                        &[input as u64, output as u64],
                        &f32,
                    )
                    .unwrap();
                    (target.ggml_type(), bytes)
                }
            };
            let metadata = GgufTensorMetadata {
                name,
                dims: vec![input as u64, output as u64],
                ggml_type: ty,
                type_name: match ty {
                    GGML_TYPE_F16 => "f16",
                    GGML_TYPE_Q4_K => "q4_k",
                    _ => "q8_0",
                }
                .into(),
                size_bytes: bytes.len() as u64,
                offset_bytes: 0,
            };
            fixtures.push(Fixture {
                metadata,
                bytes,
                role,
                input,
                output,
            });
        }
        assert_eq!(fixtures.len(), 131);
        assert_eq!(
            fixtures
                .iter()
                .filter(|f| !matches!(f.role, EncoderMatmulRole::TiedStackProjection))
                .count(),
            128
        );
        let q8 = fixtures
            .iter()
            .filter(|f| f.metadata.ggml_type == GGML_TYPE_Q8_0)
            .count();
        let q4 = fixtures
            .iter()
            .filter(|f| f.metadata.ggml_type == GGML_TYPE_Q4_K)
            .count();
        if std::env::var_os("GIGAAM_DIAG_Q8_GROUP").is_none() {
            assert_eq!(
                (q8, q4),
                if tier == PackQuant::Q4_K {
                    (74, 54)
                } else {
                    (128, 0)
                }
            );
        }
        eprintln!(
            "diagnostic group={} q8={q8} q4={q4} f16={}",
            std::env::var("GIGAAM_DIAG_Q8_GROUP").unwrap_or_else(|_| "all".into()),
            fixtures.len() - q8 - q4
        );
        fixtures
    }
    fn bind(
        runner: GgmlCpuGraphRunner,
        fixtures: &[Fixture],
        tier: PackQuant,
    ) -> EncoderMatmulOwner {
        let payloads: Vec<_> = fixtures
            .iter()
            .map(|f| GgufWeightTensorPayload {
                metadata: &f.metadata,
                bytes: &f.bytes,
                dims: vec![f.input, f.output],
                num_elements: f.input * f.output,
                element_type: if f.metadata.ggml_type == GGML_TYPE_F16 {
                    GgufWeightTensorElementType::F16
                } else {
                    GgufWeightTensorElementType::RawGgml {
                        ggml_type: f.metadata.ggml_type,
                    }
                },
            })
            .collect();
        let mut builder = EncoderMatmulBuilder::new(runner, 2 * 1024 * 1024).unwrap();
        for (p, f) in payloads.iter().zip(fixtures) {
            let payload_tier = if f.metadata.ggml_type == GGML_TYPE_F16
                && !matches!(f.role, EncoderMatmulRole::TiedStackProjection)
            {
                PackQuant::Fp16
            } else {
                tier
            };
            builder
                .add(p, f.input, f.output, payload_tier, f.role)
                .unwrap();
        }
        builder.finish().unwrap()
    }
    pub(in crate::models::gigaam) fn prepare_static_encoder(
        runner: GgmlCpuGraphRunner,
        file: &SafetensorsFile,
        tier: PackQuant,
    ) -> EncoderMatmulOwner {
        let fixtures = fixtures(file, tier);
        bind(runner, &fixtures, tier)
    }

    #[test]
    #[ignore = "requires real frontend activation and checkpoint"]
    fn frontend_native_q8_vs_same_dequantized_weight_and_input() {
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_NATIVE_CHECKPOINT").unwrap()).unwrap();
        let data = std::fs::read(std::env::var("GIGAAM_DIAG_PROJECTION_INPUT").unwrap()).unwrap();
        assert_eq!(data.len() % (960 * 4), 0);
        let x: Vec<f32> = data
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let frames = x.len() / 960;
        assert!(frames > 0 && x.iter().all(|x| x.is_finite()));
        let name = "model.encoder.encoder_embed.out.weight";
        let original = values(&file, name, 960, 768);
        let bytes =
            quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q8_0, &[960, 768], &original)
                .unwrap();
        let row = ggml_row_size_bytes(GGML_TYPE_Q8_0, 960).unwrap();
        let mut decoded = Vec::new();
        for row in bytes.chunks_exact(row) {
            dequantize_ggml_row_to_f32(GGML_TYPE_Q8_0, row, 960, &mut decoded).unwrap();
        }
        assert_eq!(decoded.len(), original.len());
        let meta = GgufTensorMetadata {
            name: name.into(),
            dims: vec![960, 768],
            ggml_type: GGML_TYPE_Q8_0,
            type_name: "q8_0".into(),
            size_bytes: bytes.len() as u64,
            offset_bytes: 0,
        };
        let payload = GgufWeightTensorPayload {
            metadata: &meta,
            bytes: &bytes,
            dims: vec![960, 768],
            num_elements: 960 * 768,
            element_type: GgufWeightTensorElementType::RawGgml {
                ggml_type: GGML_TYPE_Q8_0,
            },
        };
        let mut config = GgmlCpuGraphConfig::conservative_default();
        config.backend = GgmlCpuGraphBackend::Cpu;
        config.use_scheduler = false;
        let runner = GgmlCpuGraphRunner::new(config).unwrap();
        assert_eq!(runner.backend_kind(), GgmlCpuGraphBackend::Cpu);
        let mut builder = EncoderMatmulBuilder::new(runner, 1024 * 1024).unwrap();
        builder
            .add(
                &payload,
                960,
                768,
                PackQuant::Q8_0,
                EncoderMatmulRole::Acoustic,
            )
            .unwrap();
        let owner = builder.finish().unwrap();
        let mut runner = owner.execution().unwrap();
        // CPU Q8_0 dot products use Q8_0 activations. Decode those same
        // blocks to distinguish activation rounding from the native dot kernel.
        let mut xq =
            quantize_f32_to_ggml_tensor_data(GgufWriteTensorType::Q8_0, &[960, frames as u64], &x)
                .unwrap();
        // ARM native activation quantization rounds ties to even, whereas the
        // deterministic GGUF reference quantizer rounds ties away from zero.
        let mut changed = 0usize;
        for (block, values) in xq.chunks_exact_mut(34).zip(x.chunks_exact(32)) {
            let max = values.iter().map(|v| v.abs()).fold(0_f32, f32::max);
            let scale = max / 127.;
            let inv = if scale == 0. { 0. } else { 1. / scale };
            for (i, &v) in values.iter().enumerate() {
                let q = (v * inv).round_ties_even() as i8 as u8;
                if block[2 + i] != q {
                    changed += 1;
                    block[2 + i] = q;
                }
            }
        }
        eprintln!("frontend_activation_quant_rounding ties_even_differences={changed}");
        let mut x_decoded = Vec::new();
        for block in xq.chunks_exact(row) {
            dequantize_ggml_row_to_f32(GGML_TYPE_Q8_0, block, 960, &mut x_decoded).unwrap();
        }
        assert_eq!(x_decoded.len(), x.len());
        let mut graph = runner.start_graph();
        let inp = graph.new_tensor_2d_f32(960, frames, "input").unwrap();
        let inp_q = graph
            .new_tensor_2d_f32(960, frames, "decoded_q8_input")
            .unwrap();
        let w1 = graph.new_tensor_2d_f32(960, 768, "decoded_q8").unwrap();
        let w2 = graph
            .new_tensor_2d_f32(960, 768, "original_f16_as_f32")
            .unwrap();
        for t in [inp, inp_q, w1, w2] {
            graph.set_input(t).unwrap();
        }
        let a = graph.mul_mat(owner.tensor(name).unwrap(), inp).unwrap();
        let b = graph.mul_mat(w1, inp).unwrap();
        let c = graph.mul_mat(w2, inp).unwrap();
        let d = graph.mul_mat(w1, inp_q).unwrap();
        for t in [a, b, c, d] {
            graph.set_output(t).unwrap();
        }
        graph.set_f32_slice(inp, &x, "input").unwrap();
        graph
            .set_f32_slice(inp_q, &x_decoded, "decoded_q8_input")
            .unwrap();
        graph.set_f32_slice(w1, &decoded, "decoded_q8").unwrap();
        graph.set_f32_slice(w2, &original, "original").unwrap();
        let y = graph
            .compute_outputs_f32(&[
                (a, frames * 768),
                (b, frames * 768),
                (c, frames * 768),
                (d, frames * 768),
            ])
            .unwrap();
        assert!(y.iter().flatten().all(|v| v.is_finite()));
        for (label, left, right) in [
            ("native_vs_q8_weight_q8_input_f32_kernel", &y[0], &y[3]),
            (
                "activation_rounding_same_q8_weight_f32_kernel",
                &y[3],
                &y[1],
            ),
            ("native_vs_same_q8_f32_kernel", &y[0], &y[1]),
            ("q8_weight_vs_original_f32_kernel", &y[1], &y[2]),
            ("native_vs_original_f32_kernel", &y[0], &y[2]),
        ] {
            let max = left
                .iter()
                .zip(right)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0_f32, f32::max);
            eprintln!(
                "frontend_projection frames={frames} comparison={label} max={max} relative_rms={}",
                rms_error(left, right)
            );
        }
    }

    /// Conversion-style quantization is test-only and processes one matrix at a
    /// time. Inference below sees only native weight bytes in a static WEIGHTS arena.
    #[test]
    #[ignore = "requires official checkpoint and explicit CPU or Metal backend"]
    fn official_encoder_all_native_matmuls_match_quantized_reference() {
        let file =
            SafetensorsFile::open(std::env::var("GIGAAM_NATIVE_CHECKPOINT").unwrap()).unwrap();
        let tier = match std::env::var("GIGAAM_NATIVE_TIER").as_deref() {
            Ok("q8_0") => PackQuant::Q8_0,
            Ok("q4_k") => PackQuant::Q4_K,
            _ => panic!("set tier"),
        };
        let backend = match std::env::var("GIGAAM_NATIVE_BACKEND").as_deref() {
            Ok("cpu") => GgmlCpuGraphBackend::Cpu,
            Ok("metal") => GgmlCpuGraphBackend::Metal,
            _ => panic!("set backend"),
        };
        let fixtures = fixtures(&file, tier);
        let mut config = GgmlCpuGraphConfig::conservative_default();
        config.backend = backend;
        config.use_scheduler = false;
        config.set_graph_node_capacity(8192);
        let runner = GgmlCpuGraphRunner::new(config).unwrap();
        assert_eq!(runner.backend_kind(), backend);
        eprintln!(
            "native graph requested={backend:?} actual={:?} device={} scheduler=false tier={}",
            runner.backend_kind(),
            runner.backend_label(),
            tier.label()
        );
        let owner = bind(runner, &fixtures, tier);
        let mut runner = owner.execution().unwrap();
        let mut graph = runner.start_graph();
        let mut input_tensors = Vec::new();
        let mut outputs = Vec::new();
        for f in &fixtures {
            let x = graph.new_tensor_2d_f32(f.input, 2, "input").unwrap();
            graph.set_input(x).unwrap();
            let weight = owner.tensor(&f.metadata.name).unwrap();
            let y = if f.metadata.name == "model.encoder.encoder_embed.out.weight" {
                super::super::frontend_graph::output_projection(&graph, weight, x)
            } else {
                super::super::zapformer_graph::encoder_matmul(&graph, weight, x)
            }
            .unwrap();
            graph.set_output(y).unwrap();
            input_tensors.push(x);
            outputs.push(y);
        }
        for (f, x) in fixtures.iter().zip(input_tensors) {
            graph.set_f32_slice(x, &inputs(f.input), "input").unwrap();
        }
        let specs: Vec<_> = outputs
            .iter()
            .zip(&fixtures)
            .map(|(t, f)| (*t, 2 * f.output))
            .collect();
        let actual = graph.compute_outputs_f32(&specs).unwrap();
        let mut worst_native = 0_f64;
        let mut worst_source = 0_f64;
        let mut bytes_quant = 0_usize;
        let mut bytes_f16 = 0_usize;
        for (f, y) in fixtures.iter().zip(&actual) {
            assert!(y.iter().all(|x| x.is_finite()));
            let x = inputs(f.input);
            let mut decoded = Vec::new();
            let row = ggml_row_size_bytes(f.metadata.ggml_type, f.input).unwrap();
            for data in f.bytes.chunks_exact(row) {
                dequantize_ggml_row_to_f32(f.metadata.ggml_type, data, f.input, &mut decoded)
                    .unwrap();
            }
            let expected = matmul(&decoded, f.input, f.output, &x);
            let native_error = rms_error(y, &expected);
            worst_native = worst_native.max(native_error);
            assert!(
                native_error < 0.04,
                "{} native/dequantized relative RMS={native_error}",
                f.metadata.name
            );
            if !matches!(f.role, EncoderMatmulRole::TiedStackProjection) {
                let original = values(&file, &f.metadata.name, f.input, f.output);
                let original = matmul(&original, f.input, f.output, &x);
                let source_error = rms_error(y, &original);
                worst_source = worst_source.max(source_error);
                bytes_quant += f.bytes.len();
            } else {
                bytes_f16 += f.bytes.len();
            }
        }
        eprintln!(
            "native_encoder tier={} backend={backend:?} quantized_matrices=128 tied_f16=3 quantized_bytes={bytes_quant} f16_bytes={bytes_f16} max_relative_rms_vs_decoded={worst_native} max_relative_rms_vs_original={worst_source}",
            tier.label()
        );
    }
}
