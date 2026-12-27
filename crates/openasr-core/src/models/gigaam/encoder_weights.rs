//! Owner-thread GGML storage for the GigaAM encoder.
//!
//! The caller must construct this inside a shared memory-admission transaction.
//! This module does not implement the pack validator or an execution session.
use super::encoder_load::visit_verified_encoder_weights;
use super::package_import::SourceVariant;
use crate::ggml_runtime::{
    GGML_TYPE_F16, GGML_TYPE_F32, GgmlCpuGraphRunner, GgmlCpuTensor, GgmlStaticTensor,
    GgmlStaticTensorArena,
};
use crate::models::pack_verifier::VerifiedPack;

const ARENA_CONTEXT_BYTES: usize = 1024 * 1024;

/// Arena and handles never leave the actor thread. The backend runner must
/// outlive the arena, including on a failed build and when the owner is dropped.
pub(super) struct EncoderWeights {
    arena: GgmlStaticTensorArena,
    tensors: crate::models::system_memory_owner::SystemMemoryOwner<
        Vec<(&'static str, GgmlStaticTensor)>,
    >,
    pub(super) output_scale: f32,
    pub(super) output_eps: f32,
}

// Only projections are native matmul operands. Conv kernels, norms, biases,
// scales and RoPE tables are retained in F32 for the graph's F32 operators.
fn is_matmul(source: &str, dims: &[usize]) -> bool {
    dims.len() == 2
        && source.ends_with(".weight")
        && !source.contains(".rope_bank.")
        && !source.contains(".convnext.")
        && !source.contains(".depthwise_conv.")
}

impl EncoderWeights {
    /// Add the admitted host index and native arena leases.
    pub(super) fn add_host_cache_weight(
        &self,
        weight: &mut crate::models::system_memory_owner::NestedHostCacheWeight,
    ) -> Result<(), String> {
        weight.add_owner(&self.tensors)?;
        self.arena.add_host_cache_weight(weight)
    }

    pub(super) fn load(
        pack: &VerifiedPack,
        variant: SourceVariant,
        runner: &GgmlCpuGraphRunner,
    ) -> Result<Self, String> {
        let mut arena = runner
            .start_static_tensor_arena(ARENA_CONTEXT_BYTES)
            .map_err(|e| e.to_string())?;
        // The compiled contract line count is an upper bound on encoder entries.
        let entry_limit = super::package_import::source_specs_text(variant)
            .lines()
            .count();
        let mut tensors =
            super::graph_host::admit_graph_host_vec("gigaam.encoder.entries", entry_limit)?;
        // GGML requires all descriptors to exist before the arena buffer is
        // allocated. The second pass uploads directly from the same mapping.
        visit_verified_encoder_weights(pack, variant, |source, payload| {
            let tensor = if is_matmul(source, payload.dims()) {
                arena.new_matmul_weight_2d_typed(
                    payload.dims()[0],
                    payload.dims()[1],
                    payload.metadata.ggml_type,
                    "GigaAM encoder matrix",
                )
            } else {
                arena.new_tensor_1d_f32(payload.num_elements, "GigaAM encoder auxiliary")
            }
            .map_err(|e| e.to_string())?;
            if tensors.iter().any(|(name, _)| *name == source) {
                return Err("duplicate GigaAM encoder tensor".into());
            }
            super::graph_host::push_admitted(&mut tensors, (source, tensor), entry_limit)?;
            Ok(())
        })?;
        let mut output_scale = None;
        let mut output_eps = None;
        visit_verified_encoder_weights(pack, variant, |source, payload| {
            let tensor = tensors
                .iter()
                .find(|(name, _)| *name == source)
                .map(|(_, tensor)| *tensor)
                .ok_or("missing encoder tensor descriptor")?;
            if is_matmul(source, payload.dims()) {
                // Validate without expanding native matrix storage.
                validate_finite_payload(payload.bytes, payload.metadata.ggml_type)?;
                arena
                    .set_bytes_slice(tensor, payload.bytes, "GigaAM encoder matrix")
                    .map_err(|e| e.to_string())?;
            } else {
                let values = auxiliary_f32(
                    payload.bytes,
                    payload.metadata.ggml_type,
                    payload.num_elements,
                )?;
                match source {
                    "model.encoder.encoder.out_norm.scale" => {
                        output_scale = values.first().copied()
                    }
                    "model.encoder.encoder.out_norm.eps" => output_eps = values.first().copied(),
                    _ => {}
                }
                arena
                    .set_f32_slice(tensor, &values, "GigaAM encoder auxiliary")
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        })?;
        let output_scale = output_scale.ok_or("missing GigaAM output scale")?;
        let output_eps = output_eps
            .filter(|&v| v > 0.0)
            .ok_or("invalid GigaAM output epsilon")?;
        Ok(Self {
            arena,
            tensors,
            output_scale,
            output_eps,
        })
    }

    pub(super) fn tensor<'a>(&'a self, name: &str) -> Result<GgmlCpuTensor<'a>, String> {
        let tensor = self
            .tensors
            .iter()
            .find(|(source, _)| *source == name)
            .map(|(_, tensor)| *tensor)
            .ok_or_else(|| format!("missing GigaAM encoder tensor: {name}"))?;
        Ok(self.arena.graph_tensor(tensor))
    }
}

pub(super) fn validate_finite_payload(bytes: &[u8], dtype: i32) -> Result<(), String> {
    if !super::quantization::finite_payload(dtype, bytes) {
        return Err("invalid or non-finite GigaAM weight".into());
    }
    Ok(())
}

fn auxiliary_f32(
    bytes: &[u8],
    dtype: i32,
    elements: usize,
) -> Result<crate::models::system_memory_owner::SystemMemoryOwner<Vec<f32>>, String> {
    let width = match dtype {
        GGML_TYPE_F16 => 2,
        GGML_TYPE_F32 => 4,
        _ => return Err("invalid auxiliary type".into()),
    };
    if elements.checked_mul(width) != Some(bytes.len()) {
        return Err("invalid auxiliary byte count".into());
    }
    let mut values =
        super::graph_host::admit_graph_host_vec("gigaam.encoder.aux-conversion", elements)?;
    for chunk in bytes.chunks_exact(width) {
        let value = if width == 2 {
            crate::nn::half::f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))
        } else {
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        };
        if !value.is_finite() {
            return Err("non-finite GigaAM auxiliary weight".into());
        }
        super::graph_host::push_admitted(&mut values, value, elements)?;
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auxiliary_conversion_requires_and_releases_broker_capacity() {
        use crate::device::execution_memory::{
            DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
        };
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        use crate::models::native_execution_services::{
            NativeExecutionServices, install_native_execution_services,
        };
        use std::sync::Arc;
        let root = |headroom| {
            let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
                maximum_owned_basis_points: 10_000,
                minimum_headroom_bytes: headroom,
            }));
            (
                NativeExecutionServices::new_with_broker(
                    Arc::new(DefaultExecutionPolicyResolver),
                    broker.clone(),
                )
                .unwrap(),
                broker,
            )
        };
        let (services, broker) = root(u64::MAX);
        let guard = install_native_execution_services(&services);
        assert!(auxiliary_f32(&[0, 0x3c], GGML_TYPE_F16, 1).is_err());
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
        drop(guard);
        let (services, broker) = root(0);
        let _guard = install_native_execution_services(&services);
        let values = auxiliary_f32(&[0, 0x3c], GGML_TYPE_F16, 1).unwrap();
        assert_eq!(values.as_slice(), &[1.]);
        assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes >= 4);
        drop(values);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }

    #[test]
    fn native_matrix_payload_checks_scale_fields_without_unpacking_rows() {
        use crate::ggml_runtime::{GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};
        for (dtype, size, field) in [(GGML_TYPE_Q8_0, 34, 0), (GGML_TYPE_Q4_K, 144, 2)] {
            let mut bytes = vec![0; size * 2];
            bytes[size * 2 - 1] = 0xff;
            assert!(validate_finite_payload(&bytes, dtype).is_ok());
            assert!(validate_finite_payload(&bytes[1..], dtype).is_err());
            bytes[size + field + 1] = 0x7c;
            assert!(validate_finite_payload(&bytes, dtype).is_err());
        }
    }

    #[test]
    fn preserves_matmul_and_only_converts_auxiliaries() {
        assert!(is_matmul(
            "model.encoder.encoder.encoders.0.proj.weight",
            &[768, 768]
        ));
        assert!(!is_matmul(
            "model.encoder.encoder_embed.convnext.pointwise_conv1.weight",
            &[1, 1, 64, 192]
        ));
        assert!(!is_matmul(
            "model.encoder.encoder.encoders.0.rope_bank.cos",
            &[16, 10000]
        ));
        assert_eq!(
            auxiliary_f32(&[0, 0x3c, 0, 0xc0], GGML_TYPE_F16, 2)
                .unwrap()
                .as_slice(),
            &[1., -2.]
        );
        assert!(auxiliary_f32(&[0, 0x7c], GGML_TYPE_F16, 1).is_err());
        assert!(auxiliary_f32(&[0], GGML_TYPE_F16, 1).is_err());
        assert!(auxiliary_f32(&[], GGML_TYPE_F32, usize::MAX).is_err());
        assert!(validate_finite_payload(&[0, 0x7c], GGML_TYPE_F16).is_err());
        assert!(validate_finite_payload(&f32::NAN.to_le_bytes(), GGML_TYPE_F32).is_err());
        assert!(validate_finite_payload(&1f32.to_le_bytes(), GGML_TYPE_F32).is_ok());
    }
}
