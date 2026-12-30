//! Shared block layout and resident KV accounting for pre-norm speech decoders.

pub(super) mod weights;

use super::runtime_contract::required_u64_scalar;
use super::seq2seq_decoder_state::{
    Seq2SeqDecoderState, Seq2SeqDecoderStateError, Seq2SeqResidentCapacity, Seq2SeqStateIds,
};
use crate::arch::block_stack::{OpenAsrBlockKind, OpenAsrOrchestrationShape};
use crate::arch::shape_orchestrator::{
    LayerCountResolver, OpenAsrStageRole, StageBuildPlan, validate_stage_against_descriptor,
};
use crate::arch::{OpenAsrArchitectureRegistry, OpenAsrBlockStackStrategy};
use crate::capacity::topology::{
    PositionBoundProof, StateBytes, StateDemand, StateKind, TopologyError,
};
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgufMetadata};

struct LayerCounts<'a> {
    gguf: &'a GgufMetadata,
    allowed_keys: Option<[&'static str; 2]>,
}

impl LayerCountResolver for LayerCounts<'_> {
    fn resolve_layer_count(&self, hparam_key: &'static str) -> Option<usize> {
        if self
            .allowed_keys
            .is_some_and(|keys| !keys.contains(&hparam_key))
        {
            return None;
        }
        usize::try_from(required_u64_scalar(self.gguf, hparam_key).ok()?).ok()
    }
}

pub(super) fn validate_block_stacks(
    architecture: &'static str,
    gguf: &GgufMetadata,
    allowed_keys: Option<[&'static str; 2]>,
    encoder_kind: OpenAsrBlockKind,
    encoder_layers: usize,
    decoder_layers: usize,
) -> Result<(), String> {
    let descriptor = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(architecture)
        .and_then(
            |descriptor| match descriptor.topology_contract.block_stack {
                OpenAsrBlockStackStrategy::Shared(stack) => Some(stack),
                OpenAsrBlockStackStrategy::ArchitectureGraph { .. } => None,
            },
        );
    let resolver = LayerCounts { gguf, allowed_keys };
    for (role, kind, scope, layers) in [
        (
            OpenAsrStageRole::Encoder,
            encoder_kind,
            "enc.blk",
            encoder_layers,
        ),
        (
            OpenAsrStageRole::Decoder,
            OpenAsrBlockKind::Seq2SeqDecoderLayer,
            "dec.blk",
            decoder_layers,
        ),
    ] {
        validate_stage_against_descriptor(
            architecture,
            descriptor.as_ref(),
            role,
            OpenAsrOrchestrationShape::Seq2SeqEncoderDecoder,
            StageBuildPlan {
                block_kind: kind,
                tensor_name_scope: scope,
                family_layer_count: layers,
            },
            &resolver,
        )
        .map_err(|error| format!("block stack descriptor mismatch: {error:?}"))?;
    }
    Ok(())
}

pub(super) struct KvLayout {
    pub layers: usize,
    pub width: usize,
    pub operation: &'static str,
}

impl KvLayout {
    fn kv_bytes(
        &self,
        positions: usize,
        bytes_per_value: usize,
    ) -> Result<StateBytes, TopologyError> {
        let resident = self
            .layers
            .checked_mul(2)
            .and_then(|count| count.checked_mul(self.width))
            .and_then(|count| count.checked_mul(positions))
            .and_then(|count| count.checked_mul(bytes_per_value))
            .and_then(|count| u64::try_from(count).ok())
            .ok_or(TopologyError::ArithmeticOverflow {
                operation: self.operation,
            })?;
        Ok(StateBytes { host: 0, resident })
    }

    // Both decoders store F16 self-KV and F32 cross-KV. Position policies stay local.
    pub(super) fn demands(
        &self,
        ids: Seq2SeqStateIds,
        self_positions: usize,
        self_cap: usize,
        cross_positions: usize,
        cross_cap: usize,
    ) -> Result<Vec<StateDemand>, TopologyError> {
        Ok(vec![
            StateDemand::new(
                ids.self_attention,
                StateKind::SelfAttentionKv,
                self_positions,
                self_cap,
                self.kv_bytes(self_positions, size_of::<u16>())?,
                PositionBoundProof::Exact,
            )?,
            StateDemand::new(
                ids.cross_attention,
                StateKind::CrossAttentionKv,
                cross_positions,
                cross_cap,
                self.kv_bytes(cross_positions, size_of::<f32>())?,
                PositionBoundProof::Exact,
            )?,
        ])
    }
}

pub(super) fn validated_capacity(
    state: Seq2SeqDecoderState,
    target_limit: usize,
    source_limit: usize,
) -> Result<Seq2SeqResidentCapacity, Seq2SeqDecoderStateError> {
    state.validate()?;
    state
        .self_attention
        .validate_runtime_ceiling(StateKind::SelfAttentionKv, target_limit)?;
    state
        .cross_attention
        .validate_runtime_ceiling(StateKind::CrossAttentionKv, source_limit)?;
    Ok(state.resident_capacity())
}

pub(super) fn reserve_graph_nodes(config: &mut GgmlCpuGraphConfig, layers: usize) -> Option<()> {
    // Budget graph metadata for every declared layer, including views and
    // KV write roots; ggml's forward expansion assumes this capacity fits.
    let graph_nodes = layers
        .checked_mul(128)
        .and_then(|nodes| nodes.checked_add(64))?;
    if graph_nodes > config.graph_size {
        config.set_graph_node_capacity(graph_nodes);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::seq2seq_decoder_state::Seq2SeqStateAxis;

    #[test]
    fn capacity_checks_each_runtime_limit_before_reuse() {
        let axis = |cap| Seq2SeqStateAxis {
            logical_positions: 1,
            resident_positions: cap - 1,
            hard_position_cap: cap,
        };
        let state = Seq2SeqDecoderState {
            self_attention: axis(3),
            cross_attention: axis(7),
        };
        assert_eq!(
            validated_capacity(state, 3, 7).unwrap(),
            state.resident_capacity()
        );
        for (target, source, expected) in [
            (2, 7, StateKind::SelfAttentionKv),
            (3, 6, StateKind::CrossAttentionKv),
        ] {
            assert!(matches!(
                validated_capacity(state, target, source),
                Err(Seq2SeqDecoderStateError::RuntimeCeilingExceeded { kind, .. }) if kind == expected
            ));
        }
    }
}
