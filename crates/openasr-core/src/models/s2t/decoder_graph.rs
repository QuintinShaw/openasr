//! S2T pre-norm decoder with a reusable resident self/cross-KV arena.

use thiserror::Error;

use crate::RequestExecutionContext;
use crate::arch::S2T_DECODE_POLICY_ID;
use crate::capacity::topology::StateKind;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner,
    GgmlLoadedWeightContext, GgmlSelectionEvidenceRef, GgmlStaticTensor, GgmlStaticTensorArena,
    GgufRuntimeSourcePreflight,
};
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
};
use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqResidentCapacity};
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeStepExecutor,
    Seq2SeqGreedyDecodeStepInput, Seq2SeqGreedyDecodeStepLogitsOutput,
    Seq2SeqGreedyDecodeStopReason,
};
use crate::models::system_memory_owner::SystemMemoryCapacity;
use crate::nn::decoder::{
    CrossKvHandle, SelfKvHandle, Seq2SeqLayerConfig, build_causal_mask_f16_bits, seq2seq_layer,
    seq2seq_layer_stack,
};
use crate::nn::ffn::FeedForwardActivation;
use crate::nn::norm::{AffineLayerNormSteps, apply_affine_layer_norm};

use super::decoder_weights::{
    S2tDecoderLayerWeights, S2tDecoderWeightHandles, S2tDecoderWeights, S2tDecoderWeightsError,
};
use super::graph_config::s2t_decoder_graph_config;
use super::runtime_contract::S2tExecutionMetadata;

const LAYER_NORM_EPSILON: f32 = 1.0e-5;

#[derive(Debug, Error)]
pub(crate) enum S2tDecoderError {
    #[error(transparent)]
    Weights(#[from] S2tDecoderWeightsError),
    #[error("invalid s2t decoder state: {0}")]
    State(#[from] crate::models::seq2seq_decoder_state::Seq2SeqDecoderStateError),
    #[error("invalid s2t decoder input: {0}")]
    Input(&'static str),
    #[error("s2t decoder shape overflowed")]
    ShapeOverflow,
    #[error("s2t decoder graph failed at '{step}': {source}")]
    Graph {
        step: &'static str,
        #[source]
        source: GgmlCpuGraphError,
    },
    #[error(transparent)]
    Decode(#[from] Seq2SeqGreedyDecodeError),
}

fn graph_error(step: &'static str, source: GgmlCpuGraphError) -> S2tDecoderError {
    S2tDecoderError::Graph { step, source }
}

struct DecoderArena {
    arena: GgmlStaticTensorArena,
    cross: Vec<[GgmlStaticTensor; 2]>,
    self_kv: Vec<[GgmlStaticTensor; 2]>,
    capacity: Seq2SeqResidentCapacity,
}

impl DecoderArena {
    fn new(
        runner: &GgmlCpuGraphRunner,
        meta: S2tExecutionMetadata,
        capacity: Seq2SeqResidentCapacity,
    ) -> Result<Self, S2tDecoderError> {
        let tensors = meta
            .decoder_n_layers
            .checked_mul(4)
            .ok_or(S2tDecoderError::ShapeOverflow)?;
        let mut arena = runner
            .start_state_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(tensors))
            .map_err(|source| graph_error("kv_arena", source))?;
        let mut cross = Vec::with_capacity(meta.decoder_n_layers);
        let mut self_kv = Vec::with_capacity(meta.decoder_n_layers);
        for _ in 0..meta.decoder_n_layers {
            let cross_tensor = |name| {
                arena
                    .new_tensor_2d_f32(meta.d_model, capacity.cross_attention_positions, name)
                    .map_err(|source| graph_error("cross_kv_alloc", source))
            };
            let self_tensor = |name| {
                arena
                    .new_tensor_3d_f16(
                        meta.head_dim,
                        capacity.self_attention_positions,
                        meta.decoder_n_heads,
                        name,
                    )
                    .map_err(|source| graph_error("self_kv_alloc", source))
            };
            cross.push([cross_tensor("s2t_cross_k")?, cross_tensor("s2t_cross_v")?]);
            self_kv.push([self_tensor("s2t_self_k")?, self_tensor("s2t_self_v")?]);
        }
        arena
            .allocate_backend_buffer()
            .map_err(|source| graph_error("kv_buffer", source))?;
        Ok(Self {
            arena,
            cross,
            self_kv,
            capacity,
        })
    }
}

#[cfg(test)]
pub(super) struct DecoderAlignmentCapture {
    pub layer_0: Vec<f32>,
    pub layer_5: Vec<f32>,
    pub logits: Vec<f32>,
}

pub(crate) struct S2tDecoderGraphRuntime {
    arena: Option<DecoderArena>,
    weights: S2tDecoderWeightHandles,
    _loaded: GgmlLoadedWeightContext,
    runner: GgmlCpuGraphRunner,
    metadata: S2tExecutionMetadata,
    cross_frames: usize,
    cached_positions: usize,
    evidence: Option<GgmlSelectionEvidenceRef>,
    #[cfg(test)]
    pub(super) capture_alignment: bool,
    #[cfg(test)]
    pub(super) alignment: Option<DecoderAlignmentCapture>,
}

impl S2tDecoderGraphRuntime {
    pub(super) fn retains_source_mapping(&self) -> bool {
        self._loaded.resident_host_import_capability().is_some()
    }

    pub(crate) fn new(
        weights: S2tDecoderWeights,
        metadata: S2tExecutionMetadata,
        runtime_preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, S2tDecoderError> {
        let mut config = s2t_decoder_graph_config(backend);
        // Budget graph metadata for every declared layer, including views and
        // KV write roots; ggml's forward expansion assumes this capacity fits.
        let graph_nodes = metadata
            .decoder_n_layers
            .checked_mul(128)
            .and_then(|nodes| nodes.checked_add(64))
            .ok_or(S2tDecoderError::ShapeOverflow)?;
        if graph_nodes > config.graph_size {
            config.set_graph_node_capacity(graph_nodes);
        }
        let runner =
            GgmlCpuGraphRunner::new(config).map_err(|source| graph_error("runner_init", source))?;
        let (loaded, weights) = weights.bind(&runner, runtime_preflight, metadata)?;
        Ok(Self {
            arena: None,
            weights,
            _loaded: loaded,
            runner,
            metadata,
            cross_frames: 0,
            cached_positions: 0,
            evidence: None,
            #[cfg(test)]
            capture_alignment: false,
            #[cfg(test)]
            alignment: None,
        })
    }

    pub(super) fn prepare_state(
        &mut self,
        state: Seq2SeqDecoderState,
    ) -> Result<(), S2tDecoderError> {
        state.validate()?;
        state.self_attention.validate_runtime_ceiling(
            StateKind::SelfAttentionKv,
            self.metadata.max_target_positions,
        )?;
        state.cross_attention.validate_runtime_ceiling(
            StateKind::CrossAttentionKv,
            self.metadata.max_source_positions,
        )?;
        let capacity = state.resident_capacity();
        match &self.arena {
            Some(arena) if arena.capacity != capacity => Err(S2tDecoderError::Input(
                "resident decoder capacities changed",
            )),
            Some(_) => Ok(()),
            None => {
                self.arena = Some(DecoderArena::new(&self.runner, self.metadata, capacity)?);
                Ok(())
            }
        }
    }

    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add_vec(&self.weights.layers, "s2t decoder layer handles")?;
        if let Some(arena) = &self.arena {
            bytes.add_vec(&arena.cross, "s2t cross-KV handles")?;
            bytes.add_vec(&arena.self_kv, "s2t self-KV handles")?;
        }
        Ok(bytes.finish())
    }

    pub(super) fn quoted_handle_bytes(n_layers: usize) -> Result<u64, String> {
        n_layers
            .checked_mul(size_of::<S2tDecoderLayerWeights>() + 4 * size_of::<GgmlStaticTensor>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| "s2t decoder layer handle bytes overflowed".to_string())
    }

    fn populate_cross_kv(
        &mut self,
        encoder_rows: &[f32],
        frames: usize,
    ) -> Result<(), S2tDecoderError> {
        self.cached_positions = 0;
        self.cross_frames = 0;
        self.evidence = None;
        #[cfg(test)]
        {
            self.alignment = None;
        }
        let arena = self.arena.as_ref().ok_or(S2tDecoderError::Input(
            "decoder arena has not been prepared",
        ))?;
        let width = self.metadata.d_model;
        let expected = frames
            .checked_mul(width)
            .ok_or(S2tDecoderError::ShapeOverflow)?;
        if frames == 0
            || frames > arena.capacity.cross_attention_positions
            || encoder_rows.len() != expected
        {
            return Err(S2tDecoderError::Input(
                "encoder rows do not fit the planned cross-KV shape",
            ));
        }
        let row_stride = width
            .checked_mul(size_of::<f32>())
            .ok_or(S2tDecoderError::ShapeOverflow)?;
        let mut graph = self.runner.start_graph();
        let rows = graph
            .new_tensor_2d_f32(width, frames, "s2t_encoder_rows")
            .map_err(|source| graph_error("cross_kv_input", source))?;
        graph
            .set_input(rows)
            .map_err(|source| graph_error("cross_kv_input", source))?;
        for (layer, cache) in self.weights.layers.iter().zip(&arena.cross) {
            for ((weight, bias), target) in layer.cross_kv_projections().into_iter().zip(cache) {
                let projected = graph
                    .mul_mat(weight.as_graph_tensor(), rows)
                    .map_err(|source| graph_error("cross_kv_projection", source))?;
                let projected = graph
                    .add(projected, bias.as_graph_tensor())
                    .map_err(|source| graph_error("cross_kv_bias", source))?;
                // Only the active prefix of a capacity-sized buffer is written and read.
                let target = graph
                    .view_2d(
                        arena.arena.graph_tensor(*target),
                        width,
                        frames,
                        row_stride,
                        0,
                    )
                    .map_err(|source| graph_error("cross_kv_view", source))?;
                let write = graph
                    .cpy(projected, target)
                    .map_err(|source| graph_error("cross_kv_write", source))?;
                graph
                    .add_kv_write_root(write)
                    .map_err(|source| graph_error("cross_kv_root", source))?;
            }
        }
        graph
            .prepare_one_shot_outputs_for_upload(&[])
            .map_err(|source| graph_error("cross_kv_prepare", source))?;
        graph
            .set_f32_slice(rows, encoder_rows, "s2t_encoder_rows")
            .map_err(|source| graph_error("cross_kv_upload", source))?;
        graph
            .compute_side_effects()
            .map_err(|source| graph_error("cross_kv_compute", source))?;
        self.cross_frames = frames;
        Ok(())
    }

    fn compute_step(&mut self, tokens: &[u32]) -> Result<Vec<f32>, S2tDecoderError> {
        self.evidence = None;
        let arena = self.arena.as_ref().ok_or(S2tDecoderError::Input(
            "decoder arena has not been prepared",
        ))?;
        let meta = self.metadata;
        let offset = self.cached_positions;
        let count = tokens.len();
        let total = offset
            .checked_add(count)
            .ok_or(S2tDecoderError::ShapeOverflow)?;
        if count == 0
            || (offset != 0 && count != 1)
            || total > arena.capacity.self_attention_positions
            || self.cross_frames == 0
        {
            return Err(S2tDecoderError::Input(
                "decoder step does not fit the active KV state",
            ));
        }
        let (token_ids, position_ids) = decoder_input_ids(tokens, offset, meta)?;
        let mut graph = self.runner.start_graph();
        let token_tensor = graph
            .new_tensor_1d_i32(count, "s2t_decoder_tokens")
            .map_err(|source| graph_error("token_ids", source))?;
        let position_tensor = graph
            .new_tensor_1d_i32(count, "s2t_decoder_positions")
            .map_err(|source| graph_error("position_ids", source))?;
        graph
            .set_input(token_tensor)
            .map_err(|source| graph_error("token_ids", source))?;
        graph
            .set_input(position_tensor)
            .map_err(|source| graph_error("position_ids", source))?;
        let mask = if count > 1 {
            let mask = graph
                .new_tensor_3d_f16(count, count, 1, "s2t_decoder_causal_mask")
                .map_err(|source| graph_error("causal_mask", source))?;
            graph
                .set_input(mask)
                .map_err(|source| graph_error("causal_mask", source))?;
            Some(mask)
        } else {
            None
        };
        let token_state = graph
            .get_rows(self.weights.token_embedding.as_graph_tensor(), token_tensor)
            .map_err(|source| graph_error("token_embedding", source))?;
        let token_state = graph
            .scale(token_state, (meta.d_model as f32).sqrt())
            .map_err(|source| graph_error("token_embedding_scale", source))?;
        let positions = graph
            .get_rows(self.weights.positions.as_graph_tensor(), position_tensor)
            .map_err(|source| graph_error("position_embedding", source))?;
        let state = graph
            .add(token_state, positions)
            .map_err(|source| graph_error("embedding_sum", source))?;
        let config = Seq2SeqLayerConfig {
            hidden: meta.d_model,
            attention_heads: meta.decoder_n_heads,
            head_dim: meta.head_dim,
            token_count: count,
            n_seq: 1,
            total_token_count: total,
            position_offset: offset,
            layer_norm_epsilon: LAYER_NORM_EPSILON,
            ffn_activation: FeedForwardActivation::Relu,
            self_kv_max_positions: arena.capacity.self_attention_positions,
            cross_frame_count: self.cross_frames,
            cross_kv_max_positions: arena.capacity.cross_attention_positions,
            cross_hidden_size: meta.d_model,
        };
        let mut deferred_masks = Vec::new();
        #[cfg(test)]
        let mut taps = Vec::new();
        let state = seq2seq_layer_stack(
            &mut graph,
            state,
            &self.weights.layers,
            &arena.cross,
            &arena.self_kv,
            |_| S2tDecoderError::Input("decoder weight and KV layer counts differ"),
            |graph, state, _layer_index, layer, &[cross_k, cross_v], &[self_k, self_v]| {
                let result = seq2seq_layer(
                    graph,
                    state,
                    config,
                    layer.graph_weights(),
                    SelfKvHandle {
                        key: arena.arena.graph_tensor(self_k),
                        value: arena.arena.graph_tensor(self_v),
                        row_indices: None,
                        attention_mask: mask,
                    },
                    CrossKvHandle {
                        key: arena.arena.graph_tensor(cross_k),
                        value: arena.arena.graph_tensor(cross_v),
                    },
                    graph_error,
                )?;
                if let Some(deferred) = result.deferred_self_mask {
                    deferred_masks.push(deferred);
                }
                #[cfg(test)]
                if self.capture_alignment && offset == 0 && matches!(_layer_index, 0 | 5) {
                    taps.push(result.output);
                }
                Ok(result.output)
            },
        )?;
        let state = apply_affine_layer_norm(
            &graph,
            state,
            LAYER_NORM_EPSILON,
            self.weights.out_norm_weight.as_graph_tensor(),
            self.weights.out_norm_bias.as_graph_tensor(),
            AffineLayerNormSteps {
                norm: "out_norm",
                scale: "out_norm",
                bias: "out_norm",
            },
            graph_error,
        )?;
        let stride = meta
            .d_model
            .checked_mul(size_of::<f32>())
            .ok_or(S2tDecoderError::ShapeOverflow)?;
        let last_offset = (count - 1)
            .checked_mul(stride)
            .ok_or(S2tDecoderError::ShapeOverflow)?;
        let last = graph
            .view_2d(state, meta.d_model, 1, stride, last_offset)
            .map_err(|source| graph_error("last_token", source))?;
        let logits = graph
            .mul_mat(self.weights.token_embedding.as_graph_tensor(), last)
            .map_err(|source| graph_error("tied_output_projection", source))?;
        graph
            .set_output(logits)
            .map_err(|source| graph_error("logits_output", source))?;
        let outputs = [(logits, meta.vocab_size)];
        #[cfg(test)]
        let alignment_outputs;
        #[cfg(test)]
        let outputs = if self.capture_alignment && offset == 0 {
            if let [layer_0, layer_5] = taps.as_slice() {
                graph
                    .set_output(*layer_0)
                    .map_err(|source| graph_error("layer_0_output", source))?;
                graph
                    .set_output(*layer_5)
                    .map_err(|source| graph_error("layer_5_output", source))?;
                let elements = count
                    .checked_mul(meta.d_model)
                    .ok_or(S2tDecoderError::ShapeOverflow)?;
                alignment_outputs = [outputs[0], (*layer_0, elements), (*layer_5, elements)];
                alignment_outputs.as_slice()
            } else {
                return Err(S2tDecoderError::Input(
                    "alignment requires decoder layers 0 and 5",
                ));
            }
        } else {
            outputs.as_slice()
        };
        let roots: Vec<_> = outputs.iter().map(|(root, _)| *root).collect();
        graph
            .prepare_outputs_for_upload(&roots)
            .map_err(|source| graph_error("step_prepare", source))?;
        graph
            .set_i32_slice(token_tensor, &token_ids, "s2t_decoder_tokens")
            .map_err(|source| graph_error("token_upload", source))?;
        graph
            .set_i32_slice(position_tensor, &position_ids, "s2t_decoder_positions")
            .map_err(|source| graph_error("position_upload", source))?;
        if let Some(mask) = mask {
            let bits = build_causal_mask_f16_bits(count, "s2t_decoder_causal_mask", graph_error)?;
            graph
                .set_f16_bits_slice(mask, &bits, "s2t_decoder_causal_mask")
                .map_err(|source| graph_error("causal_mask_upload", source))?;
        }
        for (mask, bits) in deferred_masks {
            graph
                .set_f16_bits_slice(mask, &bits, "s2t_decoder_layer_mask")
                .map_err(|source| graph_error("layer_mask_upload", source))?;
        }
        let readback = graph
            .compute_outputs_f32_with_evidence(outputs.as_ref())
            .map_err(|source| graph_error("step_compute", source))?;
        let (values, evidence) = readback.into_parts();
        let mut values = values.into_iter();
        let logits = values
            .next()
            .ok_or(S2tDecoderError::Input("missing decoder logits output"))?;
        #[cfg(test)]
        if self.capture_alignment && offset == 0 {
            let layer_0 = values
                .next()
                .ok_or(S2tDecoderError::Input("missing layer 0 alignment output"))?;
            let layer_5 = values
                .next()
                .ok_or(S2tDecoderError::Input("missing layer 5 alignment output"))?;
            self.alignment = Some(DecoderAlignmentCapture {
                layer_0,
                layer_5,
                logits: logits.clone(),
            });
        }
        self.evidence = evidence;
        self.cached_positions = total;
        Ok(logits)
    }

    pub(super) fn decode(
        &mut self,
        encoder_rows: &[f32],
        frames: usize,
        state: Seq2SeqDecoderState,
        decode_text: impl Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
        context: &RequestExecutionContext,
    ) -> Result<Seq2SeqGreedyDecodeResult, S2tDecoderError> {
        let result = self.decode_inner(encoder_rows, frames, state, decode_text, context);
        let release = self
            .runner
            .release_request_compute_residency()
            .map_err(|source| graph_error("release_compute_residency", source));
        let result = result?;
        release?;
        Ok(result)
    }

    fn decode_inner(
        &mut self,
        encoder_rows: &[f32],
        frames: usize,
        state: Seq2SeqDecoderState,
        decode_text: impl Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
        context: &RequestExecutionContext,
    ) -> Result<Seq2SeqGreedyDecodeResult, S2tDecoderError> {
        if context.is_canceled() {
            return Err(Seq2SeqGreedyDecodeError::Canceled.into());
        }
        self.prepare_state(state)?;
        state.self_attention.validate_exact_shape(
            StateKind::SelfAttentionKv,
            self.metadata.max_generated_tokens,
        )?;
        state
            .cross_attention
            .validate_exact_shape(StateKind::CrossAttentionKv, frames)?;
        self.populate_cross_kv(encoder_rows, frames)?;
        let config = BuiltinSeq2SeqDecodePolicyConfigInput {
            initial_prompt_tokens: vec![self.metadata.decoder_start_token_id],
            eot_token_id: self.metadata.eos_token_id,
            vocab_size: self.metadata.vocab_size,
            max_generated_tokens: self.metadata.max_generated_tokens,
        };
        match run_builtin_seq2seq_decode_policy(
            S2T_DECODE_POLICY_ID,
            &config,
            &(),
            None,
            self,
            &decode_text,
            &context.control,
            context.decode_work_progress_observer(),
            context.unstable_decode_text_observer(),
        ) {
            Ok(output) => Ok(output),
            Err(Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
                generated_tokens,
                generated_probabilities,
                ..
            }) => Ok(Seq2SeqGreedyDecodeResult {
                text: decode_text(&generated_tokens)?,
                generated_tokens,
                generated_probabilities,
                stop_reason: Seq2SeqGreedyDecodeStopReason::BudgetExhausted,
            }),
            Err(error) => Err(error.into()),
        }
    }
}

fn decoder_input_ids(
    tokens: &[u32],
    offset: usize,
    metadata: S2tExecutionMetadata,
) -> Result<(Vec<i32>, Vec<i32>), S2tDecoderError> {
    let mut ids = Vec::with_capacity(tokens.len());
    let mut positions = Vec::with_capacity(tokens.len());
    let pad = metadata.pad_token_id as usize;
    let mut position = pad
        .checked_add(offset)
        .ok_or(S2tDecoderError::ShapeOverflow)?;
    for &token in tokens {
        if token as usize >= metadata.vocab_size {
            return Err(S2tDecoderError::Input("token is outside vocabulary"));
        }
        ids.push(i32::try_from(token).map_err(|_| S2tDecoderError::ShapeOverflow)?);
        let pos = if token == metadata.pad_token_id {
            pad
        } else {
            position = position
                .checked_add(1)
                .ok_or(S2tDecoderError::ShapeOverflow)?;
            position
        };
        if pos >= metadata.decoder_pe_rows {
            return Err(S2tDecoderError::Input("position is outside decoder table"));
        }
        positions.push(i32::try_from(pos).map_err(|_| S2tDecoderError::ShapeOverflow)?);
    }
    Ok((ids, positions))
}

impl Seq2SeqGreedyDecodeStepExecutor for S2tDecoderGraphRuntime {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let result = if input.generated_tokens.is_empty() && self.cached_positions == 0 {
            self.compute_step(input.initial_prompt_tokens)
        } else if let Some(token) = input.generated_tokens.last()
            && input
                .initial_prompt_tokens
                .len()
                .checked_add(input.generated_tokens.len() - 1)
                == Some(self.cached_positions)
        {
            self.compute_step(std::slice::from_ref(token))
        } else {
            Err(S2tDecoderError::Input(
                "incremental prefix does not match the self-KV cursor",
            ))
        };
        let logits = result.map_err(|error| match error {
            S2tDecoderError::Graph {
                source: GgmlCpuGraphError::Canceled,
                ..
            } => Seq2SeqGreedyDecodeError::Canceled,
            error => Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: error.to_string(),
            },
        })?;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits,
            greedy_token_hint: None,
        })
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.evidence.take()
    }
}

#[cfg(test)]
mod tests {
    use super::super::decoder_weights::{load_s2t_decoder_weights, tests::decoder_fixture};
    use super::*;
    use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
    use crate::models::seq2seq_decoder_state::Seq2SeqStateAxis;
    use crate::testing::TinyGgufFixtureSpec;

    #[test]
    fn decoder_uses_upstream_positional_offset_and_padding_row() {
        let (_dir, _preflight, meta) = decoder_fixture(
            TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-positions"),
        );
        let (_, positions) = decoder_input_ids(
            &[meta.decoder_start_token_id, meta.pad_token_id, 4],
            0,
            meta,
        )
        .unwrap();
        assert_eq!(positions, [2, 1, 3]);
        let (_, positions) = decoder_input_ids(&[4], 3, meta).unwrap();
        assert_eq!(positions, [5]);
        assert!(decoder_input_ids(&[meta.vocab_size as u32], 0, meta).is_err());
        assert!(decoder_input_ids(&[4], meta.decoder_pe_rows, meta).is_err());
    }

    #[test]
    fn decoder_prefills_and_appends_one_token_in_a_resident_arena() {
        let (_dir, preflight, meta) = decoder_fixture(
            TinyGgufFixtureSpec::s2t_oasr_v1_runtime_ready("s2t-decode-graph"),
        );
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        let weights = load_s2t_decoder_weights(&reader, &meta).unwrap();
        let mut decoder =
            S2tDecoderGraphRuntime::new(weights, meta, &preflight, GgmlCpuGraphBackend::Cpu)
                .unwrap();
        decoder.prepare_state(test_state(meta)).unwrap();
        assert!(
            decoder
                .compute_step(&[meta.decoder_start_token_id])
                .is_err()
        );
        decoder
            .populate_cross_kv(&vec![0.25; 2 * meta.d_model], 2)
            .unwrap();
        let prefix = [meta.decoder_start_token_id, 4];
        let first = decoder
            .decode_step_logits(Seq2SeqGreedyDecodeStepInput {
                initial_prompt_tokens: &prefix,
                generated_tokens: &[],
                step_index: 0,
            })
            .unwrap();
        assert_eq!(first.logits.len(), meta.vocab_size);
        assert!(first.logits.iter().all(|value| value.is_finite()));
        assert_eq!(decoder.cached_positions, 2);
        let second = decoder
            .decode_step_logits(Seq2SeqGreedyDecodeStepInput {
                initial_prompt_tokens: &prefix,
                generated_tokens: &[5],
                step_index: 1,
            })
            .unwrap();
        assert_eq!(second.logits.len(), meta.vocab_size);
        assert!(second.logits.iter().all(|value| value.is_finite()));
        assert_eq!(decoder.cached_positions, 3);
        decoder
            .populate_cross_kv(&vec![0.5; meta.d_model], 1)
            .unwrap();
        assert_eq!(decoder.cached_positions, 0);
        assert_eq!(decoder.cross_frames, 1);
    }

    fn test_state(meta: S2tExecutionMetadata) -> Seq2SeqDecoderState {
        Seq2SeqDecoderState {
            self_attention: Seq2SeqStateAxis {
                logical_positions: 4,
                resident_positions: 4,
                hard_position_cap: meta.max_target_positions,
            },
            cross_attention: Seq2SeqStateAxis {
                logical_positions: 2,
                resident_positions: 4,
                hard_position_cap: meta.max_source_positions,
            },
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decoder_metal_full_device_matches_cpu_for_prefill_and_incremental() {
        use super::super::runtime_contract::{parse_s2t_execution_metadata, s2t_runtime_tensors};
        use crate::ggml_runtime::{
            GgufWriteTensor, GgufWriteTensorType, GgufWriteValue, RequestBackendPreference,
            install_request_backend_override, write_gguf_file_v0,
        };
        use crate::models::native_execution_services::{
            current_execution_lane_key, install_resolved_execution_lane,
        };
        use crate::nn::half::f32_to_f16_bits;

        if crate::ggml_runtime::ggml_runtime_info()
            .metal_backend_name
            .is_none()
        {
            eprintln!("skipped: no Metal backend");
            return;
        }
        // Checkpoint head width and bounded, nonzero weights keep the synthetic
        // attention scores out of saturation; the legacy tiny payload spans [-4, 4].
        let fixture =
            TinyGgufFixtureSpec::s2t_oasr_v1_metadata_ready_for_runtime_fail_closed("s2t-metal")
                .with_metadata("s2t.d_model", "128")
                .with_metadata("s2t.head_dim", "64");
        let meta = parse_s2t_execution_metadata(&fixture.metadata).unwrap();
        let metadata = fixture
            .metadata
            .into_iter()
            .map(|(key, value)| (key, GgufWriteValue::String(value)))
            .collect();
        let mut seed = 42_u32;
        let tensors: Vec<_> = s2t_runtime_tensors(&meta)
            .into_iter()
            .filter(|(name, _)| name.starts_with("dec."))
            .map(|(name, dims)| {
                let values = (0..dims.iter().product::<u64>()).map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let weight = (((seed >> 16) % 2_001) as f32 - 1_000.0) * 0.00008;
                    if name.ends_with(".norm.weight") || name == "dec.out_norm.weight" {
                        1.0 + 0.1 * weight
                    } else if name.ends_with(".bias") {
                        0.1 * weight
                    } else if name == "dec.pos_enc.pe" {
                        4.0 * weight
                    } else {
                        weight
                    }
                });
                let (tensor_type, data) = if name.ends_with(".weight") && dims.len() >= 2 {
                    (
                        GgufWriteTensorType::F16,
                        values
                            .flat_map(|value| f32_to_f16_bits(value).to_le_bytes())
                            .collect(),
                    )
                } else {
                    (
                        GgufWriteTensorType::F32,
                        values.flat_map(f32::to_le_bytes).collect(),
                    )
                };
                GgufWriteTensor {
                    name,
                    dims,
                    tensor_type,
                    data,
                }
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2t-metal.gguf");
        write_gguf_file_v0(&path, &metadata, &tensors).unwrap();
        let preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(&path)
                .unwrap();
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        let run = |backend| {
            let preference = if backend == GgmlCpuGraphBackend::Metal {
                RequestBackendPreference::Accelerated
            } else {
                RequestBackendPreference::CpuOnly
            };
            let _preference = install_request_backend_override(Some(preference));
            let _lane = install_resolved_execution_lane(current_execution_lane_key(backend));
            let weights = load_s2t_decoder_weights(&reader, &meta).unwrap();
            let mut decoder =
                S2tDecoderGraphRuntime::new(weights, meta, &preflight, backend).unwrap();
            assert_eq!(decoder.runner.backend_kind(), backend);
            if backend == GgmlCpuGraphBackend::Metal {
                assert!(
                    !decoder.runner.uses_scheduler(),
                    "Metal must not fall back to CPU"
                );
            }
            decoder.prepare_state(test_state(meta)).unwrap();
            let rows: Vec<_> = (0..2 * meta.d_model)
                .map(|i| (i as f32 * 0.17).sin())
                .collect();
            decoder.populate_cross_kv(&rows, 2).unwrap();
            [
                decoder
                    .compute_step(&[meta.decoder_start_token_id, 4])
                    .unwrap(),
                decoder.compute_step(&[5]).unwrap(),
            ]
        };
        let cpu = run(GgmlCpuGraphBackend::Cpu);
        let metal = run(GgmlCpuGraphBackend::Metal);
        for (cpu, metal) in cpu.into_iter().flatten().zip(metal.into_iter().flatten()) {
            assert!(
                (cpu - metal).abs() <= 0.005 + 0.002 * cpu.abs(),
                "CPU {cpu}, Metal {metal}"
            );
        }
    }
}
