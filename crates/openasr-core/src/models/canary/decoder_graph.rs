//! Canary pre-norm decoder with a reusable resident self/cross-KV arena.

use thiserror::Error;

use crate::RequestExecutionContext;
use crate::arch::CANARY_DECODE_POLICY_ID;
use crate::capacity::topology::StateKind;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError,
    GgmlCpuGraphRunner, GgmlCpuTensor, GgmlLoadedWeightContext, GgmlSelectionEvidenceRef,
    GgmlStaticTensor, GgmlStaticTensorArena, GgufRuntimeSourcePreflight,
    ResolvedFamilyRuntimeInput,
};
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
};
use crate::models::device_greedy_token::{
    DeviceGreedyStepOutputMode, compute_greedy_step_output_with_evidence,
    device_greedy_step_output_mode_for_resolved_runtime,
};
use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqResidentCapacity};
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeStepExecutor,
    Seq2SeqGreedyDecodeStepInput, Seq2SeqGreedyDecodeStepLogitsOutput,
    Seq2SeqGreedyDecodeStopReason,
};
use crate::models::system_memory_owner::SystemMemoryCapacity;
use crate::nn::decoder::{
    CrossKvHandle, SelfKvHandle, Seq2SeqLayerConfig, Seq2SeqReusableDecodeGraph,
    build_causal_mask_f16_bits, build_fixed_kv_attention_mask_bits, last_token_hidden_view,
    reusable_decode_graph_supported, seq2seq_layer, seq2seq_layer_stack,
};
use crate::nn::ffn::FeedForwardActivation;
use crate::nn::norm::{AffineLayerNormSteps, apply_affine_layer_norm};

use super::decoder_weights::{
    CanaryDecoderLayerWeights, CanaryDecoderWeightHandles, CanaryDecoderWeights,
    CanaryDecoderWeightsError,
};
use super::graph_config::canary_decoder_graph_config;
use super::runtime_contract::CanaryExecutionMetadata;

const LAYER_NORM_EPSILON: f32 = 1.0e-5;

#[derive(Debug, Error)]
pub(crate) enum CanaryDecoderError {
    #[error(transparent)]
    Weights(#[from] CanaryDecoderWeightsError),
    #[error("invalid canary decoder state: {0}")]
    State(#[from] crate::models::seq2seq_decoder_state::Seq2SeqDecoderStateError),
    #[error("invalid canary decoder input: {0}")]
    Input(&'static str),
    #[error("canary decoder shape overflowed")]
    ShapeOverflow,
    #[error("canary decoder graph failed at '{step}': {source}")]
    Graph {
        step: &'static str,
        #[source]
        source: GgmlCpuGraphError,
    },
    #[error(transparent)]
    Decode(#[from] Seq2SeqGreedyDecodeError),
}

fn graph_error(step: &'static str, source: GgmlCpuGraphError) -> CanaryDecoderError {
    CanaryDecoderError::Graph { step, source }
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
        meta: CanaryExecutionMetadata,
        capacity: Seq2SeqResidentCapacity,
    ) -> Result<Self, CanaryDecoderError> {
        let tensors = meta
            .decoder_n_layers
            .checked_mul(4)
            .ok_or(CanaryDecoderError::ShapeOverflow)?;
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
                        meta.d_model / meta.decoder_n_heads,
                        capacity.self_attention_positions,
                        meta.decoder_n_heads,
                        name,
                    )
                    .map_err(|source| graph_error("self_kv_alloc", source))
            };
            cross.push([
                cross_tensor("canary_cross_k")?,
                cross_tensor("canary_cross_v")?,
            ]);
            self_kv.push([self_tensor("canary_self_k")?, self_tensor("canary_self_v")?]);
        }
        arena
            .allocate_backend_buffer()
            .map_err(|source| graph_error("kv_buffer", source))?;
        // The fixed-span attention kernel can read masked values past the prefix.
        // A NaN in an uninitialized slot would survive multiplication by zero.
        for tensor in self_kv.iter().flatten() {
            arena
                .zero_tensor_bytes(*tensor, "canary_self_kv")
                .map_err(|source| graph_error("self_kv_initialize", source))?;
        }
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
    pub layer_3: Vec<f32>,
    pub logits_8: Vec<f32>,
    pub logits: Vec<f32>,
}

pub(crate) struct CanaryDecoderGraphRuntime {
    arena: Option<DecoderArena>,
    weights: CanaryDecoderWeightHandles,
    _loaded: GgmlLoadedWeightContext,
    runner: GgmlCpuGraphRunner,
    metadata: CanaryExecutionMetadata,
    cross_frames: usize,
    context_bytes: usize,
    #[cfg(test)]
    pub(super) reuse_builds: usize,
    #[cfg(test)]
    pub(super) capture_alignment: bool,
    #[cfg(test)]
    pub(super) alignment: Option<DecoderAlignmentCapture>,
}

impl CanaryDecoderGraphRuntime {
    pub(super) fn retains_source_mapping(&self) -> bool {
        self._loaded.resident_host_import_capability().is_some()
    }

    pub(crate) fn new(
        weights: CanaryDecoderWeights,
        metadata: CanaryExecutionMetadata,
        runtime_preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, CanaryDecoderError> {
        let mut config = canary_decoder_graph_config(backend);
        // Budget graph metadata for every declared layer, including views and
        // KV write roots; ggml's forward expansion assumes this capacity fits.
        let graph_nodes = metadata
            .decoder_n_layers
            .checked_mul(128)
            .and_then(|nodes| nodes.checked_add(64))
            .ok_or(CanaryDecoderError::ShapeOverflow)?;
        if graph_nodes > config.graph_size {
            config.set_graph_node_capacity(graph_nodes);
        }
        let context_bytes = config.context_bytes;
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
            context_bytes,
            #[cfg(test)]
            reuse_builds: 0,
            #[cfg(test)]
            capture_alignment: false,
            #[cfg(test)]
            alignment: None,
        })
    }

    pub(super) fn prepare_state(
        &mut self,
        state: Seq2SeqDecoderState,
    ) -> Result<(), CanaryDecoderError> {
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
            Some(arena) if arena.capacity != capacity => Err(CanaryDecoderError::Input(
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
        bytes.add_vec(&self.weights.layers, "canary decoder layer handles")?;
        if let Some(arena) = &self.arena {
            bytes.add_vec(&arena.cross, "canary cross-KV handles")?;
            bytes.add_vec(&arena.self_kv, "canary self-KV handles")?;
        }
        Ok(bytes.finish())
    }

    pub(super) fn quoted_handle_bytes(n_layers: usize) -> Result<u64, String> {
        n_layers
            .checked_mul(size_of::<CanaryDecoderLayerWeights>() + 4 * size_of::<GgmlStaticTensor>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| "canary decoder layer handle bytes overflowed".to_string())
    }

    fn populate_cross_kv(
        &mut self,
        encoder_rows: &[f32],
        frames: usize,
    ) -> Result<(), CanaryDecoderError> {
        self.cross_frames = 0;
        #[cfg(test)]
        {
            self.alignment = None;
        }
        let arena = self.arena.as_ref().ok_or(CanaryDecoderError::Input(
            "decoder arena has not been prepared",
        ))?;
        let width = self.metadata.d_model;
        let expected = frames
            .checked_mul(width)
            .ok_or(CanaryDecoderError::ShapeOverflow)?;
        if frames == 0
            || frames > arena.capacity.cross_attention_positions
            || encoder_rows.len() != expected
        {
            return Err(CanaryDecoderError::Input(
                "encoder rows do not fit the planned cross-KV shape",
            ));
        }
        let row_stride = width
            .checked_mul(size_of::<f32>())
            .ok_or(CanaryDecoderError::ShapeOverflow)?;
        let mut graph = self.runner.start_graph();
        let rows = graph
            .new_tensor_2d_f32(width, frames, "canary_encoder_rows")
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
            .set_f32_slice(rows, encoder_rows, "canary_encoder_rows")
            .map_err(|source| graph_error("cross_kv_upload", source))?;
        graph
            .compute_side_effects()
            .map_err(|source| graph_error("cross_kv_compute", source))?;
        self.cross_frames = frames;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode(
        &mut self,
        encoder_rows: &[f32],
        frames: usize,
        state: Seq2SeqDecoderState,
        prompt: &[u32],
        runtime: ResolvedFamilyRuntimeInput,
        decode_text: impl Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
        context: &RequestExecutionContext,
    ) -> Result<Seq2SeqGreedyDecodeResult, CanaryDecoderError> {
        if context.is_canceled() {
            return Err(Seq2SeqGreedyDecodeError::Canceled.into());
        }
        self.prepare_state(state)?;
        let positions = crate::capacity::topology::causal_prefix_positions_with_context_cap(
            "canary.decoder.self_kv",
            prompt.len(),
            self.metadata.max_generated_tokens,
            self.metadata.max_target_positions,
        )
        .map_err(|_| CanaryDecoderError::Input("prompt and generation exceed decoder capacity"))?;
        state
            .self_attention
            .validate_exact_shape(StateKind::SelfAttentionKv, positions)?;
        state
            .cross_attention
            .validate_exact_shape(StateKind::CrossAttentionKv, frames)?;
        let config = BuiltinSeq2SeqDecodePolicyConfigInput {
            initial_prompt_tokens: prompt.to_vec(),
            eot_token_id: self.metadata.eos_token_id,
            vocab_size: self.metadata.vocab_size,
            max_generated_tokens: self.metadata.max_generated_tokens,
        };
        // The persistent graph borrows this request's cross-KV span. Drop it
        // before releasing scratch, including on cancellation or failed prefill.
        let result = self.populate_cross_kv(encoder_rows, frames).and_then(|()| {
            let mut steps = DecodeSteps::new(self, runtime.for_serial_cpu_seq2seq(), positions);
            match run_builtin_seq2seq_decode_policy(
                CANARY_DECODE_POLICY_ID,
                &config,
                &(),
                None,
                &mut steps,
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
        });
        let release = self
            .runner
            .release_request_compute_residency()
            .map_err(|source| graph_error("release_compute_residency", source));
        let output = result?;
        release?;
        Ok(output)
    }
}

struct StepGraph<'a> {
    tokens: GgmlCpuTensor<'a>,
    positions: GgmlCpuTensor<'a>,
    mask: Option<GgmlCpuTensor<'a>>,
    logits: GgmlCpuTensor<'a>,
    top1: Option<GgmlCpuTensor<'a>>,
    #[cfg(test)]
    taps: Vec<GgmlCpuTensor<'a>>,
}

impl DecoderArena {
    fn build_step<'a>(
        &self,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        weights: &CanaryDecoderWeightHandles,
        config: Seq2SeqLayerConfig,
        fixed_span: bool,
        output_mode: DeviceGreedyStepOutputMode,
        #[cfg(test)] capture: bool,
    ) -> Result<StepGraph<'a>, CanaryDecoderError> {
        let count = config.token_count;
        let tokens = graph
            .new_tensor_1d_i32(count, "canary_tokens")
            .map_err(|source| graph_error("token_ids", source))?;
        let positions = graph
            .new_tensor_1d_i32(count, "canary_positions")
            .map_err(|source| graph_error("position_ids", source))?;
        let mask = if count > 1 || fixed_span {
            Some(
                graph
                    .new_tensor_3d_f16(config.total_token_count, count, 1, "canary_mask")
                    .map_err(|source| graph_error("mask", source))?,
            )
        } else {
            None
        };
        for input in [Some(tokens), Some(positions), mask].into_iter().flatten() {
            graph
                .set_input(input)
                .map_err(|source| graph_error("step_input", source))?;
        }
        let token_state = graph
            .get_rows(weights.token_embedding.as_graph_tensor(), tokens)
            .map_err(|source| graph_error("token_embedding", source))?;
        let position_state = graph
            .get_rows(weights.positions.as_graph_tensor(), positions)
            .map_err(|source| graph_error("position_embedding", source))?;
        // NeMo normalizes the unscaled sum, not each embedding separately.
        let state = graph
            .add(token_state, position_state)
            .map_err(|source| graph_error("embedding_sum", source))?;
        let state = apply_affine_layer_norm(
            graph,
            state,
            LAYER_NORM_EPSILON,
            weights.emb_ln.weight.as_graph_tensor(),
            weights.emb_ln.bias.as_graph_tensor(),
            AffineLayerNormSteps {
                norm: "emb_ln",
                scale: "emb_ln",
                bias: "emb_ln",
            },
            graph_error,
        )?;
        #[cfg(test)]
        let mut taps = Vec::new();
        let state = seq2seq_layer_stack(
            graph,
            state,
            &weights.layers,
            &self.cross,
            &self.self_kv,
            |_| CanaryDecoderError::Input("decoder weight and KV layer counts differ"),
            |graph, state, _index, layer, &[cross_k, cross_v], &[self_k, self_v]| {
                let result = seq2seq_layer(
                    graph,
                    state,
                    config,
                    layer.graph_weights(),
                    SelfKvHandle {
                        key: self.arena.graph_tensor(self_k),
                        value: self.arena.graph_tensor(self_v),
                        // Single-sequence KV slots and NeMo positions coincide.
                        row_indices: fixed_span.then_some(positions),
                        attention_mask: mask,
                    },
                    CrossKvHandle {
                        key: self.arena.graph_tensor(cross_k),
                        value: self.arena.graph_tensor(cross_v),
                    },
                    graph_error,
                )?;
                debug_assert!(result.deferred_self_mask.is_none());
                #[cfg(test)]
                if capture && matches!(_index, 0 | 3) {
                    taps.push(result.output);
                }
                Ok(result.output)
            },
        )?;
        let state = apply_affine_layer_norm(
            graph,
            state,
            LAYER_NORM_EPSILON,
            weights.out_norm_weight.as_graph_tensor(),
            weights.out_norm_bias.as_graph_tensor(),
            AffineLayerNormSteps {
                norm: "out_norm",
                scale: "out_norm",
                bias: "out_norm",
            },
            graph_error,
        )?;
        let last = last_token_hidden_view(graph, state, config.hidden, count)
            .map_err(|source| graph_error("last_token", source))?;
        let projected = graph
            .mul_mat(weights.head.weight.as_graph_tensor(), last)
            .map_err(|source| graph_error("head_projection", source))?;
        let logits = graph
            .add(projected, weights.head.bias.as_graph_tensor())
            .map_err(|source| graph_error("head_bias", source))?;
        let top1 = if output_mode == DeviceGreedyStepOutputMode::DeviceTop1 {
            Some(
                graph
                    .top1_argmax_first_max(logits)
                    .map_err(|source| graph_error("top1", source))?,
            )
        } else {
            None
        };
        let roots = [top1.unwrap_or(logits)];
        #[cfg(test)]
        let roots: Vec<_> = roots.into_iter().chain(taps.iter().copied()).collect();
        for &output in &roots {
            graph
                .set_output(output)
                .map_err(|source| graph_error("step_output", source))?;
        }
        graph
            .prepare_outputs_for_upload(&roots)
            .map_err(|source| graph_error("step_prepare", source))?;
        Ok(StepGraph {
            tokens,
            positions,
            mask,
            logits,
            top1,
            #[cfg(test)]
            taps,
        })
    }
}

struct DecodeSteps<'a> {
    decoder: &'a mut CanaryDecoderGraphRuntime,
    reuse: Option<Seq2SeqReusableDecodeGraph>,
    allow_reuse: bool,
    output_mode: DeviceGreedyStepOutputMode,
    max_positions: usize,
    cached_positions: usize,
    evidence: Option<GgmlSelectionEvidenceRef>,
}

impl<'a> DecodeSteps<'a> {
    fn new(
        decoder: &'a mut CanaryDecoderGraphRuntime,
        runtime: ResolvedFamilyRuntimeInput,
        max_positions: usize,
    ) -> Self {
        let output_mode = device_greedy_step_output_mode_for_resolved_runtime(runtime);
        #[cfg(test)]
        let output_mode = if decoder.capture_alignment {
            DeviceGreedyStepOutputMode::FullLogits
        } else {
            output_mode
        };
        Self {
            decoder,
            reuse: None,
            allow_reuse: reusable_decode_graph_supported(runtime.reuse_mode()),
            output_mode,
            max_positions,
            cached_positions: 0,
            evidence: None,
        }
    }

    fn compute_step(
        &mut self,
        tokens: &[u32],
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, CanaryDecoderError> {
        let decoder = &mut *self.decoder;
        let arena = decoder
            .arena
            .as_ref()
            .ok_or(CanaryDecoderError::Input("missing decoder arena"))?;
        let meta = decoder.metadata;
        let offset = self.cached_positions;
        let count = tokens.len();
        let total = offset
            .checked_add(count)
            .ok_or(CanaryDecoderError::ShapeOverflow)?;
        if count == 0
            || (offset != 0 && count != 1)
            || total > self.max_positions
            || self.max_positions > arena.capacity.self_attention_positions
            || decoder.cross_frames == 0
            || tokens
                .iter()
                .any(|&id| id as usize >= meta.vocab_size || id > i32::MAX as u32)
        {
            return Err(CanaryDecoderError::Input(
                "invalid decoder tokens or KV span",
            ));
        }
        let fixed = self.allow_reuse && offset > 0;
        let config = Seq2SeqLayerConfig {
            hidden: meta.d_model,
            attention_heads: meta.decoder_n_heads,
            head_dim: meta.d_model / meta.decoder_n_heads,
            token_count: count,
            n_seq: 1,
            total_token_count: if fixed { self.max_positions } else { total },
            position_offset: if fixed { 0 } else { offset },
            layer_norm_epsilon: LAYER_NORM_EPSILON,
            ffn_activation: FeedForwardActivation::Relu,
            self_kv_max_positions: arena.capacity.self_attention_positions,
            cross_frame_count: decoder.cross_frames,
            cross_kv_max_positions: arena.capacity.cross_attention_positions,
            cross_hidden_size: meta.d_model,
        };
        let (output, evidence) = if fixed {
            if self.reuse.is_none() {
                let mut session = decoder
                    .runner
                    .start_persistent_graph_session(decoder.context_bytes)
                    .map_err(|source| graph_error("reuse_session", source))?;
                let step = arena.build_step(
                    session.builder(),
                    &decoder.weights,
                    config,
                    true,
                    self.output_mode,
                    #[cfg(test)]
                    false,
                )?;
                let mask = step
                    .mask
                    .ok_or(CanaryDecoderError::Input("missing fixed-span mask"))?;
                self.reuse = Some(
                    Seq2SeqReusableDecodeGraph::new_with_borrowed_kv_arena_and_optional_top1(
                        session,
                        self.max_positions,
                        1,
                        step.tokens,
                        step.positions,
                        step.positions,
                        mask,
                        step.logits,
                        step.top1,
                    ),
                );
                #[cfg(test)]
                {
                    decoder.reuse_builds += 1;
                }
            }
            let reuse = self
                .reuse
                .as_mut()
                .ok_or(CanaryDecoderError::Input("missing reusable graph"))?;
            let (token, position, mask, logits, top1) = (
                reuse.token_id,
                reuse.position,
                reuse.attention_mask,
                reuse.logits,
                reuse.top1,
            );
            let graph = reuse.builder();
            graph
                .set_i32_slice(token, &[tokens[0] as i32], "canary_tokens")
                .map_err(|source| graph_error("token_upload", source))?;
            let position_id =
                i32::try_from(offset).map_err(|_| CanaryDecoderError::ShapeOverflow)?;
            graph
                .set_i32_slice(position, &[position_id], "canary_positions")
                .map_err(|source| graph_error("position_upload", source))?;
            let mask_bits = build_fixed_kv_attention_mask_bits(self.max_positions, total)
                .map_err(|source| graph_error("fixed_mask", source))?;
            graph
                .set_f16_bits_slice(mask, &mask_bits, "canary_mask")
                .map_err(|source| graph_error("mask_upload", source))?;
            compute_greedy_step_output_with_evidence(graph, logits, top1, meta.vocab_size)
                .map_err(|source| graph_error("reuse_compute", source))?
        } else {
            let mut graph = decoder.runner.start_graph();
            let step = arena.build_step(
                &mut graph,
                &decoder.weights,
                config,
                false,
                self.output_mode,
                #[cfg(test)]
                {
                    decoder.capture_alignment && offset == 0
                },
            )?;
            let ids: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
            let positions = (offset..total)
                .map(i32::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| CanaryDecoderError::ShapeOverflow)?;
            graph
                .set_i32_slice(step.tokens, &ids, "canary_tokens")
                .map_err(|source| graph_error("token_upload", source))?;
            graph
                .set_i32_slice(step.positions, &positions, "canary_positions")
                .map_err(|source| graph_error("position_upload", source))?;
            if let Some(mask) = step.mask {
                let bits = build_causal_mask_f16_bits(count, "canary_mask", graph_error)?;
                graph
                    .set_f16_bits_slice(mask, &bits, "canary_mask")
                    .map_err(|source| graph_error("mask_upload", source))?;
            }
            #[cfg(test)]
            if decoder.capture_alignment && offset == 0 {
                let [layer_0, layer_3] = step.taps.as_slice() else {
                    return Err(CanaryDecoderError::Input(
                        "alignment requires decoder layers 0 and 3",
                    ));
                };
                let elements = count
                    .checked_mul(meta.d_model)
                    .ok_or(CanaryDecoderError::ShapeOverflow)?;
                let outputs = [
                    (step.logits, meta.vocab_size),
                    (*layer_0, elements),
                    (*layer_3, elements),
                ];
                let (values, evidence) = graph
                    .compute_outputs_f32_with_evidence(&outputs)
                    .map_err(|source| graph_error("alignment_compute", source))?
                    .into_parts();
                let [logits, layer_0, layer_3]: [Vec<f32>; 3] = values
                    .try_into()
                    .map_err(|_| CanaryDecoderError::Input("missing decoder alignment output"))?;
                decoder.alignment = Some(DecoderAlignmentCapture {
                    layer_0,
                    layer_3,
                    logits: logits.clone(),
                    logits_8: Vec::new(),
                });
                self.evidence = evidence;
                self.cached_positions = total;
                return Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                    logits,
                    greedy_token_hint: None,
                });
            }
            compute_greedy_step_output_with_evidence(
                &mut graph,
                step.logits,
                step.top1,
                meta.vocab_size,
            )
            .map_err(|source| graph_error("step_compute", source))?
        };
        self.evidence = evidence;
        self.cached_positions = total;
        Ok(output)
    }
}

impl Seq2SeqGreedyDecodeStepExecutor for DecodeSteps<'_> {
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
            Err(CanaryDecoderError::Input(
                "incremental prefix does not match the self-KV cursor",
            ))
        };
        let output = result.map_err(|error| match error {
            CanaryDecoderError::Graph {
                source: GgmlCpuGraphError::Canceled | GgmlCpuGraphError::Aborted,
                ..
            } => Seq2SeqGreedyDecodeError::Canceled,
            error => Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: error.to_string(),
            },
        })?;
        #[cfg(test)]
        if input.step_index == 8
            && let Some(capture) = &mut self.decoder.alignment
        {
            capture.logits_8.clone_from(&output.logits);
        }
        Ok(output)
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.evidence.take()
    }
}

#[cfg(test)]
mod tests {
    use super::super::decoder_weights::{load_canary_decoder_weights, tests::decoder_fixture};
    use super::*;
    use crate::ggml_runtime::{AutoGpuPolicy, GgmlDecodeOutputContract, RequestBackendPreference};
    use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
    use crate::models::seq2seq_decoder_state::Seq2SeqStateAxis;
    use crate::testing::TinyGgufFixtureSpec;

    #[test]
    fn one_incremental_graph_matches_fresh_steps_and_rejects_out_of_bounds_ids() {
        let (_dir, preflight, meta) = decoder_fixture(
            TinyGgufFixtureSpec::canary_oasr_v1_runtime_ready("canary-decode-graph"),
        );
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).unwrap();
        let weights = load_canary_decoder_weights(&reader, &meta).unwrap();
        let mut decoder =
            CanaryDecoderGraphRuntime::new(weights, meta, &preflight, GgmlCpuGraphBackend::Cpu)
                .unwrap();
        let positions = 12;
        decoder
            .prepare_state(Seq2SeqDecoderState {
                self_attention: Seq2SeqStateAxis {
                    logical_positions: positions,
                    resident_positions: positions,
                    hard_position_cap: meta.max_target_positions,
                },
                cross_attention: Seq2SeqStateAxis {
                    logical_positions: 2,
                    resident_positions: 2,
                    hard_position_cap: meta.max_source_positions,
                },
            })
            .unwrap();
        let runtime = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
            Some(RequestBackendPreference::CpuOnly),
            AutoGpuPolicy::AllBackends,
            GgmlDecodeOutputContract::FullLogits,
        );
        let mut run = |runtime| {
            decoder
                .populate_cross_kv(&vec![0.25; 2 * meta.d_model], 2)
                .unwrap();
            let mut steps = DecodeSteps::new(&mut decoder, runtime, positions);
            assert!(steps.compute_step(&[meta.vocab_size as u32]).is_err());
            let mut values = steps.compute_step(&[4; 9]).unwrap().logits;
            for id in [5, 6, 7] {
                values.extend(steps.compute_step(&[id]).unwrap().logits);
            }
            assert_eq!(values.len(), 4 * meta.vocab_size);
            assert!(steps.compute_step(&[4]).is_err());
            values
        };
        let fresh = run(runtime);
        let reused = run(runtime.for_serial_cpu_seq2seq());
        assert_eq!(decoder.reuse_builds, 1);
        for (a, b) in fresh.into_iter().zip(reused) {
            assert!(
                (a - b).abs() <= 0.005 + 0.002 * a.abs(),
                "fresh {a}, reused {b}"
            );
        }
    }
}
