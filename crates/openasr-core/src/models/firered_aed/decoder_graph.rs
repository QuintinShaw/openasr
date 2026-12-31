//! FireRed's pre-norm Transformer decoder with scaled token embeddings,
//! absolute position embeddings, GELU FFNs, and an untied output projection.
//! Cross K/V is projected once; the token graph reads and appends backend KV.

use thiserror::Error;

use crate::ggml_runtime::{
    GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlCpuTensor,
    GgmlDecodeReuseMode, GgmlLoadedWeightContext, GgmlSelectionEvidenceRef, GgmlStaticTensor,
    GgmlStaticTensorArena, GgufRuntimeSourcePreflight,
};
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
};
use crate::models::device_greedy_token::{DeviceGreedyStepOutputMode, device_top1_token_id};
use crate::models::seq2seq_decoder_state::Seq2SeqDecoderState;
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeStopReason,
};
use crate::nn::decoder::seq2seq_session::{Seq2SeqDecodeSession, Seq2SeqDecoder};
use crate::nn::decoder::{
    CrossKvHandle, SelfKvHandle, Seq2SeqLayerConfig, Seq2SeqLayerWeights,
    Seq2SeqReusableDecodeGraph, build_fixed_kv_attention_mask_bits,
    reusable_decode_graph_supported, seq2seq_layer,
};
use crate::nn::ffn::FeedForwardActivation;
use crate::nn::norm::{AffineLayerNormSteps, apply_affine_layer_norm};

use super::decoder_weights::{
    FireRedDecoderLayerWeights, FireRedDecoderWeights, FireRedDecoderWeightsError,
};
use super::firered_encoder_support::graph::FireRedEncoderOutput;
use super::runtime_contract::FireRedAedExecutionMetadata;

const FIRERED_DECODER_LAYER_NORM_EPSILON: f32 = 1.0e-5;
/// Static tensors created directly in the decoder's arena (not through
/// `start_graph`): one shared zero-bias vector plus, per decoder layer, a
/// cross-K/cross-V pair and a self-K/self-V pair.
const FIRERED_DECODER_ARENA_TENSORS_PER_LAYER: usize = 4;
const FIRERED_DECODER_ARENA_FIXED_TENSORS: usize = 1;

#[derive(Debug, Error)]
pub(crate) enum FireRedDecoderError {
    #[error("firered-aed decoder weights: {0}")]
    Weights(#[from] FireRedDecoderWeightsError),
    #[error("firered-aed decoder input is invalid: {reason}")]
    InvalidInput { reason: String },
    #[error("firered-aed decoder graph construction failed at '{step}': {source}")]
    GraphBuildFailed {
        step: &'static str,
        #[source]
        source: GgmlCpuGraphError,
    },
    #[error("firered-aed decoder graph execution failed: {reason}")]
    GraphExecutionFailed { reason: String },
    #[error("firered-aed decoder shape overflowed")]
    ShapeOverflow,
}

fn map_err(step: &'static str, source: GgmlCpuGraphError) -> FireRedDecoderError {
    FireRedDecoderError::GraphBuildFailed { step, source }
}

/// Byte capacity for the decoder's static-tensor arena context. Like the
/// graph context above, this is a `no_alloc` metadata pool: `start_static_tensor_arena`
/// only needs room for the `ggml_tensor` struct + name of each tensor created
/// in it (one shared zero-bias vector, plus a cross-K/V and self-K/V pair per
/// decoder layer); the real cross-KV/self-KV bytes are allocated afterwards
/// into their own backend buffer sized from the tensors' actual shapes
/// (`ggml_backend_alloc_ctx_tensors`), independent of this context's size.
/// Previously hardcoded to a flat 256 MiB regardless of layer count.
fn firered_decoder_arena_context_bytes(decoder_n_layers: usize) -> usize {
    let tensor_count = FIRERED_DECODER_ARENA_FIXED_TENSORS
        .saturating_add(FIRERED_DECODER_ARENA_TENSORS_PER_LAYER.saturating_mul(decoder_n_layers));
    GgmlCpuGraphConfig::metadata_context_bytes(tensor_count)
}

#[derive(Clone, Copy)]
struct FireRedDecoderCrossCacheLayer {
    key: GgmlStaticTensor,
    value: GgmlStaticTensor,
}

#[derive(Clone, Copy)]
struct FireRedDecoderSelfKvLayer {
    key: GgmlStaticTensor,
    value: GgmlStaticTensor,
}

pub(crate) struct FireRedDecoderGraphRuntime {
    // The reusable graph borrows the runner, KV arena and weight context.
    reuse: Option<Seq2SeqReusableDecodeGraph>,
    attention: Option<FireRedDecoderArenaState>,
    runner: GgmlCpuGraphRunner,
    _loaded: GgmlLoadedWeightContext,
    weights: FireRedDecoderWeights,
    metadata: FireRedAedExecutionMetadata,
    graph_context_bytes: usize,
    decoder_state: Seq2SeqDecoderState,
    output_mode: DeviceGreedyStepOutputMode,
    reuse_mode: GgmlDecodeReuseMode,
    last_step_compute_evidence: Option<GgmlSelectionEvidenceRef>,
}

struct FireRedDecoderArenaState {
    arena: GgmlStaticTensorArena,
    zero_bias: GgmlStaticTensor,
    cross_layers: Vec<FireRedDecoderCrossCacheLayer>,
    self_kv_layers: Vec<FireRedDecoderSelfKvLayer>,
}

fn build_firered_decoder_arena_state(
    runner: &GgmlCpuGraphRunner,
    metadata: &FireRedAedExecutionMetadata,
    self_kv_capacity_positions: usize,
    cross_capacity_frames: usize,
    reuse_mode: GgmlDecodeReuseMode,
) -> Result<FireRedDecoderArenaState, FireRedDecoderError> {
    let arena = runner
        .start_static_tensor_arena(firered_decoder_arena_context_bytes(
            metadata.decoder_n_layers,
        ))
        .map_err(|source| map_err("static_tensor_arena", source))?;
    let zero_bias = arena
        .new_tensor_1d_f32(metadata.d_model, "firered_dec_zero_bias")
        .map_err(|source| map_err("zero_bias_alloc", source))?;
    let mut cross_layers = Vec::with_capacity(metadata.decoder_n_layers);
    let mut self_kv_layers = Vec::with_capacity(metadata.decoder_n_layers);
    for _ in 0..metadata.decoder_n_layers {
        cross_layers.push(FireRedDecoderCrossCacheLayer {
            key: arena
                .new_tensor_2d_f32(
                    metadata.d_model,
                    cross_capacity_frames,
                    "firered_dec_cross_k",
                )
                .map_err(|source| map_err("cross_k_alloc", source))?,
            value: arena
                .new_tensor_2d_f32(
                    metadata.d_model,
                    cross_capacity_frames,
                    "firered_dec_cross_v",
                )
                .map_err(|source| map_err("cross_v_alloc", source))?,
        });
        self_kv_layers.push(FireRedDecoderSelfKvLayer {
            key: arena
                .new_tensor_3d_f16(
                    metadata.head_dim,
                    self_kv_capacity_positions,
                    metadata.n_heads,
                    "firered_dec_self_k",
                )
                .map_err(|source| map_err("self_k_alloc", source))?,
            value: arena
                .new_tensor_3d_f16(
                    metadata.head_dim,
                    self_kv_capacity_positions,
                    metadata.n_heads,
                    "firered_dec_self_v",
                )
                .map_err(|source| map_err("self_v_alloc", source))?,
        });
    }
    let mut arena = arena;
    arena
        .zero_tensor_bytes(zero_bias, "firered_dec_zero_bias")
        .map_err(|source| map_err("zero_bias_upload", source))?;

    // Zero-fill the persistent self-KV tensors so the fixed-span reusable
    // decode graph's masked (not-yet-written) rows never feed uninitialized
    // f16 bit patterns (potentially NaN) into flash attention: the kernel
    // skips fully `-inf`-masked KV blocks, but the partially masked boundary
    // block is still computed lane-by-lane, and `NaN + (-inf)` poisons the
    // softmax. Same convention as `allocate_zeroed_llm_resident_kv_arena`
    // (the all-zero f16 bit pattern is 0.0).
    //
    // Gated to the immutable planner reuse mode. The rebuild-per-step path
    // views only written rows, so FreshGraph never reads an unwritten row and
    // the fill is waste -- worse than waste, because touching every byte of
    // the full planner-reserved cache commits all of its pages up front.
    if reusable_decode_graph_supported(reuse_mode) {
        for layer in &self_kv_layers {
            arena
                .zero_tensor_bytes(layer.key, "firered_dec_self_k")
                .map_err(|source| map_err("self_k_zero_fill", source))?;
            arena
                .zero_tensor_bytes(layer.value, "firered_dec_self_v")
                .map_err(|source| map_err("self_v_zero_fill", source))?;
        }
    }

    Ok(FireRedDecoderArenaState {
        arena,
        zero_bias,
        cross_layers,
        self_kv_layers,
    })
}

struct StepGraph<'a> {
    token: GgmlCpuTensor<'a>,
    position: GgmlCpuTensor<'a>,
    mask: Option<GgmlCpuTensor<'a>>,
    logits: GgmlCpuTensor<'a>,
    top1: Option<GgmlCpuTensor<'a>>,
}

impl FireRedDecoderGraphRuntime {
    pub(super) fn system_memory_quote(
        metadata: FireRedAedExecutionMetadata,
        id: &str,
    ) -> Result<crate::models::system_memory_owner::SystemMemoryAllocationQuote, String> {
        let retained = Self::quoted_retained_system_memory_bytes(metadata)?;
        crate::models::system_memory_owner::SystemMemoryAllocationQuote::new(
            format!("firered-aed-decoder-runtime:{id}"),
            retained,
            retained,
        )
        .map_err(|e| e.to_string())
    }

    fn quoted_retained_system_memory_bytes(
        metadata: FireRedAedExecutionMetadata,
    ) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add(
            FireRedDecoderWeights::quoted_retained_system_memory_bytes(metadata.decoder_n_layers)?,
            "firered-aed decoder weight handles",
        )?;
        bytes.add(
            quoted_vec_capacity_bytes::<FireRedDecoderCrossCacheLayer>(
                metadata.decoder_n_layers,
                "firered-aed cross-KV handles",
            )?,
            "firered-aed cross-KV handles",
        )?;
        bytes.add(
            quoted_vec_capacity_bytes::<FireRedDecoderSelfKvLayer>(
                metadata.decoder_n_layers,
                "firered-aed self-KV handles",
            )?,
            "firered-aed self-KV handles",
        )?;
        Ok(bytes.finish())
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add(
            self.weights.retained_system_memory_bytes()?,
            "firered-aed decoder weight handles",
        )?;
        let arena = self.attention.as_ref().expect("allocated decoder arena");
        bytes.add_vec(&arena.cross_layers, "firered-aed cross-KV handles")?;
        bytes.add_vec(&arena.self_kv_layers, "firered-aed self-KV handles")?;
        Ok(bytes.finish())
    }

    pub(super) fn new(
        preflight: &GgufRuntimeSourcePreflight,
        metadata: FireRedAedExecutionMetadata,
        state: Seq2SeqDecoderState,
        config: GgmlCpuGraphConfig,
        output_mode: DeviceGreedyStepOutputMode,
        reuse_mode: GgmlDecodeReuseMode,
    ) -> Result<Self, FireRedDecoderError> {
        validate_state(metadata, state)?;
        let runner =
            GgmlCpuGraphRunner::new(config).map_err(|source| map_err("runner_init", source))?;
        let loaded = runner
            .load_gguf_weight_context_from_preflight(preflight)
            .map_err(|source| map_err("load_gguf_weight_context", source))?;
        let weights = FireRedDecoderWeights::load(&loaded, metadata.decoder_n_layers)?;
        let attention = build_firered_decoder_arena_state(
            &runner,
            &metadata,
            state.self_attention.resident_positions,
            state.cross_attention.resident_positions,
            reuse_mode,
        )?;
        Ok(Self {
            reuse: None,
            attention: Some(attention),
            runner,
            _loaded: loaded,
            weights,
            metadata,
            graph_context_bytes: config.context_bytes,
            decoder_state: state,
            output_mode,
            reuse_mode,
            last_step_compute_evidence: None,
        })
    }

    pub(super) fn release_transient_compute_memory(&mut self) -> Result<(), FireRedDecoderError> {
        self.reuse = None;
        self.runner
            .release_request_compute_residency()
            .map_err(|error| map_err("release_request_compute_residency", error))
    }

    fn project_cross_attention(
        &mut self,
        encoder_rows: &[f32],
        frame_count: usize,
    ) -> Result<(), FireRedDecoderError> {
        let d_model = self.metadata.d_model;
        let expected = frame_count
            .checked_mul(d_model)
            .ok_or(FireRedDecoderError::ShapeOverflow)?;
        if encoder_rows.len() != expected {
            return Err(FireRedDecoderError::InvalidInput {
                reason: format!(
                    "encoder rows length mismatch: got {}, expected {expected}",
                    encoder_rows.len()
                ),
            });
        }
        let attention = self.attention.as_ref().expect("allocated decoder arena");

        let mut graph = self.runner.start_graph();
        let encoder_tensor = graph
            .new_tensor_2d_f32(d_model, frame_count, "firered_dec_encoder_rows")
            .map_err(|source| map_err("encoder_rows_alloc", source))?;
        graph
            .set_input(encoder_tensor)
            .map_err(|source| map_err("encoder_rows_input", source))?;

        let zero_bias_tensor = attention.arena.graph_tensor(attention.zero_bias);
        // Write only the live cross-KV prefix. The decode graph likewise
        // reads only this request's logical frame count.
        let cross_row_stride = d_model
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(FireRedDecoderError::ShapeOverflow)?;
        let mut last_value_rows = None;
        for (layer, cross) in self.weights.layers.iter().zip(&attention.cross_layers) {
            let key_rows = apply_linear_with_bias(
                &mut graph,
                encoder_tensor,
                layer.cross_attn_k_weight.as_graph_tensor(),
                zero_bias_tensor,
                "cross_cache_k",
            )?;
            let key_target_full = attention.arena.graph_tensor(cross.key);
            let key_target = graph
                .view_2d(key_target_full, d_model, frame_count, cross_row_stride, 0)
                .map_err(|source| map_err("cross_cache_k_view", source))?;
            let write_key = graph
                .cpy(key_rows, key_target)
                .map_err(|source| map_err("cross_cache_k_write", source))?;
            graph
                .add_kv_write_root(write_key)
                .map_err(|source| map_err("cross_cache_k_root", source))?;

            let value_rows = apply_linear_with_bias(
                &mut graph,
                encoder_tensor,
                layer.cross_attn_v_weight.as_graph_tensor(),
                layer.cross_attn_v_bias.as_graph_tensor(),
                "cross_cache_v",
            )?;
            let value_target_full = attention.arena.graph_tensor(cross.value);
            let value_target = graph
                .view_2d(value_target_full, d_model, frame_count, cross_row_stride, 0)
                .map_err(|source| map_err("cross_cache_v_view", source))?;
            let write_value = graph
                .cpy(value_rows, value_target)
                .map_err(|source| map_err("cross_cache_v_write", source))?;
            graph
                .add_kv_write_root(write_value)
                .map_err(|source| map_err("cross_cache_v_root", source))?;
            last_value_rows = Some(value_rows);
        }
        let output_root = last_value_rows.ok_or(FireRedDecoderError::InvalidInput {
            reason: "decoder must have at least one layer".to_string(),
        })?;
        graph
            .set_output(output_root)
            .map_err(|source| map_err("cross_cache_set_output", source))?;
        // Allocate the cross-KV precompute graph (side-effect cpy writes plus the
        // output root) through the scheduler's gallocr for liveness-based buffer
        // reuse before uploading the encoder rows -- same ordering as the encoder
        // forward and the sibling cohere/moonshine decoders.
        graph
            .prepare_outputs_for_upload(&[output_root])
            .map_err(|source| map_err("cross_cache_prepare_outputs", source))?;
        graph
            .set_f32_slice(encoder_tensor, encoder_rows, "firered_dec_encoder_rows")
            .map_err(|source| map_err("encoder_rows_upload", source))?;
        let expected_len = frame_count
            .checked_mul(d_model)
            .ok_or(FireRedDecoderError::ShapeOverflow)?;
        graph
            .compute_output_f32(output_root, expected_len)
            .map_err(|error| FireRedDecoderError::GraphExecutionFailed {
                reason: error.to_string(),
            })?;
        Ok(())
    }
}

fn validate_state(
    metadata: FireRedAedExecutionMetadata,
    state: Seq2SeqDecoderState,
) -> Result<(), FireRedDecoderError> {
    use crate::capacity::topology::StateKind;
    state
        .self_attention
        .validate_runtime_ceiling(StateKind::SelfAttentionKv, metadata.decoder_pe_len)
        .and_then(|()| {
            state.cross_attention.validate_runtime_ceiling(
                StateKind::CrossAttentionKv,
                metadata.encoder_max_frames(),
            )
        })
        .map_err(|error| invalid(error.to_string()))
}

fn invalid(reason: impl Into<String>) -> FireRedDecoderError {
    FireRedDecoderError::InvalidInput {
        reason: reason.into(),
    }
}

impl FireRedDecoderGraphRuntime {
    fn prepare(
        &mut self,
        audio: &FireRedEncoderOutput,
        state: Seq2SeqDecoderState,
    ) -> Result<(), FireRedDecoderError> {
        validate_state(self.metadata, state)?;
        state
            .cross_attention
            .validate_exact_shape(
                crate::capacity::topology::StateKind::CrossAttentionKv,
                audio.frame_count,
            )
            .map_err(|e| invalid(e.to_string()))?;
        self.reuse = None;
        self.last_step_compute_evidence = None;
        if state.resident_capacity() != self.decoder_state.resident_capacity() {
            self.attention = None;
            self.attention = Some(build_firered_decoder_arena_state(
                &self.runner,
                &self.metadata,
                state.self_attention.resident_positions,
                state.cross_attention.resident_positions,
                self.reuse_mode,
            )?);
        }
        self.decoder_state = state;
        self.project_cross_attention(&audio.rows, audio.frame_count)
    }
}

impl Seq2SeqDecoder for FireRedDecoderGraphRuntime {
    type Error = FireRedDecoderError;

    fn append(
        &mut self,
        tokens: &[u32],
        past: usize,
        _step_index: usize,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Self::Error> {
        let [token] = tokens else {
            return Err(invalid("FireRed requires one BOS or generated token"));
        };
        let token = i32::try_from(*token).map_err(|_| invalid("token does not fit i32"))?;
        let position = i32::try_from(past).map_err(|_| FireRedDecoderError::ShapeOverflow)?;
        let span = self.decoder_state.self_attention.logical_positions;
        if past >= span {
            return Err(invalid("decoder position exceeds the planned context"));
        }
        let attention = self.attention.as_ref().expect("allocated decoder arena");
        // Keep the previously qualified growing-prefix BOS step. Subsequent
        // steps bind either the expanding prefix or the fixed masked span.
        if past != 0 && reusable_decode_graph_supported(self.reuse_mode) {
            if self.reuse.is_none() {
                let mut session = self
                    .runner
                    .start_persistent_graph_session(self.graph_context_bytes)
                    .map_err(|source| map_err("reuse_session", source))?;
                let step = build_step(
                    session.builder(),
                    self.metadata,
                    &self.weights,
                    attention,
                    self.decoder_state,
                    None,
                    self.output_mode,
                )?;
                self.reuse = Some(
                    Seq2SeqReusableDecodeGraph::new_with_borrowed_kv_arena_and_optional_top1(
                        session,
                        span,
                        1,
                        step.token,
                        step.position,
                        step.position,
                        step.mask.expect("fixed graph uses a mask"),
                        step.logits,
                        step.top1,
                    ),
                );
            }
            let reuse = self.reuse.as_mut().expect("reusable decoder step");
            let step = StepGraph {
                token: reuse.token_id,
                position: reuse.position,
                mask: Some(reuse.attention_mask),
                logits: reuse.logits,
                top1: reuse.top1,
            };
            return compute_step(
                reuse.builder(),
                step,
                token,
                position,
                span,
                self.metadata.vocab_size,
                &mut self.last_step_compute_evidence,
            );
        }
        let mut graph = self.runner.start_graph();
        let step = build_step(
            &mut graph,
            self.metadata,
            &self.weights,
            attention,
            self.decoder_state,
            Some(past),
            self.output_mode,
        )?;
        compute_step(
            &mut graph,
            step,
            token,
            position,
            span,
            self.metadata.vocab_size,
            &mut self.last_step_compute_evidence,
        )
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.last_step_compute_evidence.take()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_step<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    metadata: FireRedAedExecutionMetadata,
    weights: &FireRedDecoderWeights,
    attention: &FireRedDecoderArenaState,
    state: Seq2SeqDecoderState,
    growing_past: Option<usize>,
    output_mode: DeviceGreedyStepOutputMode,
) -> Result<StepGraph<'a>, FireRedDecoderError> {
    let token = graph
        .new_tensor_1d_i32(1, "firered_dec_tokens")
        .map_err(|source| map_err("tokens_alloc", source))?;
    let position = graph
        .new_tensor_1d_i32(1, "firered_dec_positions")
        .map_err(|source| map_err("positions_alloc", source))?;
    let visible = growing_past
        .map(|past| past + 1)
        .unwrap_or(state.self_attention.logical_positions);
    let mask = growing_past
        .is_none()
        .then(|| graph.new_tensor_3d_f16(visible, 1, 1, "firered_dec_self_mask"))
        .transpose()
        .map_err(|source| map_err("self_mask_alloc", source))?;
    for input in [Some(token), Some(position), mask].into_iter().flatten() {
        graph
            .set_input(input)
            .map_err(|source| map_err("decoder_input", source))?;
    }
    let d_model = metadata.d_model;
    let embedded = graph
        .get_rows(weights.token_embedding.as_graph_tensor(), token)
        .map_err(|source| map_err("embed_get_rows", source))?;
    let embedded = graph
        .scale(embedded, (d_model as f32).sqrt())
        .map_err(|source| map_err("embed_xscale", source))?;
    let position_state = graph
        .get_rows(weights.positional_encoding.as_graph_tensor(), position)
        .map_err(|source| map_err("position_get_rows", source))?;
    let mut hidden = graph
        .add(embedded, position_state)
        .map_err(|source| map_err("embed_add_pos", source))?;
    let zero_bias = attention.arena.graph_tensor(attention.zero_bias);
    let config = Seq2SeqLayerConfig {
        hidden: d_model,
        attention_heads: metadata.n_heads,
        head_dim: metadata.head_dim,
        token_count: 1,
        n_seq: 1,
        total_token_count: visible,
        position_offset: growing_past.unwrap_or(0),
        layer_norm_epsilon: FIRERED_DECODER_LAYER_NORM_EPSILON,
        ffn_activation: FeedForwardActivation::Gelu,
        self_kv_max_positions: state.self_attention.resident_positions,
        cross_frame_count: state.cross_attention.logical_positions,
        cross_kv_max_positions: state.cross_attention.resident_positions,
        cross_hidden_size: d_model,
    };
    for (layer, (cross, self_kv)) in weights
        .layers
        .iter()
        .zip(attention.cross_layers.iter().zip(&attention.self_kv_layers))
    {
        let self_kv = SelfKvHandle {
            key: attention.arena.graph_tensor(self_kv.key),
            value: attention.arena.graph_tensor(self_kv.value),
            row_indices: mask.map(|_| position),
            attention_mask: mask,
        };
        let cross_kv = CrossKvHandle {
            key: attention.arena.graph_tensor(cross.key),
            value: attention.arena.graph_tensor(cross.value),
        };
        hidden = seq2seq_layer(
            graph,
            hidden,
            config,
            decoder_layer_weights(layer, zero_bias),
            self_kv,
            cross_kv,
            map_err,
        )?
        .output;
    }
    hidden = apply_affine_layer_norm(
        graph,
        hidden,
        FIRERED_DECODER_LAYER_NORM_EPSILON,
        weights.out_norm_weight.as_graph_tensor(),
        weights.out_norm_bias.as_graph_tensor(),
        AffineLayerNormSteps {
            norm: "decoder_out_norm",
            scale: "decoder_out_norm",
            bias: "decoder_out_norm",
        },
        map_err,
    )?;
    // The output projection consumes one contiguous column, as in the original final-token view.
    let last = graph
        .view_2d(hidden, d_model, 1, d_model * size_of::<f32>(), 0)
        .map_err(|source| map_err("last_token_view", source))?;
    let logits = graph
        .mul_mat(weights.out_proj_weight.as_graph_tensor(), last)
        .map_err(|source| map_err("output_proj", source))?;
    let top1 = (output_mode == DeviceGreedyStepOutputMode::DeviceTop1)
        .then(|| graph.top1_argmax_first_max(logits))
        .transpose()
        .map_err(|source| map_err("output_top1", source))?;
    let output = top1.unwrap_or(logits);
    graph
        .set_output(output)
        .map_err(|source| map_err("set_output", source))?;
    graph
        .prepare_outputs_for_upload(&[output])
        .map_err(|source| map_err("prepare_outputs", source))?;
    Ok(StepGraph {
        token,
        position,
        mask,
        logits,
        top1,
    })
}

fn compute_step<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    step: StepGraph<'a>,
    token: i32,
    position: i32,
    span: usize,
    vocab_size: usize,
    evidence: &mut Option<GgmlSelectionEvidenceRef>,
) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, FireRedDecoderError> {
    graph
        .set_i32_slice(step.token, &[token], "firered_dec_tokens")
        .map_err(|source| map_err("tokens_upload", source))?;
    graph
        .set_i32_slice(step.position, &[position], "firered_dec_positions")
        .map_err(|source| map_err("positions_upload", source))?;
    if let Some(mask) = step.mask {
        let bits = build_fixed_kv_attention_mask_bits(span, position as usize + 1)
            .map_err(|source| map_err("self_mask_bits", source))?;
        graph
            .set_f16_bits_slice(mask, &bits, "firered_dec_self_mask")
            .map_err(|source| map_err("self_mask_upload", source))?;
    }
    let failure = |error: GgmlCpuGraphError| FireRedDecoderError::GraphExecutionFailed {
        reason: error.to_string(),
    };
    if let Some(top1) = step.top1 {
        let (tokens, observed) = graph
            .compute_output_i32_with_evidence(top1, 1)
            .map_err(failure)?
            .into_parts();
        *evidence = observed;
        let token = *tokens
            .first()
            .ok_or_else(|| invalid("device top-1 returned no token id"))?;
        let picked = device_top1_token_id(token, vocab_size).map_err(|e| invalid(e.to_string()))?;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits: Vec::new(),
            greedy_token_hint: Some(picked),
        })
    } else {
        let (logits, observed) = graph
            .compute_output_f32_with_evidence(step.logits, vocab_size)
            .map_err(failure)?
            .into_parts();
        *evidence = observed;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits,
            greedy_token_hint: None,
        })
    }
}

fn decoder_layer_weights<'a>(
    layer: &FireRedDecoderLayerWeights,
    zero_bias: GgmlCpuTensor<'a>,
) -> Seq2SeqLayerWeights<'a> {
    Seq2SeqLayerWeights {
        self_attn_norm_weight: layer.self_attn_norm_weight.as_graph_tensor(),
        self_attn_norm_bias: layer.self_attn_norm_bias.as_graph_tensor(),
        self_attn_q_weight: layer.self_attn_q_weight.as_graph_tensor(),
        self_attn_q_bias: layer.self_attn_q_bias.as_graph_tensor(),
        self_attn_k_weight: layer.self_attn_k_weight.as_graph_tensor(),
        self_attn_k_bias: zero_bias,
        self_attn_v_weight: layer.self_attn_v_weight.as_graph_tensor(),
        self_attn_v_bias: layer.self_attn_v_bias.as_graph_tensor(),
        self_attn_o_weight: layer.self_attn_out_weight.as_graph_tensor(),
        self_attn_o_bias: layer.self_attn_out_bias.as_graph_tensor(),
        cross_attn_norm_weight: layer.cross_attn_norm_weight.as_graph_tensor(),
        cross_attn_norm_bias: layer.cross_attn_norm_bias.as_graph_tensor(),
        cross_attn_q_weight: layer.cross_attn_q_weight.as_graph_tensor(),
        cross_attn_q_bias: layer.cross_attn_q_bias.as_graph_tensor(),
        cross_attn_o_weight: layer.cross_attn_out_weight.as_graph_tensor(),
        cross_attn_o_bias: layer.cross_attn_out_bias.as_graph_tensor(),
        ffn_norm_weight: layer.ffn_norm_weight.as_graph_tensor(),
        ffn_norm_bias: layer.ffn_norm_bias.as_graph_tensor(),
        ffn_up_weight: layer.ffn_up_weight.as_graph_tensor(),
        ffn_up_bias: layer.ffn_up_bias.as_graph_tensor(),
        ffn_down_weight: layer.ffn_down_weight.as_graph_tensor(),
        ffn_down_bias: layer.ffn_down_bias.as_graph_tensor(),
    }
}

fn quoted_vec_capacity_bytes<T>(elements: usize, label: &str) -> Result<u64, String> {
    let bytes = elements
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| format!("{label} quote overflowed"))?;
    u64::try_from(bytes).map_err(|_| format!("{label} quote does not fit u64"))
}

fn apply_linear_with_bias<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    weight: GgmlCpuTensor<'a>,
    bias: GgmlCpuTensor<'a>,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, FireRedDecoderError> {
    let projected = graph
        .mul_mat(weight, input)
        .map_err(|source| map_err(step, source))?;
    graph
        .add(projected, bias)
        .map_err(|source| map_err(step, source))
}

#[derive(Debug, Clone)]
pub(crate) struct FireRedAedGreedyDecodeOutput {
    pub text: String,
    /// How the shared driver ended this decode, carried to the executor so a
    /// cut-short transcript is not returned as a complete one.
    pub stop_reason: Seq2SeqGreedyDecodeStopReason,
}

/// Decode one utterance through the shared driver using a single BOS token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_firered_aed_decoder_greedy_with_runtime(
    runtime: &mut FireRedDecoderGraphRuntime,
    metadata: FireRedAedExecutionMetadata,
    audio: &FireRedEncoderOutput,
    state: Seq2SeqDecoderState,
    decode_text: impl Fn(&[u32]) -> Result<String, String>,
    control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
) -> Result<FireRedAedGreedyDecodeOutput, FireRedDecoderError> {
    let decode_budget =
        super::decode_budget::firered_aed_decode_budget(audio.frame_count, metadata.decoder_pe_len)
            .map_err(|error| FireRedDecoderError::InvalidInput {
                reason: error.to_string(),
            })?;
    state
        .self_attention
        .validate_exact_shape(
            crate::capacity::topology::StateKind::SelfAttentionKv,
            decode_budget.self_kv_positions,
        )
        .map_err(|error| FireRedDecoderError::InvalidInput {
            reason: error.to_string(),
        })?;
    let mut session =
        Seq2SeqDecodeSession::start(runtime, |decoder| decoder.prepare(audio, state))?;
    let max_generated_tokens = decode_budget.max_generated_tokens;
    let config = BuiltinSeq2SeqDecodePolicyConfigInput {
        initial_prompt_tokens: vec![metadata.sos_token_id],
        eot_token_id: metadata.eos_token_id,
        vocab_size: metadata.vocab_size,
        max_generated_tokens,
    };
    let decode_text_token_ids = |token_ids: &[u32]| {
        decode_text(token_ids)
            .map_err(|reason| Seq2SeqGreedyDecodeError::TokenizerDecodeFailed { reason })
    };
    let decode = run_builtin_seq2seq_decode_policy(
        crate::arch::FIRERED_AED_DECODE_POLICY_ID,
        &config,
        // firered has no special tokens and no phrase bias (supports_phrase_bias
        // is false), so the unit token source with `phrase_bias: None` never
        // needs to encode anything.
        &(),
        None,
        &mut session,
        &decode_text_token_ids,
        control,
        decode_work_progress,
        unstable_decode_text,
    )
    .map_err(|error| FireRedDecoderError::InvalidInput {
        reason: error.to_string(),
    })?;
    Ok(FireRedAedGreedyDecodeOutput {
        text: decode.text,
        stop_reason: decode.stop_reason,
    })
}
