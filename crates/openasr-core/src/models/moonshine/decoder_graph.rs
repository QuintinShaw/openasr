use std::sync::Arc;

use thiserror::Error;

use crate::PhraseBiasConfig;
use crate::ggml_runtime::{
    GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlCpuTensor,
    GgmlDecodeReuseMode, GgmlLoadedTensor, GgmlLoadedWeightContext, GgmlRopeExtParams,
    GgmlSelectionEvidenceRef, GgmlStaticTensor, GgmlStaticTensorArena, GgufRuntimeSourcePreflight,
};
use crate::models::decode_policy_component_registry::{
    BuiltinDecodePolicySeq2SeqTextPostprocessKind, BuiltinSeq2SeqDecodePolicyConfigInput,
    BuiltinSeq2SeqDecodePolicyTokenSource, run_builtin_seq2seq_decode_policy,
};
use crate::models::device_greedy_token::{DeviceGreedyStepOutputMode, device_top1_token_id};
use crate::models::seq2seq_decoder_state::Seq2SeqDecoderState;
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeStopReason,
};
use crate::models::seq2seq_word_timestamps::seq2seq_word_timestamps_from_generated_tokens;
use crate::nn::decoder::seq2seq_session::{Seq2SeqDecodeSession, Seq2SeqDecoder};
use crate::nn::decoder::{
    LlmResidentKvArena, Seq2SeqReusableDecodeGraph, allocate_zeroed_llm_resident_kv_arena,
    build_fixed_kv_attention_mask_bits, reusable_decode_graph_supported,
};
use crate::{Segment, Transcription};

use super::encoder_graph::MoonshineEncoderOutput;
use super::runtime_contract::MoonshineExecutionMetadata;
use super::tokenizer::MoonshineTokenizer;
use super::weights::{MoonshineDecoderLayerWeights, MoonshineDecoderWeights, MoonshineWeight};

const MOONSHINE_LAYER_NORM_EPSILON: f32 = 1.0e-5;
/// Floor for the decoder's `no_alloc` metadata context node/tensor budget:
/// covers the per-step decode cgraph, the weight+cross-KV arena, and the
/// resident self-KV arena (all metadata-only -- see
/// `GgmlStaticTensorArena`/`allocate_zeroed_llm_resident_kv_arena`: real
/// tensor bytes land in a backend buffer sized from actual shapes,
/// independent of this context's size). Mirrors the encoder's proven
/// Same bound as the encoder: prefill, cross-KV warmup, and incremental
/// decode all fit in 4096 nodes. Matching the persistent session capacity
/// means `start_graph` cannot leave a 6.4 MiB PeakWorkingSet watermark.
const MOONSHINE_DECODER_GRAPH_SIZE_FLOOR: usize = 4_096;
/// Incremental reusable decode cgraph only. Keep this identical to the runner
/// floor so parking the idle runner does not allocate a second host context.
const MOONSHINE_DECODER_REUSE_GRAPH_NODES: usize = 4_096;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MoonshineDecodeOutput {
    pub transcription: Transcription,
    /// How the shared driver ended this decode, carried to the executor so a
    /// cut-short transcript is not returned as a complete one.
    pub stop_reason: Seq2SeqGreedyDecodeStopReason,
}

#[derive(Debug, Error)]
pub(crate) enum MoonshineDecoderGraphError {
    #[error("moonshine decoder graph input is invalid: {reason}")]
    InvalidInput { reason: String },
    #[error("moonshine decoder graph construction failed at '{step}': {source}")]
    GraphBuildFailed {
        step: &'static str,
        #[source]
        source: GgmlCpuGraphError,
    },
    #[error("moonshine decoder graph execution failed: {reason}")]
    GraphExecutionFailed { reason: String },
    #[error("moonshine decoder graph shape overflowed")]
    ShapeOverflow,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moonshine_decoder_short_form_with_runtime(
    runtime: &mut MoonshineDecoderGraphRuntime,
    tokenizer: &MoonshineTokenizer,
    metadata: MoonshineExecutionMetadata,
    encoder_output: &MoonshineEncoderOutput,
    state: Seq2SeqDecoderState,
    phrase_bias: Option<&PhraseBiasConfig>,
    word_timestamps: bool,
    audio_duration_seconds: f32,
    control: &Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
) -> Result<MoonshineDecodeOutput, MoonshineDecoderGraphError> {
    let prompt_tokens = vec![metadata.bos_token_id];
    let max_generated_tokens = metadata
        .decoder_max_context
        .saturating_sub(prompt_tokens.len())
        .max(1);
    let required_self_positions =
        crate::capacity::topology::causal_prefix_positions_with_context_cap(
            super::capacity::SELF_KV_STATE_ID,
            prompt_tokens.len(),
            max_generated_tokens,
            metadata.decoder_max_context,
        )
        .map_err(|error| MoonshineDecoderGraphError::InvalidInput {
            reason: format!("moonshine decode schedule is invalid: {error}"),
        })?;
    if required_self_positions != state.self_attention.logical_positions {
        return Err(MoonshineDecoderGraphError::InvalidInput {
            reason: format!(
                "moonshine planned self-KV span {} does not match greedy schedule requirement {}",
                state.self_attention.logical_positions, required_self_positions
            ),
        });
    }
    let mut step_executor =
        Seq2SeqDecodeSession::start(runtime, |decoder| decoder.prepare(encoder_output, state))?;
    let config = BuiltinSeq2SeqDecodePolicyConfigInput {
        initial_prompt_tokens: prompt_tokens,
        eot_token_id: metadata.eos_token_id,
        vocab_size: metadata.vocab_size,
        max_generated_tokens,
    };
    let decode_text_token_ids = |token_ids: &[u32]| {
        tokenizer.decode_text_token_ids(token_ids).map_err(|error| {
            Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                reason: error.to_string(),
            }
        })
    };
    let decode = run_builtin_seq2seq_decode_policy(
        crate::MOONSHINE_DECODE_POLICY_ID,
        &config,
        tokenizer,
        phrase_bias,
        &mut step_executor,
        &decode_text_token_ids,
        control,
        decode_work_progress,
        unstable_decode_text,
    )
    .map_err(|error| MoonshineDecoderGraphError::InvalidInput {
        reason: error.to_string(),
    })?;

    let text = decode.text.trim().to_string();
    let words = if word_timestamps {
        seq2seq_word_timestamps_from_generated_tokens(
            &decode.generated_tokens,
            &decode.generated_probabilities,
            0.0,
            audio_duration_seconds,
            BuiltinDecodePolicySeq2SeqTextPostprocessKind::Identity,
            &decode_text_token_ids,
        )
        .map_err(|error| MoonshineDecoderGraphError::InvalidInput {
            reason: error.to_string(),
        })?
    } else {
        Vec::new()
    };
    let segments = Segment::from_timed_words(&text, audio_duration_seconds.max(0.0), words);

    Ok(MoonshineDecodeOutput {
        transcription: Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text,
            segments,
            longform: None,
            language: None,
            ..Default::default()
        },
        stop_reason: decode.stop_reason,
    })
}

/// moonshine has no whisper-style special control tokens (no stop tokens beyond
/// `<eos>`, no suppression list), so the decode-policy token source is the empty
/// default over the tokenizer, which supplies phrase-bias encoding via the
/// [`PhraseBiasTokenEncoder`] supertrait it already implements.
impl BuiltinSeq2SeqDecodePolicyTokenSource for MoonshineTokenizer {}

struct MoonshineDecoderLayerRuntime {
    attn_norm: GgmlStaticTensor,
    attn_q: GgmlLoadedTensor,
    attn_k: GgmlLoadedTensor,
    attn_v: GgmlLoadedTensor,
    attn_o: GgmlLoadedTensor,
    cross_norm: GgmlStaticTensor,
    cross_q: GgmlLoadedTensor,
    cross_k: GgmlLoadedTensor,
    cross_v: GgmlLoadedTensor,
    cross_o: GgmlLoadedTensor,
    ffn_norm: GgmlStaticTensor,
    ffn_up: GgmlLoadedTensor,
    ffn_up_bias: GgmlStaticTensor,
    ffn_down: GgmlLoadedTensor,
    ffn_down_bias: GgmlStaticTensor,
}
#[derive(Clone, Copy)]
enum TiedEmbedding {
    Loaded(GgmlLoadedTensor),
    Arena(GgmlStaticTensor),
}

impl TiedEmbedding {
    fn as_graph_tensor<'a>(self) -> GgmlCpuTensor<'a> {
        match self {
            Self::Loaded(tensor) => tensor.as_graph_tensor(),
            Self::Arena(tensor) => tensor.as_graph_tensor(),
        }
    }
}

/// Reusable backend storage, not a host mirror. Each request writes a fresh
/// cross projection and starts self-attention at position zero.
struct MoonshineAttention {
    cross: GgmlStaticTensorArena,
    self_kv: LlmResidentKvArena,
    state: Seq2SeqDecoderState,
}

pub(crate) struct MoonshineDecoderGraphRuntime {
    metadata: MoonshineExecutionMetadata,
    // The graph borrows weights, the runner and both KV arenas.
    reuse: Option<Seq2SeqReusableDecodeGraph>,
    attention: Option<MoonshineAttention>,
    _loaded_weights: GgmlLoadedWeightContext,
    runner: GgmlCpuGraphRunner,
    arena: GgmlStaticTensorArena,
    embedding: TiedEmbedding,
    out_norm: GgmlStaticTensor,
    layers: Vec<MoonshineDecoderLayerRuntime>,
    cross_layers: Vec<(GgmlStaticTensor, GgmlStaticTensor)>,
    cpu_layout: bool,
    output_mode: DeviceGreedyStepOutputMode,
    reuse_mode: GgmlDecodeReuseMode,
    last_step_compute_evidence: Option<GgmlSelectionEvidenceRef>,
}

struct StepWeights<'a> {
    metadata: MoonshineExecutionMetadata,
    embedding: TiedEmbedding,
    out_norm: GgmlStaticTensor,
    arena: &'a GgmlStaticTensorArena,
    layers: &'a [MoonshineDecoderLayerRuntime],
    cross_layers: &'a [(GgmlStaticTensor, GgmlStaticTensor)],
    cpu_layout: bool,
    output_mode: DeviceGreedyStepOutputMode,
}

struct StepGraph<'a> {
    token: GgmlCpuTensor<'a>,
    position: GgmlCpuTensor<'a>,
    mask: Option<GgmlCpuTensor<'a>>,
    logits: GgmlCpuTensor<'a>,
    top1: Option<GgmlCpuTensor<'a>>,
}

impl MoonshineDecoderGraphRuntime {
    pub(super) const LAYER_BYTES: usize = size_of::<MoonshineDecoderLayerRuntime>()
        + size_of::<(GgmlStaticTensor, GgmlStaticTensor)>();

    pub(super) fn layer_capacity(&self) -> usize {
        self.layers.capacity()
    }

    pub(super) fn set_output_mode(&mut self, mode: DeviceGreedyStepOutputMode) {
        self.output_mode = mode;
    }

    pub(super) fn new(
        decoder_weights: &MoonshineDecoderWeights,
        metadata: MoonshineExecutionMetadata,
        preflight: &GgufRuntimeSourcePreflight,
        graph_config: GgmlCpuGraphConfig,
        reuse_mode: GgmlDecodeReuseMode,
    ) -> Result<Self, MoonshineDecoderGraphError> {
        if decoder_weights.layers.len() != metadata.decoder_layers {
            return Err(MoonshineDecoderGraphError::InvalidInput {
                reason: format!(
                    "decoder layer count mismatch: weights={}, metadata={}",
                    decoder_weights.layers.len(),
                    metadata.decoder_layers
                ),
            });
        }
        let mut config = graph_config;
        config.set_graph_node_capacity(config.graph_size.max(MOONSHINE_DECODER_GRAPH_SIZE_FLOOR));
        let runner = GgmlCpuGraphRunner::new(config).map_err(build_err("runner_init"))?;
        // Bind the per-layer 2-D linears (self/cross attn + ffn) zero-copy from the
        // mmap'd pack (native q8_0 [in,out]); the loader supplies them meta-only, so
        // binding is mandatory. Only CPU consumes a mapped embedding directly.
        let loaded_weights = runner
            .load_gguf_weight_context_from_preflight(preflight)
            .map_err(build_err("load_gguf_weight_context"))?;
        let bind_linear = |weight: &MoonshineWeight| {
            weight
                .bind_linear(Some(&loaded_weights))
                .map_err(|reason| MoonshineDecoderGraphError::GraphExecutionFailed { reason })
        };
        let arena_tensor_count = decoder_weights
            .layers
            .len()
            .checked_mul(7)
            .and_then(|count| count.checked_add(2))
            .ok_or(MoonshineDecoderGraphError::ShapeOverflow)?;
        let mut arena = runner
            .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(
                arena_tensor_count,
            ))
            .map_err(build_err("static_tensor_arena"))?;

        let weight = &decoder_weights.embedding;
        let pack_embedding = super::weights::pack_f32_embedding(&preflight.tensor_index);
        let session_q8 =
            weight.values.is_empty() && super::weights::pack_q8_embedding(&preflight.tensor_index);
        let cpu_layout = !runner.backend_kind().is_gpu_class();
        let embedding = if (pack_embedding || session_q8) && cpu_layout {
            let tensor = loaded_weights
                .tensor_with_layout(
                    &weight.name,
                    if session_q8 {
                        crate::ggml_runtime::GGML_TYPE_Q8_0
                    } else {
                        crate::ggml_runtime::GGML_TYPE_F32
                    },
                    &[metadata.d_model as u64, metadata.vocab_size as u64],
                )
                .ok_or_else(|| MoonshineDecoderGraphError::GraphExecutionFailed {
                    reason: "missing or incompatible tied embedding".to_string(),
                })?;
            TiedEmbedding::Loaded(tensor)
        } else {
            TiedEmbedding::Arena(new_matrix(&arena, weight, "dec_emb")?)
        };
        let out_norm = new_vector(&arena, decoder_weights.out_norm.len(), "dec_out_norm")?;
        let mut layers = Vec::with_capacity(decoder_weights.layers.len());
        for layer in &decoder_weights.layers {
            layers.push(MoonshineDecoderLayerRuntime {
                attn_norm: new_vector(&arena, layer.attn_norm.len(), "dec_attn_norm")?,
                attn_q: bind_linear(&layer.attn_q)?,
                attn_k: bind_linear(&layer.attn_k)?,
                attn_v: bind_linear(&layer.attn_v)?,
                attn_o: bind_linear(&layer.attn_o)?,
                cross_norm: new_vector(&arena, layer.cross_norm.len(), "dec_cross_norm")?,
                cross_q: bind_linear(&layer.cross_q)?,
                cross_k: bind_linear(&layer.cross_k)?,
                cross_v: bind_linear(&layer.cross_v)?,
                cross_o: bind_linear(&layer.cross_o)?,
                ffn_norm: new_vector(&arena, layer.ffn_norm.len(), "dec_ffn_norm")?,
                ffn_up: bind_linear(&layer.ffn_up)?,
                ffn_up_bias: new_vector(&arena, layer.ffn_up_bias.len(), "dec_ffn_up_b")?,
                ffn_down: bind_linear(&layer.ffn_down)?,
                ffn_down_bias: new_vector(&arena, layer.ffn_down_bias.len(), "dec_ffn_down_b")?,
            });
        }

        if let TiedEmbedding::Arena(tensor) = embedding {
            if pack_embedding {
                // Prepared weights are shared across backends. Keep the device arena
                // but upload directly from the same verified mapping, not a host Vec.
                let reader =
                    crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(
                        preflight,
                    )
                    .map_err(|error| {
                        MoonshineDecoderGraphError::GraphExecutionFailed {
                            reason: error.to_string(),
                        }
                    })?;
                let payload =
                    reader
                        .weight_tensor_payload_by_name(&weight.name)
                        .map_err(|error| MoonshineDecoderGraphError::GraphExecutionFailed {
                            reason: error.to_string(),
                        })?;
                arena
                    .set_weight_tensor_from_payload(tensor, &payload)
                    .map_err(build_err("dec_emb"))?;
            } else {
                upload(&mut arena, tensor, weight, "dec_emb")?;
            }
        }
        upload(
            &mut arena,
            out_norm,
            &decoder_weights.out_norm,
            "dec_out_norm",
        )?;
        for (runtime, layer) in layers.iter().zip(&decoder_weights.layers) {
            upload_layer(&mut arena, runtime, layer)?;
        }

        let cross_layers = Vec::with_capacity(layers.len());
        Ok(Self {
            metadata,
            reuse: None,
            attention: None,
            _loaded_weights: loaded_weights,
            runner,
            arena,
            embedding,
            out_norm,
            layers,
            cross_layers,
            cpu_layout,
            output_mode: DeviceGreedyStepOutputMode::FullLogits,
            reuse_mode,
            last_step_compute_evidence: None,
        })
    }

    pub(crate) fn release_transient_compute_memory(
        &mut self,
    ) -> Result<(), MoonshineDecoderGraphError> {
        self.reuse = None;
        self.runner
            .release_request_compute_residency()
            .map_err(build_err("release_request_compute_residency"))
    }

    fn reserve_attention(
        &mut self,
        state: Seq2SeqDecoderState,
    ) -> Result<(), MoonshineDecoderGraphError> {
        if let Some(old) = &mut self.attention
            && old.state.resident_capacity() == state.resident_capacity()
        {
            old.state = state;
            return Ok(());
        }
        self.attention = None;
        self.cross_layers.clear();
        let mut cross = self
            .runner
            .start_state_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(
                self.layers.len() * 2,
            ))
            .map_err(build_err("cross_kv_arena"))?;
        let frames = state.cross_attention.resident_positions;
        for _ in &self.layers {
            let key = cross
                .new_tensor_2d_f32(self.metadata.d_model, frames, "dec_cross_k_cache")
                .map_err(build_err("cross_k_cache"))?;
            let value = cross
                .new_tensor_2d_f32(self.metadata.d_model, frames, "dec_cross_v_cache")
                .map_err(build_err("cross_v_cache"))?;
            self.cross_layers.push((key, value));
        }
        cross
            .allocate_backend_buffer()
            .map_err(build_err("allocate_cross_kv"))?;
        let self_kv = allocate_zeroed_llm_resident_kv_arena(
            &self.runner,
            self.layers.len(),
            self.metadata.head_dim,
            state.self_attention.resident_positions,
            self.metadata.n_heads,
            1,
            "moonshine_decoder_resident_kv",
            if self.cpu_layout {
                crate::nn::decoder::LlmKvCacheSpec {
                    resident: crate::ggml_runtime::GgmlKvElementType::F32,
                    ..crate::nn::decoder::LlmKvCacheSpec::DEFAULT
                }
            } else {
                crate::nn::decoder::LlmKvCacheSpec::DEFAULT
            },
        )
        .map_err(build_err("moonshine_resident_self_kv"))?;
        self.attention = Some(MoonshineAttention {
            cross,
            self_kv,
            state,
        });
        Ok(())
    }

    fn populate_cross_layer(
        &mut self,
        index: usize,
        audio: &MoonshineEncoderOutput,
    ) -> Result<(), MoonshineDecoderGraphError> {
        let cache = &self.attention.as_ref().expect("prepared decoder").cross;
        let (cross_k, cross_v) = self.cross_layers[index];
        let width = self.metadata.d_model;
        let frames = audio.frame_count;
        let mut graph = self.runner.start_graph();
        let enc = graph
            .new_tensor_2d_f32(width, frames, "moonshine_enc_rows")
            .map_err(build_err("enc_rows"))?;
        graph.set_input(enc).map_err(build_err("enc_rows_input"))?;
        let layer = &self.layers[index];
        let key = matmul(&graph, layer.cross_k, enc, "cross_k")?;
        let value = matmul(&graph, layer.cross_v, enc, "cross_v")?;
        let target = |tensor| {
            graph
                .view_2d(
                    cache.graph_tensor(tensor),
                    width,
                    frames,
                    width * size_of::<f32>(),
                    0,
                )
                .map_err(build_err("cross_kv_target"))
        };
        let key_target = target(cross_k)?;
        let value_target = target(cross_v)?;
        let write_key = graph
            .cpy(key, key_target)
            .map_err(build_err("ggml_cpy(cross_k_cache)"))?;
        graph
            .add_kv_write_root(write_key)
            .map_err(build_err("side_effect(cross_k)"))?;
        let write_value = if self.cpu_layout {
            // Write [channel, frame] directly at channel * frames + frame.
            // Transpose the destination view, not the projection.
            let packed = graph
                .reshape_2d(value_target, frames, width)
                .map_err(build_err("reshape(cross_v_target)"))?;
            let target = graph
                .transpose(packed)
                .map_err(build_err("transpose(cross_v_target)"))?;
            graph.cpy_into_view(value, target)
        } else {
            graph.cpy(value, value_target)
        }
        .map_err(build_err("ggml_cpy(cross_v_cache)"))?;
        graph
            .add_kv_write_root(write_value)
            .map_err(build_err("side_effect(cross_v)"))?;
        graph
            .set_f32_slice(enc, &audio.rows, "moonshine_enc_rows")
            .map_err(build_err("ggml_set_f32_slice(enc_rows)"))?;
        graph.compute_side_effects().map_err(|error| {
            MoonshineDecoderGraphError::GraphExecutionFailed {
                reason: error.to_string(),
            }
        })
    }

    fn build_step<'a>(
        graph: &mut GgmlCpuGraphBuilder<'a>,
        weights: &StepWeights<'_>,
        cache: &MoonshineAttention,
        visible: usize,
        fixed: bool,
    ) -> Result<StepGraph<'a>, MoonshineDecoderGraphError> {
        let token = graph
            .new_tensor_1d_i32(1, "moonshine_token")
            .map_err(build_err("token"))?;
        let position = graph
            .new_tensor_1d_i32(1, "moonshine_position")
            .map_err(build_err("position"))?;
        let mask = fixed
            .then(|| graph.new_tensor_3d_f16(visible, 1, 1, "moonshine_self_mask"))
            .transpose()
            .map_err(build_err("self_mask"))?;
        for input in [Some(token), Some(position), mask].into_iter().flatten() {
            graph.set_input(input).map_err(build_err("decoder_input"))?;
        }
        let mut hidden = graph
            .get_rows(weights.embedding.as_graph_tensor(), token)
            .map_err(build_err("dec_embedding"))?;
        let state = cache.state;
        let layout = AttentionLayout {
            metadata: weights.metadata,
            visible,
            self_capacity: state.self_attention.resident_positions,
            frames: state.cross_attention.logical_positions,
            cpu: weights.cpu_layout,
        };
        for (i, (self_k, self_v)) in cache.self_kv.graph_tensors().into_iter().enumerate() {
            let (cross_k, cross_v) = weights.cross_layers[i];
            hidden = run_decoder_layer(
                graph,
                weights.arena,
                hidden,
                &weights.layers[i],
                (self_k, self_v),
                (
                    cache.cross.graph_tensor(cross_k),
                    cache.cross.graph_tensor(cross_v),
                ),
                position,
                mask,
                layout,
            )?;
        }
        hidden = apply_weighted_norm(
            graph,
            hidden,
            weights.arena.graph_tensor(weights.out_norm),
            "dec_out_norm",
        )?;
        let logits = graph
            .mul_mat(weights.embedding.as_graph_tensor(), hidden)
            .map_err(build_err("dec_logits"))?;
        let top1 = (weights.output_mode == DeviceGreedyStepOutputMode::DeviceTop1)
            .then(|| graph.top1_argmax_first_max(logits))
            .transpose()
            .map_err(build_err("dec_top1"))?;
        let output = top1.unwrap_or(logits);
        graph.set_output(output).map_err(build_err("dec_output"))?;
        graph
            .prepare_outputs_for_upload(&[output])
            .map_err(build_err("prepare_dec_output"))?;
        Ok(StepGraph {
            token,
            position,
            mask,
            logits,
            top1,
        })
    }

    fn write_step<'a>(
        graph: &mut GgmlCpuGraphBuilder<'a>,
        step: StepGraph<'a>,
        token: i32,
        past: i32,
        span: usize,
        vocab: usize,
        evidence: &mut Option<GgmlSelectionEvidenceRef>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, MoonshineDecoderGraphError> {
        graph
            .set_i32_slice(step.token, &[token], "moonshine_token")
            .map_err(build_err("set_token"))?;
        graph
            .set_i32_slice(step.position, &[past], "moonshine_position")
            .map_err(build_err("set_position"))?;
        if let Some(mask) = step.mask {
            let bits = build_fixed_kv_attention_mask_bits(span, past as usize + 1)
                .map_err(build_err("self_mask_bits"))?;
            graph
                .set_f16_bits_slice(mask, &bits, "moonshine_self_mask")
                .map_err(build_err("set_self_mask"))?;
        }
        Self::finish_step_compute(evidence, vocab, graph, step.logits, step.top1)
    }

    fn finish_step_compute<'a>(
        last_step_compute_evidence: &mut Option<GgmlSelectionEvidenceRef>,
        vocab_size: usize,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        logits: GgmlCpuTensor<'a>,
        top1: Option<GgmlCpuTensor<'a>>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, MoonshineDecoderGraphError> {
        match top1 {
            Some(top1) => {
                let readback =
                    graph
                        .compute_output_i32_with_evidence(top1, 1)
                        .map_err(|error| MoonshineDecoderGraphError::GraphExecutionFailed {
                            reason: error.to_string(),
                        })?;
                let (token_ids, evidence) = readback.into_parts();
                *last_step_compute_evidence = evidence;
                let token_id = token_ids.into_iter().next().ok_or_else(|| {
                    MoonshineDecoderGraphError::GraphExecutionFailed {
                        reason: "moonshine device top-1 returned no token id".to_string(),
                    }
                })?;
                Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                    logits: Vec::new(),
                    greedy_token_hint: Some(map_device_top1_token(token_id, vocab_size)?),
                })
            }
            None => {
                let readback = graph
                    .compute_output_f32_with_evidence(logits, vocab_size)
                    .map_err(|error| MoonshineDecoderGraphError::GraphExecutionFailed {
                        reason: error.to_string(),
                    })?;
                let (logits, evidence) = readback.into_parts();
                *last_step_compute_evidence = evidence;
                Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                    logits,
                    greedy_token_hint: None,
                })
            }
        }
    }
}

impl MoonshineDecoderGraphRuntime {
    fn prepare(
        &mut self,
        audio: &MoonshineEncoderOutput,
        state: Seq2SeqDecoderState,
    ) -> Result<(), MoonshineDecoderGraphError> {
        use crate::capacity::topology::StateKind;
        state
            .self_attention
            .validate_runtime_ceiling(
                StateKind::SelfAttentionKv,
                self.metadata.decoder_max_context,
            )
            .map_err(|e| invalid(e.to_string()))?;
        state
            .cross_attention
            .validate_exact_shape(StateKind::CrossAttentionKv, audio.frame_count)
            .map_err(|e| invalid(e.to_string()))?;
        if audio.hidden_size != self.metadata.d_model
            || audio.frame_count.checked_mul(audio.hidden_size) != Some(audio.rows.len())
        {
            return Err(invalid("invalid Moonshine encoder output shape"));
        }
        self.reuse = None;
        self.last_step_compute_evidence = None;
        self.reserve_attention(state)?;
        for layer in 0..self.layers.len() {
            self.populate_cross_layer(layer, audio)?;
        }
        Ok(())
    }
}

impl Seq2SeqDecoder for MoonshineDecoderGraphRuntime {
    type Error = MoonshineDecoderGraphError;

    fn append(
        &mut self,
        tokens: &[u32],
        past: usize,
        _step_index: usize,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Self::Error> {
        let [token] = tokens else {
            return Err(invalid(
                "Moonshine requires a single BOS or generated token",
            ));
        };
        let token =
            i32::try_from(*token).map_err(|_| invalid("Moonshine token does not fit i32"))?;
        let position =
            i32::try_from(past).map_err(|_| MoonshineDecoderGraphError::ShapeOverflow)?;
        let cache = self.attention.as_ref().expect("prepared decoder");
        let span = cache.state.self_attention.logical_positions;
        if past >= span {
            return Err(invalid("Moonshine step exceeds the planned context"));
        }
        let weights = StepWeights {
            metadata: self.metadata,
            embedding: self.embedding,
            out_norm: self.out_norm,
            arena: &self.arena,
            layers: &self.layers,
            cross_layers: &self.cross_layers,
            cpu_layout: self.cpu_layout,
            output_mode: self.output_mode,
        };
        if reusable_decode_graph_supported(self.reuse_mode) {
            if self.reuse.is_none() {
                let mut session = self
                    .runner
                    .start_persistent_graph_session_with_node_capacity(
                        MOONSHINE_DECODER_REUSE_GRAPH_NODES,
                    )
                    .map_err(build_err("reuse_session"))?;
                let step = Self::build_step(session.builder(), &weights, cache, span, true)?;
                self.reuse = Some(
                    Seq2SeqReusableDecodeGraph::new_with_borrowed_kv_arena_and_optional_top1(
                        session,
                        span,
                        1,
                        step.token,
                        step.position,
                        step.position,
                        step.mask.expect("fixed graph has mask"),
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
            return Self::write_step(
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
        let step = Self::build_step(&mut graph, &weights, cache, past + 1, false)?;
        Self::write_step(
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

fn invalid(reason: impl Into<String>) -> MoonshineDecoderGraphError {
    MoonshineDecoderGraphError::InvalidInput {
        reason: reason.into(),
    }
}

fn map_device_top1_token(
    token_id: i32,
    vocab_size: usize,
) -> Result<u32, MoonshineDecoderGraphError> {
    device_top1_token_id(token_id, vocab_size).map_err(|error| {
        MoonshineDecoderGraphError::GraphExecutionFailed {
            reason: error.to_string(),
        }
    })
}

#[derive(Clone, Copy)]
struct AttentionLayout {
    metadata: MoonshineExecutionMetadata,
    visible: usize,
    self_capacity: usize,
    frames: usize,
    cpu: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_layer<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    arena: &GgmlStaticTensorArena,
    state: GgmlCpuTensor<'a>,
    layer: &MoonshineDecoderLayerRuntime,
    self_kv: (GgmlCpuTensor<'a>, GgmlCpuTensor<'a>),
    cross_kv: (GgmlCpuTensor<'a>, GgmlCpuTensor<'a>),
    position: GgmlCpuTensor<'a>,
    mask: Option<GgmlCpuTensor<'a>>,
    layout: AttentionLayout,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    let MoonshineExecutionMetadata {
        d_model,
        n_heads: heads,
        head_dim,
        rotary_dim,
        decoder_max_context,
        rope_theta,
        ..
    } = layout.metadata;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let normed = apply_weighted_norm(
        graph,
        state,
        arena.graph_tensor(layer.attn_norm),
        "dec_attn_norm",
    )?;
    let rope = |graph: &mut GgmlCpuGraphBuilder<'a>, projected, name| {
        let roped = rope_heads(
            graph,
            projected,
            head_dim,
            heads,
            1,
            position,
            rotary_dim,
            decoder_max_context,
            rope_theta,
            name,
        )?;
        roped_for_attn(graph, roped, name)
    };
    let q = matmul(graph, layer.attn_q, normed, "dec_q")?;
    let q = rope(graph, q, "dec_q_rope")?;
    let k = matmul(graph, layer.attn_k, normed, "dec_k")?;
    let k = rope(graph, k, "dec_k_rope")?;
    let v = matmul(graph, layer.attn_v, normed, "dec_v")?;
    let v = reshape_for_attn(graph, v, head_dim, heads, 1, "dec_v_attn")?;
    let k = graph
        .set_kv_rows(self_kv.0, k, position)
        .map_err(build_err("dec_self_k_cache"))?;
    let v = graph
        .set_kv_rows(self_kv.1, v, position)
        .map_err(build_err("dec_self_v_cache"))?;
    let bytes = if layout.cpu {
        size_of::<f32>()
    } else {
        size_of::<u16>()
    };
    let head_stride = head_dim * layout.self_capacity * bytes;
    let view = |t| {
        graph
            .view_3d(
                t,
                head_dim,
                layout.visible,
                heads,
                head_dim * bytes,
                head_stride,
                0,
            )
            .map_err(build_err("self_kv_prefix"))
    };
    let (k, v) = (view(k)?, view(v)?);
    let context = if layout.cpu && mask.is_some() {
        // The CPU kernel skips masked positions before reading K/V.
        let context = graph
            .flash_attn_ext(q, k, v, mask, scale, 0.0, 0.0)
            .map_err(build_err("dec_self_flash"))?;
        graph
            .reshape_2d(context, d_model, 1)
            .map_err(build_err("dec_self_merge"))?
    } else {
        scaled_dot_product_attention(graph, q, k, v, false, mask, scale, d_model)?
    };
    let attn = matmul(graph, layer.attn_o, context, "dec_self_o")?;
    let state = graph
        .add(state, attn)
        .map_err(build_err("dec_self_residual"))?;
    run_cross_attention_and_ffn(graph, arena, state, layer, cross_kv, layout)
}

fn run_cross_attention_and_ffn<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    arena: &GgmlStaticTensorArena,
    state: GgmlCpuTensor<'a>,
    layer: &MoonshineDecoderLayerRuntime,
    (cross_k, cross_v): (GgmlCpuTensor<'a>, GgmlCpuTensor<'a>),
    layout: AttentionLayout,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    let MoonshineExecutionMetadata {
        d_model,
        n_heads: heads,
        head_dim,
        decoder_ffn_dim: ffn_dim,
        ..
    } = layout.metadata;
    let frames = layout.frames;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let cross_input = state;
    let normed = apply_weighted_norm(
        graph,
        state,
        arena.graph_tensor(layer.cross_norm),
        "dec_cross_norm",
    )?;
    let q = matmul(graph, layer.cross_q, normed, "dec_cross_q")?;
    let q = reshape_for_attn(graph, q, head_dim, heads, 1, "dec_cross_q_attn")?;
    let bytes = size_of::<f32>();
    let view = |tensor| {
        graph
            .view_3d(
                tensor,
                head_dim,
                frames,
                heads,
                d_model * bytes,
                head_dim * bytes,
                0,
            )
            .map_err(build_err("cross_kv_heads"))
    };
    let cross_k = view(cross_k)?;
    let cross_v = if layout.cpu {
        graph
            .view_3d(
                cross_v,
                frames,
                head_dim,
                heads,
                frames * bytes,
                head_dim * frames * bytes,
                0,
            )
            .map_err(build_err("cross_v_transposed"))?
    } else {
        view(cross_v)?
    };
    let context =
        scaled_dot_product_attention(graph, q, cross_k, cross_v, layout.cpu, None, scale, d_model)?;
    let attn = matmul(graph, layer.cross_o, context, "dec_cross_o")?;
    let state = graph
        .add(cross_input, attn)
        .map_err(build_err("dec_cross_residual"))?;

    // --- Gated SwiGLU FFN ---
    // fc1 -> [2*ffn_dim]; HF chunk(2): hidden = first half, gate = second half;
    // out = silu(gate) * hidden.
    let ffn_input = state;
    let normed = apply_weighted_norm(
        graph,
        state,
        arena.graph_tensor(layer.ffn_norm),
        "dec_ffn_norm",
    )?;
    let mut fc1 = matmul(graph, layer.ffn_up, normed, "dec_ffn_up")?;
    fc1 = graph
        .add(fc1, arena.graph_tensor(layer.ffn_up_bias))
        .map_err(build_err("dec_ffn_up_bias"))?;
    // fc1 is [2*ffn_dim, token] column-major. The chunk(2) halves are strided along ne0,
    // so express each half as a strided 3D view (row stride = full 2*ffn_dim) then make it
    // contiguous and reshape back to [ffn_dim, token].
    let element_size = std::mem::size_of::<f32>();
    let row_stride = ffn_dim
        .checked_mul(2)
        .and_then(|value| value.checked_mul(element_size))
        .ok_or(MoonshineDecoderGraphError::ShapeOverflow)?;
    let column_count = 1;
    let plane_stride = row_stride;
    let hidden = graph
        .view_3d(fc1, ffn_dim, column_count, 1, row_stride, plane_stride, 0)
        .map_err(build_err("ggml_view_3d(ffn_hidden)"))?;
    let gate = graph
        .view_3d(
            fc1,
            ffn_dim,
            column_count,
            1,
            row_stride,
            plane_stride,
            ffn_dim * element_size,
        )
        .map_err(build_err("ggml_view_3d(ffn_gate)"))?;
    let hidden = graph
        .cont(hidden)
        .map_err(build_err("ggml_cont(ffn_hidden)"))?;
    let gate = graph.cont(gate).map_err(build_err("ggml_cont(ffn_gate)"))?;
    let hidden = graph
        .reshape_2d(hidden, ffn_dim, column_count)
        .map_err(build_err("ggml_reshape_2d(ffn_hidden)"))?;
    let gate = graph
        .reshape_2d(gate, ffn_dim, column_count)
        .map_err(build_err("ggml_reshape_2d(ffn_gate)"))?;
    let activated = graph.silu(gate).map_err(build_err("ggml_silu(ffn_gate)"))?;
    let fused = graph
        .mul(activated, hidden)
        .map_err(build_err("ggml_mul(ffn_swiglu)"))?;
    let mut down = matmul(graph, layer.ffn_down, fused, "dec_ffn_down")?;
    down = graph
        .add(down, arena.graph_tensor(layer.ffn_down_bias))
        .map_err(build_err("dec_ffn_down_bias"))?;
    let state = graph
        .add(ffn_input, down)
        .map_err(build_err("dec_ffn_residual"))?;

    Ok(state)
}

/// Q/K/V use [head_dim, seq, heads], except prepacked V uses [seq, head_dim, heads].
#[allow(clippy::too_many_arguments)]
fn scaled_dot_product_attention<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    q: GgmlCpuTensor<'a>,
    k: GgmlCpuTensor<'a>,
    v: GgmlCpuTensor<'a>,
    value_transposed: bool,
    mask: Option<GgmlCpuTensor<'a>>,
    scale: f32,
    d_model: usize,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    let scores = graph
        .mul_mat(k, q)
        .map_err(build_err("ggml_mul_mat(attn_scores)"))?;
    let probs = graph
        .soft_max_ext(scores, mask, scale, 0.0)
        .map_err(build_err("ggml_soft_max_ext(attn_scores)"))?;
    let v_t = if value_transposed {
        v
    } else {
        let v_t = graph
            .permute(v, 1, 0, 2, 3)
            .map_err(build_err("ggml_permute(attn_v_t)"))?;
        graph.cont(v_t).map_err(build_err("ggml_cont(attn_v_t)"))?
    };
    let context = graph
        .mul_mat(v_t, probs)
        .map_err(build_err("ggml_mul_mat(attn_ctx)"))?;
    let merged = graph
        .permute(context, 0, 2, 1, 3)
        .map_err(build_err("ggml_permute(attn_merge)"))?;
    let merged = graph
        .cont(merged)
        .map_err(build_err("ggml_cont(attn_merge)"))?;
    graph
        .reshape_2d(merged, d_model, 1)
        .map_err(build_err("ggml_reshape_2d(attn_merge)"))
}

#[allow(clippy::too_many_arguments)]
fn rope_heads<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    projection: GgmlCpuTensor<'a>,
    head_dim: usize,
    heads: usize,
    tokens: usize,
    positions: GgmlCpuTensor<'a>,
    rotary_dim: usize,
    max_context: usize,
    rope_theta: f32,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    let reshaped = graph
        .reshape_3d(projection, head_dim, heads, tokens)
        .map_err(build_err("ggml_reshape_3d(rope)"))?;
    let params = GgmlRopeExtParams::moonshine_gptj(rotary_dim, max_context, rope_theta)
        .map_err(build_err("rope_params"))?;
    graph
        .rope_ext(reshaped, positions, params)
        .map_err(build_err(step))
}

fn roped_for_attn<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    roped: GgmlCpuTensor<'a>,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    let permuted = graph
        .permute(roped, 0, 2, 1, 3)
        .map_err(build_err("ggml_permute(rope_attn)"))?;
    graph.cont(permuted).map_err(build_err(step))
}

fn reshape_for_attn<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    projection: GgmlCpuTensor<'a>,
    head_dim: usize,
    heads: usize,
    tokens: usize,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    let reshaped = graph
        .reshape_3d(projection, head_dim, heads, tokens)
        .map_err(build_err("ggml_reshape_3d(attn)"))?;
    let permuted = graph
        .permute(reshaped, 0, 2, 1, 3)
        .map_err(build_err("ggml_permute(attn)"))?;
    graph.cont(permuted).map_err(build_err(step))
}

fn matmul<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    weight: GgmlLoadedTensor,
    input: GgmlCpuTensor<'a>,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    graph
        .mul_mat(weight.as_graph_tensor(), input)
        .map_err(build_err(step))
}

fn apply_weighted_norm<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    weight: GgmlCpuTensor<'a>,
    step: &'static str,
) -> Result<GgmlCpuTensor<'a>, MoonshineDecoderGraphError> {
    let normed = graph
        .norm(input, MOONSHINE_LAYER_NORM_EPSILON)
        .map_err(build_err("ggml_norm(weighted_ln)"))?;
    graph.mul(normed, weight).map_err(build_err(step))
}

fn new_vector(
    arena: &GgmlStaticTensorArena,
    len: usize,
    name: &'static str,
) -> Result<GgmlStaticTensor, MoonshineDecoderGraphError> {
    arena.new_tensor_1d_f32(len, name).map_err(build_err(name))
}

fn new_matrix(
    arena: &GgmlStaticTensorArena,
    weight: &MoonshineWeight,
    name: &'static str,
) -> Result<GgmlStaticTensor, MoonshineDecoderGraphError> {
    arena
        .new_tensor_2d_f32(weight.dims[0], weight.dims[1], name)
        .map_err(build_err(name))
}

fn upload(
    arena: &mut GgmlStaticTensorArena,
    tensor: GgmlStaticTensor,
    weight: &MoonshineWeight,
    name: &'static str,
) -> Result<(), MoonshineDecoderGraphError> {
    arena
        .set_f32_slice(tensor, &weight.values, name)
        .map_err(build_err(name))
}

fn upload_layer(
    arena: &mut GgmlStaticTensorArena,
    runtime: &MoonshineDecoderLayerRuntime,
    layer: &MoonshineDecoderLayerWeights,
) -> Result<(), MoonshineDecoderGraphError> {
    // The 2-D linears (self/cross attn q/k/v/o, ffn up/down) are bound zero-copy
    // from the mmap'd pack (GgmlLoadedTensor, meta-only host) — only the
    // arena-resident norms + biases are uploaded here.
    upload(arena, runtime.attn_norm, &layer.attn_norm, "dec_attn_norm")?;
    upload(
        arena,
        runtime.cross_norm,
        &layer.cross_norm,
        "dec_cross_norm",
    )?;
    upload(arena, runtime.ffn_norm, &layer.ffn_norm, "dec_ffn_norm")?;
    upload(
        arena,
        runtime.ffn_up_bias,
        &layer.ffn_up_bias,
        "dec_ffn_up_b",
    )?;
    upload(
        arena,
        runtime.ffn_down_bias,
        &layer.ffn_down_bias,
        "dec_ffn_down_b",
    )
}

fn build_err(step: &'static str) -> impl Fn(GgmlCpuGraphError) -> MoonshineDecoderGraphError {
    move |source| MoonshineDecoderGraphError::GraphBuildFailed { step, source }
}
