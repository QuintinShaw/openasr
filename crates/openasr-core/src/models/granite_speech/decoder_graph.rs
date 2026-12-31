//! Granite (dense) decoder-only LLM ggml graph -- the `granite-4.0-1b-base`
//! checkpoint `granite-speech-4.1-2b` modality-aligns (`GraniteForCausalLM` in
//! HF `transformers.models.granite.modeling_granite`, generated from
//! `modular_granite.py`).
//!
//! The module owns the Granite decoder layer graph pieces shared by the
//! incremental KV-cache session (`decode_session`): pre-attention, RoPE,
//! attention, SwiGLU, and keep-quantized weight binding. `decode_session` owns
//! prefill and per-token decode scheduling.
//!
//! Reuse-vs-fork: `apply_rms_norm` (`nn::norm`) is reused as-is (identical
//! math). `nn::decoder::llm_layer` itself is NOT reused, and this is a
//! deliberate fork, not an oversight -- it hardcodes the attention scale at
//! `1/sqrt(head_dim)` and the residual add as plain `hidden + block_out` with
//! no multiplier, whereas Granite's `GraniteAttention`/`GraniteDecoderLayer`
//! (see HF `modeling_granite.py`) replace *both*:
//!   - `scaling = config.attention_multiplier` (`0.0078125` = `1/head_dim`,
//!     not `1/sqrt(head_dim)`) is used in place of the usual softmax scale;
//!   - every residual add is `residual + sublayer_out * config.
//!     residual_multiplier` (`0.22`), on both the attention and MLP branches;
//!   - `embedding_multiplier` (`12.0`) scales the token embedding once before
//!     the layer stack (applied by the caller, not this module);
//!   - `logits_scaling` (`8.0`) *divides* the final `lm_head` logits (also the
//!     caller's job).
//!
//! Granite also has no QK-norm (`nn::decoder`'s `q_norm_weight`/
//! `k_norm_weight` would both be `None` here, same as Qwen2's shape) and no
//! attention/MLP biases. Extending the shared `LlmLayerConfig`/`LlmLayerWeights`
//! with two more optional knobs (a scale override + a residual multiplier)
//! would let a future pass fold this back into the shared stack; not done here
//! to avoid touching qwen's live production decode path in the same change
//! that introduces Granite's numeric core.
//!
//! GQA (16 query heads / 4 KV heads) uses ggml's native `mul_mat` batch
//! broadcast (`k.ne2=4` divides `q.ne2=16`), the same "native GQA, no
//! `repeat_kv`" convention `nn::decoder::expand_attention_kv`'s
//! `use_native_gqa=true` path already uses for qwen. RoPE is `NEOX` mode
//! (matches HF's `rotate_half`/half-split convention), `theta=10000`, no
//! scaling (`rope_type: "default"`).

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuTensor, GgmlLoadedTensor,
    GgmlLoadedWeightContext, GgmlRopeExtParams,
};
use crate::nn::norm::{RmsNormSteps, apply_rms_norm};

#[derive(Debug, thiserror::Error)]
pub(crate) enum GraniteSpeechDecoderError {
    #[error("granite-speech decoder shape error: {reason}")]
    Shape { reason: String },
    #[error("granite-speech decoder missing weight tensor '{name}'")]
    MissingWeight { name: String },
    #[error("granite-speech decoder GGML backend failed at {stage}: {source}")]
    Ggml {
        stage: &'static str,
        source: GgmlCpuGraphError,
    },
}

fn ggml_err(stage: &'static str) -> impl Fn(GgmlCpuGraphError) -> GraniteSpeechDecoderError + Copy {
    move |source| GraniteSpeechDecoderError::Ggml { stage, source }
}

const RMS_NORM_STEPS: RmsNormSteps = RmsNormSteps {
    norm: "rms_norm",
    scale: "rms_norm_scale",
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GraniteSpeechDecoderConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub attention_multiplier: f32,
    pub embedding_multiplier: f32,
    pub residual_multiplier: f32,
    pub logits_scaling: f32,
}

pub(crate) struct DecoderLayerWeights<'a> {
    attn_norm_w: GgmlCpuTensor<'a>,
    q_w: GgmlCpuTensor<'a>,
    k_w: GgmlCpuTensor<'a>,
    v_w: GgmlCpuTensor<'a>,
    o_w: GgmlCpuTensor<'a>,
    ffn_norm_w: GgmlCpuTensor<'a>,
    gate_w: GgmlCpuTensor<'a>,
    up_w: GgmlCpuTensor<'a>,
    down_w: GgmlCpuTensor<'a>,
}

pub(crate) fn linear<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    weight: GgmlCpuTensor<'a>,
    input: GgmlCpuTensor<'a>,
    stage: &'static str,
) -> Result<GgmlCpuTensor<'a>, GraniteSpeechDecoderError> {
    graph.mul_mat(weight, input).map_err(ggml_err(stage))
}

/// Reinterpret a 2-D weight to ggml `[in, out]` order (the `mul_mat` operand
/// layout, `weight.ne0 == input.ne0 == in_dim`) with a pure metadata reshape.
///
/// A weight already stored `[in, out]` -- the quantized q8_0/q4_k packs and the
/// f32 static-arena path (which allocates the tensor `[in, out]` explicitly) --
/// reshapes to its own shape: a byte-for-byte view, so it stays bit-exact
/// (proven by `granite_incremental_decode_matches_full_recompute_bit_exact`,
/// which runs the arena path). A weight stored transposed as `[out, in]` -- the
/// f16 converter's torch-order layout (`package_import` writes each rank>=2
/// tensor's HF `[out, in]` shape verbatim) -- is reinterpreted to `[in, out]`;
/// its row-major flat buffer is byte-identical to the operand the arena path
/// materialized by uploading that same flat f32 into an explicitly
/// `[in, out]`-shaped tensor, so keep-quantized binding is correct regardless of
/// which dim convention a given pack was written with (no per-pack branch).
pub(crate) fn weight_in_major<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    weight: GgmlCpuTensor<'a>,
    in_dim: usize,
    out_dim: usize,
    stage: &'static str,
) -> Result<GgmlCpuTensor<'a>, GraniteSpeechDecoderError> {
    graph
        .reshape_2d(weight, in_dim, out_dim)
        .map_err(ggml_err(stage))
}

pub(crate) fn rms_norm<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    eps: f32,
    weight: GgmlCpuTensor<'a>,
) -> Result<GgmlCpuTensor<'a>, GraniteSpeechDecoderError> {
    apply_rms_norm(graph, input, eps, weight, RMS_NORM_STEPS, |s, source| {
        GraniteSpeechDecoderError::Ggml { stage: s, source }
    })
}

/// `[n_tokens, n_tokens]` additive causal mask (`0` where `key <= query`,
/// `f32::MIN` otherwise), row-major `[query][key]`.
pub(crate) fn causal_mask(n_tokens: usize) -> Vec<f32> {
    let mut mask = vec![0.0f32; n_tokens * n_tokens];
    for q in 0..n_tokens {
        for k in 0..n_tokens {
            if k > q {
                mask[q * n_tokens + k] = f32::MIN;
            }
        }
    }
    mask
}

/// Per-head query/key/value projections for one Granite decoder layer, already
/// RoPE-rotated and permuted to `[head_dim, n_tokens, heads]` (query-major, the
/// layout the batched `mul_mat` attention consumes; GQA broadcast relies on
/// `kv_heads` dividing `q_heads`). `k_perm`/`v_perm` are exactly the per-token
/// K/V an incremental KV-cache must persist (see
/// `decode_session::GraniteSpeechDecodeSession`).
pub(crate) struct GranitePreAttention<'a> {
    pub q_perm: GgmlCpuTensor<'a>,
    pub k_perm: GgmlCpuTensor<'a>,
    pub v_perm: GgmlCpuTensor<'a>,
}

/// The pre-attention half of a Granite decoder layer: `rms_norm -> q/k/v proj
/// -> reshape-to-heads -> RoPE(q,k) -> row-contiguous query-major views`. Shared,
/// byte-for-byte, by prefill and the incremental decode step, so a cached K/V
/// produced here is provably identical to the K/V a full recompute would
/// produce at the same position.
pub(crate) fn granite_pre_attention<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    hidden: GgmlCpuTensor<'a>,
    positions: GgmlCpuTensor<'a>,
    weights: &DecoderLayerWeights<'a>,
    config: &GraniteSpeechDecoderConfig,
    n_tokens: usize,
    rope: GgmlRopeExtParams,
) -> Result<GranitePreAttention<'a>, GraniteSpeechDecoderError> {
    let map = ggml_err("decoder_layer");
    let head_dim = config.head_dim;
    let q_heads = config.num_heads;
    let kv_heads = config.num_kv_heads;

    let normed = rms_norm(graph, hidden, config.rms_norm_eps, weights.attn_norm_w)?;
    let hidden_size = config.hidden_size;
    let q_width = q_heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let q_w = weight_in_major(graph, weights.q_w, hidden_size, q_width, "q_proj_reshape")?;
    let k_w = weight_in_major(graph, weights.k_w, hidden_size, kv_width, "k_proj_reshape")?;
    let v_w = weight_in_major(graph, weights.v_w, hidden_size, kv_width, "v_proj_reshape")?;
    let q = linear(graph, q_w, normed, "q_proj")?;
    let k = linear(graph, k_w, normed, "k_proj")?;
    let v = linear(graph, v_w, normed, "v_proj")?;

    let q = graph
        .reshape_3d(q, head_dim, q_heads, n_tokens)
        .map_err(map)?;
    let k = graph
        .reshape_3d(k, head_dim, kv_heads, n_tokens)
        .map_err(map)?;
    let v = graph
        .reshape_3d(v, head_dim, kv_heads, n_tokens)
        .map_err(map)?;

    let q = graph.rope_ext(q, positions, rope).map_err(map)?;
    let k = graph.rope_ext(k, positions, rope).map_err(map)?;

    // -> [head_dim, n_tokens, heads] (query-major) for the batched mul_mat
    // attention below; GQA broadcast relies on kv_heads dividing q_heads
    // (native ggml mul_mat batch broadcast, no repeat_kv materialization).
    let q_perm = graph.permute(q, 0, 2, 1, 3).map_err(map)?;
    let k_perm = graph.permute(k, 0, 2, 1, 3).map_err(map)?;
    let v_perm = graph.permute(v, 0, 2, 1, 3).map_err(map)?;
    let (q_perm, k_perm, v_perm) = if graph.backend_kind() == GgmlCpuGraphBackend::Metal {
        (q_perm, k_perm, v_perm)
    } else {
        // Preserve the established CPU/generic-GPU reduction and cache layout.
        // The strided row-view optimization is measured and transcript-gated
        // only on Metal's Flash Attention path.
        (
            graph.cont(q_perm).map_err(map)?,
            graph.cont(k_perm).map_err(map)?,
            graph.cont(v_perm).map_err(map)?,
        )
    };

    Ok(GranitePreAttention {
        q_perm,
        k_perm,
        v_perm,
    })
}

/// The post-attention half of a Granite decoder layer: fold the attention
/// context back to `[q_width, n_tokens]`, o-project + residual-scale into the
/// residual stream, then the SwiGLU MLP + residual-scale. Naive attention
/// returns `[head_dim, n_q, q_heads]` and needs a materializing layout merge;
/// `flash_attn_ext` already returns a reshape-compatible `[head_dim, q_heads,
/// n_q]` tensor. Shared by prefill and incremental decode.
pub(crate) fn granite_post_attention<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    hidden: GgmlCpuTensor<'a>,
    attended: GgmlCpuTensor<'a>,
    weights: &DecoderLayerWeights<'a>,
    config: &GraniteSpeechDecoderConfig,
    n_tokens: usize,
    flash_attention_output: bool,
) -> Result<GgmlCpuTensor<'a>, GraniteSpeechDecoderError> {
    let map = ggml_err("decoder_layer");
    let q_width = config.num_heads * config.head_dim;

    let attended = if !flash_attention_output {
        graph
            .cont(graph.permute(attended, 0, 2, 1, 3).map_err(map)?)
            .map_err(map)?
    } else {
        attended
    };
    let attended = graph.reshape_2d(attended, q_width, n_tokens).map_err(map)?;

    let hidden_size = config.hidden_size;
    let inter = config.intermediate_size;
    let o_w = weight_in_major(graph, weights.o_w, q_width, hidden_size, "o_proj_reshape")?;
    let attn_out = linear(graph, o_w, attended, "o_proj")?;
    let attn_out = graph
        .scale(attn_out, config.residual_multiplier)
        .map_err(map)?;
    let hidden = graph.add(hidden, attn_out).map_err(map)?;

    let ffn_normed = rms_norm(graph, hidden, config.rms_norm_eps, weights.ffn_norm_w)?;
    let gate_w = weight_in_major(
        graph,
        weights.gate_w,
        hidden_size,
        inter,
        "gate_proj_reshape",
    )?;
    let gate = linear(graph, gate_w, ffn_normed, "gate_proj")?;
    let gate = graph.silu(gate).map_err(map)?;
    let up_w = weight_in_major(graph, weights.up_w, hidden_size, inter, "up_proj_reshape")?;
    let up = linear(graph, up_w, ffn_normed, "up_proj")?;
    let gated = graph.mul(gate, up).map_err(map)?;
    let down_w = weight_in_major(
        graph,
        weights.down_w,
        inter,
        hidden_size,
        "down_proj_reshape",
    )?;
    let ffn_out = linear(graph, down_w, gated, "down_proj")?;
    let ffn_out = graph
        .scale(ffn_out, config.residual_multiplier)
        .map_err(map)?;
    graph.add(hidden, ffn_out).map_err(map)
}

/// Per-layer weight handles bound zero-copy from the mmap'd `.oasr` pack (the
/// keep-quantized twin of [`GraniteLayerWeightHandles`], which lives in an
/// f32-uploaded static arena).
struct GraniteLayerLoadedHandles {
    attn_norm: GgmlLoadedTensor,
    q: GgmlLoadedTensor,
    k: GgmlLoadedTensor,
    v: GgmlLoadedTensor,
    o: GgmlLoadedTensor,
    ffn_norm: GgmlLoadedTensor,
    gate: GgmlLoadedTensor,
    up: GgmlLoadedTensor,
    down: GgmlLoadedTensor,
}

/// The keep-quantized decoder weights: every 2-D projection, the two per-layer
/// RMSNorm scales, the final norm, and the lm_head are bound zero-copy from the
/// pack's own already-resident (mmap'd, native q8_0/q4_k/f16/f32) tensor -- no
/// host dequant-to-f32 and no static-arena upload, exactly the shape
/// `firered_aed`/`cohere`/... already use. A q8_0 2-B decoder therefore stays
/// ~2.5 GB resident (its packed size) instead of the ~8 GB an f32 dequant +
/// arena upload cost. `mul_mat` consumes whatever `mul_mat`-compatible type the
/// pack stores each projection in, unchanged.
pub(crate) struct GraniteDecoderLoadedWeights {
    layers: Vec<GraniteLayerLoadedHandles>,
    final_norm: GgmlLoadedTensor,
    lm_head: GgmlLoadedTensor,
}

fn loaded_tensor(
    loaded: &GgmlLoadedWeightContext,
    name: &str,
) -> Result<GgmlLoadedTensor, GraniteSpeechDecoderError> {
    loaded
        .tensor(name)
        .ok_or_else(|| GraniteSpeechDecoderError::MissingWeight {
            name: name.to_string(),
        })
}

impl GraniteDecoderLoadedWeights {
    pub(crate) fn quoted_retained_system_memory_bytes(num_layers: usize) -> Result<u64, String> {
        let bytes = num_layers
            .checked_mul(std::mem::size_of::<GraniteLayerLoadedHandles>())
            .ok_or_else(|| "granite loaded decoder handle quote overflowed".to_string())?;
        u64::try_from(bytes)
            .map_err(|_| "granite loaded decoder handle quote exceeds u64".to_string())
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_vec(&self.layers, "granite loaded decoder layer handles")?;
        Ok(bytes.finish())
    }

    /// Bind every decoder weight by its on-disk name (the converter stores the
    /// `language_model.*` tensors under their verbatim HF names, so these match
    /// the f32-arena path's `WeightBuilder` names exactly).
    pub(crate) fn load(
        loaded: &GgmlLoadedWeightContext,
        config: &GraniteSpeechDecoderConfig,
    ) -> Result<Self, GraniteSpeechDecoderError> {
        let mut layers = Vec::with_capacity(config.num_layers);
        for index in 0..config.num_layers {
            let p = |suffix: &str| format!("language_model.model.layers.{index}.{suffix}");
            layers.push(GraniteLayerLoadedHandles {
                attn_norm: loaded_tensor(loaded, &p("input_layernorm.weight"))?,
                q: loaded_tensor(loaded, &p("self_attn.q_proj.weight"))?,
                k: loaded_tensor(loaded, &p("self_attn.k_proj.weight"))?,
                v: loaded_tensor(loaded, &p("self_attn.v_proj.weight"))?,
                o: loaded_tensor(loaded, &p("self_attn.o_proj.weight"))?,
                ffn_norm: loaded_tensor(loaded, &p("post_attention_layernorm.weight"))?,
                gate: loaded_tensor(loaded, &p("mlp.gate_proj.weight"))?,
                up: loaded_tensor(loaded, &p("mlp.up_proj.weight"))?,
                down: loaded_tensor(loaded, &p("mlp.down_proj.weight"))?,
            });
        }
        Ok(Self {
            layers,
            final_norm: loaded_tensor(loaded, "language_model.model.norm.weight")?,
            lm_head: loaded_tensor(loaded, "language_model.lm_head.weight")?,
        })
    }

    pub(crate) fn layer_weights<'a>(&self, index: usize) -> DecoderLayerWeights<'a> {
        let h = &self.layers[index];
        DecoderLayerWeights {
            attn_norm_w: h.attn_norm.as_graph_tensor(),
            q_w: h.q.as_graph_tensor(),
            k_w: h.k.as_graph_tensor(),
            v_w: h.v.as_graph_tensor(),
            o_w: h.o.as_graph_tensor(),
            ffn_norm_w: h.ffn_norm.as_graph_tensor(),
            gate_w: h.gate.as_graph_tensor(),
            up_w: h.up.as_graph_tensor(),
            down_w: h.down.as_graph_tensor(),
        }
    }

    pub(crate) fn final_norm_weight<'a>(&self) -> GgmlCpuTensor<'a> {
        self.final_norm.as_graph_tensor()
    }

    pub(crate) fn lm_head_weight<'a>(&self) -> GgmlCpuTensor<'a> {
        self.lm_head.as_graph_tensor()
    }
}
