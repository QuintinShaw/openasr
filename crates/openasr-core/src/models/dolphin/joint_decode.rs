//! Dolphin `small.cn` CTC/attention joint decode (WeNet `attention_rescoring`).
//!
//! The model's intended inference: the CTC head does a prefix-beam search over the
//! encoder frames to produce n-best content hypotheses, then the parity-verified
//! Transformer decoder rescores each hypothesis (teacher-forced over the canonical
//! `<sos><lang><region><asr><notimestamp>` prompt + the hypothesis tokens), and the
//! best combined score wins. This is `attention_rescoring`, not attention-only
//! greedy.
//!
//! Everything family-specific stays here on top of the shared decoder graph
//! (`DolphinDecoderRescoreRuntime`) and the encoder's [`DolphinWeightProvider`]. The CTC
//! projection reuses the same CPU ggml graph runner as the encoder/decoder so the
//! head stays fast in debug builds.

#![allow(dead_code)]

use sha2::{Digest, Sha256};
use std::collections::HashMap;

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner,
    GgmlSelectionEvidenceRef, GgmlStaticTensor, GgmlStaticTensorArena,
};

use super::decoder_graph::{DolphinDecoderError, DolphinDecoderRescoreRuntime};
use super::encoder_graph::DolphinWeightProvider;
use crate::models::spm_decoder::{SpmDecoderConfig, decode_spm_pieces};

#[derive(Debug, thiserror::Error)]
pub(crate) enum DolphinJointDecodeError {
    #[error("dolphin joint decode shape error: {reason}")]
    Shape { reason: String },
    #[error("dolphin joint decode missing weight tensor '{name}'")]
    MissingWeight { name: String },
    #[error("dolphin joint decode weight '{name}' has {actual} values, expected {expected}")]
    WeightLen {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("dolphin ctc head GGML backend failed at {stage}: {source}")]
    Ggml {
        stage: &'static str,
        source: GgmlCpuGraphError,
    },
    #[error(transparent)]
    Decoder(#[from] DolphinDecoderError),
    #[error("dolphin joint decode produced no hypotheses")]
    NoHypotheses,
    /// Cooperative cancellation fence: the dedicated CTC/attention decode is
    /// CPU-side (the prefix-beam and rescore loops are not ggml graphs), so it
    /// polls the shared request control and fails closed once canceled.
    #[error("dolphin joint decode canceled at {stage}")]
    Canceled { stage: &'static str },
}

/// Decode-time knobs (not baked in the pack; fixed to the WeNet reference decode).
#[derive(Debug, Clone)]
pub(crate) struct DolphinJointDecodeConfig {
    /// CTC prefix-beam width (WeNet default 10).
    pub beam_size: usize,
    /// Rescoring combination weight: `combined = attention + ctc_weight * ctc`.
    /// The reference `attention_rescoring` decode uses `0.0` (attention-only
    /// selection over the CTC n-best); the model's `0.3` is the *training* loss
    /// weight, not this decode-time knob.
    pub ctc_weight: f32,
    /// Canonical decode prompt `<sos><lang><region><asr><notimestamp>` that the
    /// decoder is conditioned on (baked as `dolphin.prompt.prefix_token_ids`).
    pub prompt_prefix: Vec<u32>,
    pub eos_token_id: u32,
    pub blank_token_id: u32,
}

/// One rescored hypothesis, kept for diagnostics/reporting.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct DolphinScoredHypothesis {
    pub token_ids: Vec<u32>,
    pub ctc_score: f32,
    pub attention_score: f32,
    pub combined_score: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct DolphinJointDecodeResult {
    /// Content tokens of the winning (rescored) hypothesis.
    pub best_token_ids: Vec<u32>,
    /// CTC greedy content tokens (pre-rescoring), for diagnostics.
    pub ctc_greedy_token_ids: Vec<u32>,
    /// The full rescored n-best, ranked by combined score (best first).
    pub scored_nbest: Vec<DolphinScoredHypothesis>,
}

/// Run the full CTC/attention joint decode on a single encoder output.
///
/// `encoder_out` is the frame-major `[frames, d_model]` encoder output (d_model
/// innermost), the layout the encoder graph emits and the decoder graph consumes.
/// The CTC head (prefix-beam n-best generation) always reads `encoder_out`;
/// `rescoring_encoder_out` is what the Transformer decoder rescores each
/// hypothesis against -- ordinarily the same buffer, but the hotword deep-biasing
/// fusion (`models::dolphin::hotword_context`) feeds a *different*, biased buffer
/// there while leaving CTC's `encoder_out` unbiased, mirroring upstream's
/// `decode()` (which computes `ctc_logprobs` before `apply_deep_biasing` replaces
/// `encoder_out`).
pub(crate) fn joint_decode(
    ctc_head: &mut DolphinCtcHeadRuntime,
    rescore: &mut DolphinDecoderRescoreRuntime,
    encoder_out: &[f32],
    rescoring_encoder_out: &[f32],
    frames: usize,
    decode_config: &DolphinJointDecodeConfig,
    is_canceled: &dyn Fn() -> bool,
) -> Result<DolphinJointDecodeResult, DolphinJointDecodeError> {
    joint_decode_with_progress(
        ctc_head,
        rescore,
        encoder_out,
        rescoring_encoder_out,
        frames,
        decode_config,
        is_canceled,
        None,
    )
}

pub(crate) fn joint_decode_with_progress(
    ctc_head: &mut DolphinCtcHeadRuntime,
    rescore: &mut DolphinDecoderRescoreRuntime,
    encoder_out: &[f32],
    rescoring_encoder_out: &[f32],
    frames: usize,
    decode_config: &DolphinJointDecodeConfig,
    is_canceled: &dyn Fn() -> bool,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
) -> Result<DolphinJointDecodeResult, DolphinJointDecodeError> {
    let decoder_config = *rescore.config();
    let vocab = decoder_config.vocab_size;
    let d_model = decoder_config.d_model;
    if frames == 0 || encoder_out.len() != frames * d_model {
        return Err(DolphinJointDecodeError::Shape {
            reason: format!(
                "encoder_out has {} values, expected {frames}x{d_model}",
                encoder_out.len()
            ),
        });
    }
    if rescoring_encoder_out.len() != frames * d_model {
        return Err(DolphinJointDecodeError::Shape {
            reason: format!(
                "rescoring_encoder_out has {} values, expected {frames}x{d_model}",
                rescoring_encoder_out.len()
            ),
        });
    }
    let ctc = ctc_head.compute_log_probs(encoder_out, frames)?;
    let blank = decode_config.blank_token_id as usize;
    if blank >= vocab {
        return Err(DolphinJointDecodeError::Shape {
            reason: format!("blank id {blank} out of vocab range {vocab}"),
        });
    }
    let ctc_greedy_token_ids = ctc_greedy_search(&ctc.log_probs, frames, vocab, blank);
    let beam = ctc_prefix_beam_search(
        &ctc,
        frames,
        vocab,
        blank,
        decode_config.beam_size.max(1),
        is_canceled,
        decode_work_progress,
    )?;
    if beam.nbest.is_empty() {
        return Err(DolphinJointDecodeError::NoHypotheses);
    }

    let scored_nbest = attention_rescore(
        rescore,
        rescoring_encoder_out,
        frames,
        decode_config,
        &beam.nbest,
        is_canceled,
        decode_work_progress,
    )?;
    let best_token_ids = scored_nbest
        .first()
        .map(|hyp| hyp.token_ids.clone())
        .ok_or(DolphinJointDecodeError::NoHypotheses)?;
    if !beam.frames.is_empty()
        && let Some(receipt) =
            crate::models::native_execution_services::current_execution_receipt_collector()
    {
        receipt.record_dolphin_beam(&DolphinBeamProof {
            schema: "openasr.gpu-correctness-trace.v1",
            event: "dolphin_ctc_beam_v1",
            beam_size: decode_config.beam_size,
            blank_token_id: blank,
            prompt_token_ids: &decode_config.prompt_prefix,
            eos_token_id: decode_config.eos_token_id,
            vocab_size: vocab,
            frames: beam.frames,
            hypotheses: &scored_nbest,
            best_token_ids: &best_token_ids,
        });
    }
    Ok(DolphinJointDecodeResult {
        best_token_ids,
        ctc_greedy_token_ids,
        scored_nbest,
    })
}

// --- CTC head projection ---------------------------------------------------

/// Worst-case forward-graph node budget for the dolphin CTC head: the graph is
/// one `mul_mat` + one bias `add` over `encoder_out` (a handful of nodes), so
/// 2048 keeps >500x headroom and right-sizes the runner's `no_alloc` metadata
/// context via [`GgmlCpuGraphConfig::metadata_context_bytes`] instead of the
/// historical flat 256 MB. `ggml_init` always mallocs the full `mem_size`
/// even with `no_alloc=true`, so the old 256 MB committed ~256 MB of metadata
/// context for a graph that needs <0.1 MB. Mirrors the qwen audio-encoder
/// (`models/qwen/audio_encoder.rs`) and xasr_zipformer encoder
/// (`models/xasr_zipformer/graph_config.rs`) sizing.
const DOLPHIN_CTC_HEAD_GRAPH_SIZE: usize = 2048;

fn dolphin_ctc_head_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    crate::models::graph_runtime_config::apply_request_execution_placement(GgmlCpuGraphConfig {
        context_bytes: GgmlCpuGraphConfig::metadata_context_bytes(DOLPHIN_CTC_HEAD_GRAPH_SIZE),
        graph_size: DOLPHIN_CTC_HEAD_GRAPH_SIZE,
        n_threads: GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            backend,
            crate::ggml_runtime::GgmlCpuGraphThreadingWorkload::Default,
        ),
        backend,
        // CPU/unscoped callers retain the bounded gallocr scheduler. The
        // active candidate placement is applied last.
        use_scheduler: true,
    })
}

/// Build-once/run-many CTC head runtime: `ctc.ctc_lo` weight + bias resident
/// in a persistent WEIGHTS-usage arena, one small projection graph per call.
/// The executor caches this per `(pack, backend)` alongside the encoder and
/// rescore runtimes (see `executor::DolphinPreparedRuntime`), so warm calls
/// skip the per-utterance weight re-upload the pre-runtime path paid.
pub(crate) struct DolphinCtcHeadRuntime {
    arena: GgmlStaticTensorArena,
    _loaded: Option<crate::ggml_runtime::GgmlLoadedWeightContext>,
    runner: GgmlCpuGraphRunner,
    weight: GgmlStaticTensor,
    bias: GgmlStaticTensor,
    d_model: usize,
    vocab: usize,
}

struct CtcScores {
    log_probs: Vec<f32>,
    frame_compute: Option<Vec<GgmlSelectionEvidenceRef>>,
}

#[derive(Debug)]
struct CtcBeam {
    nbest: Vec<(Vec<u32>, f32)>,
    frames: Vec<BeamFrame>,
}

#[derive(Debug, serde::Serialize)]
struct BeamFrame {
    shortlist: Vec<usize>,
    survivors_sha256: String,
}

/// Constructible only where the shortlist, retained prefixes and attention
/// winner are all available. Frame argmaxes alone are not the decode result.
#[derive(serde::Serialize)]
pub(in crate::models) struct DolphinBeamProof<'a> {
    schema: &'static str,
    event: &'static str,
    beam_size: usize,
    blank_token_id: usize,
    prompt_token_ids: &'a [u32],
    eos_token_id: u32,
    vocab_size: usize,
    frames: Vec<BeamFrame>,
    hypotheses: &'a [DolphinScoredHypothesis],
    best_token_ids: &'a [u32],
}

impl DolphinCtcHeadRuntime {
    pub(crate) fn new(
        provider: &dyn DolphinWeightProvider,
        d_model: usize,
        vocab: usize,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, DolphinJointDecodeError> {
        let native_weight = provider.native_weight("ctc.ctc_lo.weight");
        let weight = if native_weight.is_some() {
            None
        } else {
            Some(fetch(provider, "ctc.ctc_lo.weight", vocab * d_model)?)
        };
        let bias = fetch(provider, "ctc.ctc_lo.bias", vocab)?;

        let graph_config = dolphin_ctc_head_graph_config(backend);
        let ggml =
            |stage: &'static str| move |source| DolphinJointDecodeError::Ggml { stage, source };
        let runner = GgmlCpuGraphRunner::new(graph_config).map_err(ggml("runner_init"))?;

        // Persistent weight arena (a WEIGHTS-usage backend buffer): the CTC
        // head's `ctc.ctc_lo.weight` matmul operand + bias live here so the ggml
        // selected accelerator can keep the projection device-resident, the
        // same reason the encoder/decoder weights are arena-resident.
        // Binding them as per-call transient graph leaves (the pre-arena path)
        // pinned this matmul to the CPU even under an explicit Metal backend.
        // Only `encoder_out` is a genuine per-call graph input. Weight placement
        // changes no computed value, so the CTC log-probs stay golden-identical.
        let arena = runner
            .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(2))
            .map_err(ggml("static_tensor_arena"))?;

        // Weight `[vocab, d_model]` binds as ggml `[ne0=d_model, ne1=vocab]` so
        // `mul_mat(weight, enc)` projects each frame to the vocab logits. When
        // the provider keeps it quantized/f16, it binds at the stored ggml type
        // and the raw block bytes are uploaded verbatim (stays quantized in the
        // buffer); otherwise it binds f32.
        let loaded = provider
            .cpu_preflight()
            .map(|preflight| runner.load_gguf_weight_context_from_preflight(preflight))
            .transpose()
            .map_err(ggml("ctc_views"))?;
        let weight_handle = match (&loaded, native_weight) {
            (Some(context), _) => {
                let matrix = context.tensor("ctc.ctc_lo.weight").ok_or_else(|| {
                    DolphinJointDecodeError::MissingWeight {
                        name: "ctc.ctc_lo.weight".into(),
                    }
                })?;
                arena
                    .reshape_loaded_tensor_2d(matrix, d_model, vocab, "dolphin_ctc_weight")
                    .map_err(ggml("ctc_matrix_view"))?
            }
            (None, Some(native)) => arena
                .new_matmul_weight_2d_typed(d_model, vocab, native.ggml_type, "dolphin_ctc_weight")
                .map_err(ggml("weight_alloc_native"))?,
            (None, None) => arena
                .new_tensor_2d_f32(d_model, vocab, "dolphin_ctc_weight")
                .map_err(ggml("weight_alloc"))?,
        };
        let bias_handle = arena
            .new_tensor_1d_f32(vocab, "dolphin_ctc_bias")
            .map_err(ggml("bias_alloc"))?;

        // Upload the weight + bias into the arena backend buffer exactly once
        // (the first upload freezes further tensor creation).
        let mut arena = arena;
        match (&loaded, native_weight, weight) {
            (Some(_), _, _) => (),
            (None, Some(native), _) => arena
                .set_bytes_slice(weight_handle, native.bytes, "dolphin_ctc_weight")
                .map_err(ggml("upload_weight_native"))?,
            (None, None, Some(weight)) => arena
                .set_f32_slice(weight_handle, weight, "dolphin_ctc_weight")
                .map_err(ggml("upload_weight"))?,
            (None, None, None) => unreachable!("ctc weight is fetched f32 when not native"),
        }
        arena
            .set_f32_slice(bias_handle, bias, "dolphin_ctc_bias")
            .map_err(ggml("upload_bias"))?;

        Ok(Self {
            runner,
            arena,
            _loaded: loaded,
            weight: weight_handle,
            bias: bias_handle,
            d_model,
            vocab,
        })
    }

    /// `ctc.ctc_lo(encoder_out)` -> `log_softmax`, returned row-major
    /// `[frames, vocab]` (vocab innermost). Both the projection and
    /// normalization stay in the selected ggml backend; explicit GPU requests
    /// do not read the full logits matrix back merely to normalize it on CPU.
    fn compute_log_probs(
        &mut self,
        encoder_out: &[f32],
        frames: usize,
    ) -> Result<CtcScores, DolphinJointDecodeError> {
        let (d_model, vocab) = (self.d_model, self.vocab);
        if frames == 0 || encoder_out.len() != frames * d_model {
            return Err(DolphinJointDecodeError::Shape {
                reason: format!(
                    "encoder_out has {} values, expected {frames}x{d_model}",
                    encoder_out.len()
                ),
            });
        }
        let ggml =
            |stage: &'static str| move |source| DolphinJointDecodeError::Ggml { stage, source };
        let arena = &self.arena;
        let mut graph = self.runner.start_graph();
        let encoder_tensor = graph
            .new_tensor_2d_f32(d_model, frames, "dolphin_ctc_encoder_out")
            .map_err(ggml("encoder_alloc"))?;
        let weight_tensor = arena.graph_tensor(self.weight);
        let bias_tensor = arena.graph_tensor(self.bias);

        let logits = graph
            .mul_mat(weight_tensor, encoder_tensor)
            .map_err(ggml("ctc_mul_mat"))?;
        let logits = graph
            .add(logits, bias_tensor)
            .map_err(ggml("ctc_bias_add"))?;
        let probabilities = graph.soft_max(logits).map_err(ggml("ctc_softmax"))?;
        let log_probs = graph.log(probabilities).map_err(ggml("ctc_log"))?;
        graph.set_output(log_probs).map_err(ggml("set_output"))?;
        // Only `encoder_out` is a fresh per-call graph leaf with no buffer of
        // its own; the weight + bias are arena-resident (backend buffer already
        // allocated), so -- like the encoder/decoder arena paths -- they need
        // no `set_input`.
        graph
            .set_input(encoder_tensor)
            .map_err(ggml("mark_input(encoder_out)"))?;
        // Allocate the forward graph through the scheduler's gallocr for
        // liveness-based buffer reuse before uploading inputs (mirrors the
        // encoder/decoder graphs).
        graph
            .prepare_outputs_for_upload(&[log_probs])
            .map_err(ggml("prepare_outputs"))?;

        graph
            .set_f32_slice(encoder_tensor, encoder_out, "dolphin_ctc_encoder_out")
            .map_err(ggml("upload_encoder"))?;

        let (log_probs, frame_compute) = graph
            .compute_output_f32_rows_with_evidence(log_probs, vocab, frames)
            .map_err(ggml("compute"))?
            .into_parts();
        Ok(CtcScores {
            log_probs,
            frame_compute,
        })
    }
}

fn fetch<'p>(
    provider: &'p dyn DolphinWeightProvider,
    name: &str,
    expected: usize,
) -> Result<&'p [f32], DolphinJointDecodeError> {
    let data = provider
        .tensor(name)
        .ok_or_else(|| DolphinJointDecodeError::MissingWeight {
            name: name.to_string(),
        })?;
    if data.len() != expected {
        return Err(DolphinJointDecodeError::WeightLen {
            name: name.to_string(),
            expected,
            actual: data.len(),
        });
    }
    Ok(data)
}

fn log_softmax_in_place(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut sum = 0.0f64;
    for &v in row.iter() {
        sum += ((v - max) as f64).exp();
    }
    let log_sum = sum.ln() as f32;
    for v in row.iter_mut() {
        *v = *v - max - log_sum;
    }
}

// --- CTC greedy (diagnostics) ----------------------------------------------

/// Best-path CTC collapse: argmax per frame, drop blanks and consecutive repeats.
fn ctc_greedy_search(log_probs: &[f32], frames: usize, vocab: usize, blank: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mut prev: Option<usize> = None;
    for t in 0..frames {
        let row = &log_probs[t * vocab..(t + 1) * vocab];
        let argmax = row
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                if x > bv { (i, x) } else { (bi, bv) }
            })
            .0;
        if argmax != blank && Some(argmax) != prev {
            out.push(argmax as u32);
        }
        prev = Some(argmax);
    }
    out
}

// --- CTC prefix beam search ------------------------------------------------

const NEG_INF: f64 = f64::NEG_INFINITY;

/// Stable log-sum-exp of two log-domain values.
fn log_add(a: f64, b: f64) -> f64 {
    if a == NEG_INF {
        return b;
    }
    if b == NEG_INF {
        return a;
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (1.0 + (lo - hi).exp()).ln()
}

/// WeNet CTC prefix-beam search over `[frames, vocab]` log-probs. Returns up to
/// `beam_size` `(content_tokens, ctc_log_score)` hypotheses ranked best-first.
///
/// Each surviving prefix carries `(pb, pnb)` -- the log-prob of reaching it with a
/// trailing blank vs. a trailing non-blank -- so repeated-label collapse is exact.
fn ctc_prefix_beam_search(
    ctc: &CtcScores,
    frames: usize,
    vocab: usize,
    blank: usize,
    beam_size: usize,
    is_canceled: &dyn Fn() -> bool,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
) -> Result<CtcBeam, DolphinJointDecodeError> {
    // (prefix, (log_pb, log_pnb)). Seed: empty prefix reachable only via blank.
    let mut cur: Vec<(Vec<u32>, (f64, f64))> = vec![(Vec::new(), (0.0, NEG_INF))];
    let trace = ctc.frame_compute.as_deref().and_then(|rows| {
        crate::models::native_execution_services::current_execution_receipt_collector()
            .filter(|receipt| receipt.captures_full_graph_trace())
            .map(|receipt| (rows, receipt))
    });
    let mut beam_frames = Vec::new();

    for t in 0..frames {
        // Cooperative cancellation fence: the prefix-beam loop is CPU-side (not a
        // ggml graph), so it polls the shared request control at each frame
        // boundary and fails closed once a request is canceled.
        if is_canceled() {
            return Err(DolphinJointDecodeError::Canceled {
                stage: "ctc prefix-beam search",
            });
        }
        let row = &ctc.log_probs[t * vocab..(t + 1) * vocab];
        let top = top_k_indices(row, beam_size);
        // The native choice at this stage is the head of the actual beam
        // shortlist, including blank and repeat frames. The final transcript
        // is checked separately after attention rescoring, never as argmax.
        if let Some((rows, receipt)) = &trace
            && let Some(&token) = top
                .iter()
                .min_by(|&&a, &&b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)))
        {
            receipt.commit_decode_step(rows.get(t).copied(), token as u32, false, row);
        }
        let mut next: HashMap<Vec<u32>, (f64, f64)> = HashMap::new();

        for &s in &top {
            let ps = row[s] as f64;
            for (prefix, (pb, pnb)) in &cur {
                if s == blank {
                    let entry = next.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
                    entry.0 = log_add(entry.0, log_add(pb + ps, pnb + ps));
                } else if prefix.last() == Some(&(s as u32)) {
                    // Same label as the prefix tail: either a repeat (updates the
                    // non-blank prob of the same prefix) or a genuine new token
                    // after a blank (extends the prefix).
                    let entry = next.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
                    entry.1 = log_add(entry.1, pnb + ps);
                    let mut extended = prefix.clone();
                    extended.push(s as u32);
                    let ext = next.entry(extended).or_insert((NEG_INF, NEG_INF));
                    ext.1 = log_add(ext.1, pb + ps);
                } else {
                    let mut extended = prefix.clone();
                    extended.push(s as u32);
                    let ext = next.entry(extended).or_insert((NEG_INF, NEG_INF));
                    ext.1 = log_add(ext.1, log_add(pb + ps, pnb + ps));
                }
            }
        }

        let mut items: Vec<(Vec<u32>, (f64, f64))> = next.into_iter().collect();
        items.sort_by(|a, b| {
            let sa = log_add(a.1.0, a.1.1);
            let sb = log_add(b.1.0, b.1.1);
            // Score desc; deterministic prefix tie-break so ties don't depend on
            // HashMap iteration order.
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        items.truncate(beam_size);
        cur = items;
        if trace.is_some() {
            // Hash the ordered survivors, not their platform-dependent f64
            // scores. The verifier replays the beam from every native row.
            let survivors: Vec<_> = cur.iter().map(|(prefix, _)| prefix).collect();
            let bytes = serde_json::to_vec(&survivors)
                .expect("serializing a list of u32 token IDs is infallible");
            beam_frames.push(BeamFrame {
                shortlist: top,
                survivors_sha256: hex::encode(Sha256::digest(bytes)),
            });
        }
        if let Some(observer) = decode_work_progress {
            observer.report(t + 1, frames.saturating_add(2));
        }
    }

    Ok(CtcBeam {
        nbest: cur
            .into_iter()
            .map(|(prefix, (pb, pnb))| (prefix, log_add(pb, pnb) as f32))
            .collect(),
        frames: beam_frames,
    })
}

/// Indices of the `k` largest values in `row` (unordered), `k` clamped to the row.
fn top_k_indices(row: &[f32], k: usize) -> Vec<usize> {
    let k = k.min(row.len());
    if k == 0 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| {
        row[b]
            .partial_cmp(&row[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(k);
    idx
}

// --- Attention rescoring ---------------------------------------------------

/// Rescore each CTC hypothesis with the Transformer decoder and rank by the
/// combined `attention + ctc_weight * ctc` score.
///
/// The decoder is teacher-forced over `prompt_prefix ++ hyp_tokens`. Because the
/// prompt is identical across hypotheses (and the decoder is causal), the prompt-
/// position log-probs are a per-hypothesis constant and are excluded; the score is
/// the sum of `log P(hyp[k] | prompt, hyp[<k])` plus `log P(eos | prompt, hyp)`.
fn attention_rescore(
    runtime: &mut DolphinDecoderRescoreRuntime,
    encoder_out: &[f32],
    frames: usize,
    decode_config: &DolphinJointDecodeConfig,
    nbest: &[(Vec<u32>, f32)],
    is_canceled: &dyn Fn() -> bool,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
) -> Result<Vec<DolphinScoredHypothesis>, DolphinJointDecodeError> {
    let prompt = &decode_config.prompt_prefix;
    let prompt_len = prompt.len();
    if prompt_len == 0 {
        return Err(DolphinJointDecodeError::Shape {
            reason: "prompt prefix must be non-empty".to_string(),
        });
    }
    if is_canceled() {
        return Err(DolphinJointDecodeError::Canceled {
            stage: "attention rescoring",
        });
    }
    let vocab = runtime.config().vocab_size;
    let eos = decode_config.eos_token_id as usize;

    // The whole n-best is teacher-forced in ONE fused graph per utterance: the
    // decoder weights are already resident in the (executor-cached) runtime's
    // arena, the encoder memory is uploaded once, and the per-layer cross K/V
    // projections over it are computed once and shared by every hypothesis
    // chain (see `DolphinDecoderRescoreRuntime::decode_nbest_prompt_logits`).
    // An empty hypothesis teacher-forces the bare prompt: its score is just
    // log P(eos | prompt), read from the same fused call.
    let sequences: Vec<Vec<u32>> = nbest
        .iter()
        .map(|(tokens, _)| {
            let mut sequence = Vec::with_capacity(prompt_len + tokens.len());
            sequence.extend_from_slice(prompt);
            sequence.extend_from_slice(tokens);
            sequence
        })
        .collect();
    let nbest_logits = runtime.decode_nbest_prompt_logits(encoder_out, frames, &sequences)?;
    if let Some(observer) = decode_work_progress {
        observer.report(frames.saturating_add(1), frames.saturating_add(2));
    }

    let mut scored = Vec::with_capacity(nbest.len());
    for ((tokens, ctc_score), logits) in nbest.iter().zip(&nbest_logits) {
        if is_canceled() {
            return Err(DolphinJointDecodeError::Canceled {
                stage: "attention rescoring",
            });
        }
        let attention_score = if tokens.is_empty() {
            // Empty hypothesis: score is just log P(eos | prompt).
            let mut row = logits.last_token_logits().to_vec();
            log_softmax_in_place(&mut row);
            row[eos]
        } else {
            score_hypothesis(&logits.logits, vocab, prompt_len, tokens, eos)
        };
        let combined = attention_score + decode_config.ctc_weight * *ctc_score;
        scored.push(DolphinScoredHypothesis {
            token_ids: tokens.clone(),
            ctc_score: *ctc_score,
            attention_score,
            combined_score: combined,
        });
    }

    scored.sort_by(|a, b| {
        b.combined_score
            .partial_cmp(&a.combined_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.token_ids.cmp(&b.token_ids))
    });
    if let Some(observer) = decode_work_progress {
        observer.report(frames.saturating_add(2), frames.saturating_add(2));
    }
    Ok(scored)
}

/// Sum the decoder log-probs of `tokens` (+ trailing eos) from the teacher-forced
/// logits over `prompt ++ tokens`. Row `prompt_len - 1 + k` predicts `tokens[k]`;
/// row `prompt_len - 1 + tokens.len()` predicts eos.
fn score_hypothesis(
    logits: &[f32],
    vocab: usize,
    prompt_len: usize,
    tokens: &[u32],
    eos: usize,
) -> f32 {
    let mut score = 0.0f32;
    let base = prompt_len - 1;
    for (k, &token) in tokens.iter().enumerate() {
        let row_start = (base + k) * vocab;
        let mut row = logits[row_start..row_start + vocab].to_vec();
        log_softmax_in_place(&mut row);
        score += row[token as usize];
    }
    let eos_row_start = (base + tokens.len()) * vocab;
    let mut eos_row = logits[eos_row_start..eos_row_start + vocab].to_vec();
    log_softmax_in_place(&mut eos_row);
    score + eos_row[eos]
}

// --- detokenize ------------------------------------------------------------

/// Join Dolphin content tokens into text, dropping the special `<...>` marker
/// tokens (prompt/task/blank/unk). Every Dolphin `units.txt` vocab observed so
/// far (cn-dialect small/base, and the multilingual small/base's SentencePiece
/// vocab) is a MIXED unigram vocab: single CJK characters are their own token
/// (no separator needed, so plain concatenation is correct for them), while
/// Latin-script words -- English code-switch tokens in the cn-dialect vocabs,
/// and ordinary word pieces in the multilingual vocabs -- carry a leading
/// SentencePiece `\u{2581}` ("▁") word-start marker. A token starting with `▁`
/// therefore opens a new word (emit a preceding space, dropped at the very
/// start of the transcript) with the marker itself stripped; every other
/// token (a bare CJK char, or a continuation piece with no marker) is
/// concatenated directly, exactly as before.
pub(crate) fn detokenize_char_tokens(token_ids: &[u32], tokens: &[String]) -> String {
    let pieces = token_ids
        .iter()
        .filter_map(|&id| tokens.get(id as usize).map(String::as_str));
    decode_spm_pieces(pieces, SpmDecoderConfig::MIXED_UNIGRAM_LEADING_MARKER)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two frames, vocab 3 (blank=0). Frame 0 favors token 1, frame 1 favors
    /// token 2 -> greedy "1 2".
    #[test]
    fn ctc_greedy_collapses_blanks_and_repeats() {
        // rows are already log-domain-ish; magnitude only needs the argmax right.
        let log_probs = vec![
            -5.0, -0.1, -3.0, // frame0 -> 1
            -5.0, -0.1, -3.0, // frame1 -> 1 (repeat, collapsed)
            -0.1, -5.0, -3.0, // frame2 -> blank
            -5.0, -3.0, -0.1, // frame3 -> 2
        ];
        let out = ctc_greedy_search(&log_probs, 4, 3, 0);
        assert_eq!(out, vec![1, 2]);
    }

    #[test]
    fn beam_trace_uses_native_ctc_rows_including_repeats_and_blanks() {
        use crate::models::native_execution_services::install_execution_receipt_collector;
        use crate::{NativeExecutionReceiptCollector, NativeExecutionTraceMode};

        // A tied frame, a repeated label and a blank. The trace must describe
        // all three real shortlist decisions, not the collapsed transcript.
        let weights = HashMap::from([
            ("ctc.ctc_lo.weight".to_owned(), vec![-1.0, 1.0, 1.0]),
            ("ctc.ctc_lo.bias".to_owned(), vec![0.0; 3]),
        ]);
        let receipt = NativeExecutionReceiptCollector::new();
        receipt.set_trace_mode(NativeExecutionTraceMode::Cold);
        receipt.enable_full_logits_trace();
        receipt.begin_candidate_attempt();
        let _collector = install_execution_receipt_collector(Some(receipt.clone()));
        let mut head =
            DolphinCtcHeadRuntime::new(&weights, 1, 3, GgmlCpuGraphBackend::Cpu).unwrap();
        let scores = head.compute_log_probs(&[4.0, 4.0, -4.0], 3).unwrap();
        let beam = ctc_prefix_beam_search(&scores, 3, 3, 0, 3, &|| false, None).unwrap();
        assert!(beam.nbest.iter().all(|(tokens, _)| !tokens.contains(&0)));
        assert_eq!(beam.frames.len(), 3);
        assert!(beam.frames.iter().all(|frame| frame.shortlist.len() == 3));
        assert_ne!(
            beam.frames[0].survivors_sha256,
            beam.frames[2].survivors_sha256
        );
        receipt.finish_candidate_attempt(true);
        let snapshot = receipt.snapshot();
        assert!(!snapshot.trace.invalid_binding);
        let rows = scores.frame_compute.expect("native row identities");
        assert_eq!(rows.len(), 3);
        for (step, row) in snapshot.token_steps.iter().zip(rows) {
            assert_eq!(step.compute, Some(row));
            assert!(step.logits_sha256.is_some());
        }
        assert_eq!(
            snapshot
                .token_steps
                .iter()
                .map(|step| step.token_id)
                .collect::<Vec<_>>(),
            [1, 1, 0]
        );
    }

    #[test]
    fn prefix_beam_recovers_single_token() {
        // Strongly peaked on token 1 for two frames -> "1".
        let log_probs = vec![
            -10.0, -0.001, -10.0, //
            -10.0, -0.001, -10.0, //
        ];
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observer = crate::api::backend::WorkProgressObserver::new({
            let observed = std::sync::Arc::clone(&observed);
            move |completed, total| {
                observed
                    .lock()
                    .expect("dolphin progress")
                    .push((completed, total));
            }
        });
        let ctc = CtcScores {
            log_probs,
            frame_compute: None,
        };
        let beam =
            ctc_prefix_beam_search(&ctc, 2, 3, 0, 4, &|| false, Some(&observer)).expect("decode");
        assert_eq!(beam.nbest[0].0, vec![1]);
        assert!(beam.frames.is_empty());
        assert_eq!(
            *observed.lock().expect("dolphin progress"),
            vec![(1, 4), (2, 4)]
        );
    }

    /// Cooperative cancellation: an already-canceled request must fail closed at
    /// the first prefix-beam frame boundary without producing hypotheses, mirroring
    /// the shared compute-scoped cancellation contract (the xasr/parakeet-tdt
    /// precedent).
    #[test]
    fn prefix_beam_polls_cancellation_at_frame_boundaries() {
        let log_probs = vec![
            -10.0, -0.001, -10.0, //
            -10.0, -0.001, -10.0, //
        ];
        let ctc = CtcScores {
            log_probs,
            frame_compute: None,
        };
        let error = ctc_prefix_beam_search(&ctc, 2, 3, 0, 4, &|| true, None)
            .expect_err("a canceled prefix-beam search must fail closed");
        assert!(
            matches!(error, DolphinJointDecodeError::Canceled { .. }),
            "expected a cancel error, got {error}"
        );
    }

    #[test]
    fn top_k_indices_picks_largest() {
        let row = vec![0.1f32, 5.0, -2.0, 3.0, 4.5];
        let mut got = top_k_indices(&row, 3);
        got.sort_unstable();
        assert_eq!(got, vec![1, 3, 4]);
    }

    #[test]
    fn log_add_matches_reference() {
        let got = log_add(0.0, 0.0);
        assert!((got - (2.0f64).ln()).abs() < 1e-12);
        assert_eq!(log_add(NEG_INF, -1.0), -1.0);
        assert_eq!(log_add(-1.0, NEG_INF), -1.0);
    }

    #[test]
    fn detokenize_drops_special_markers() {
        let tokens: Vec<String> = ["<blank>", "<sos>", "学", "校", "<eos>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(detokenize_char_tokens(&[1, 2, 3, 4], &tokens), "学校");
    }

    /// Regression guard for the right-sized CTC-head metadata context (the
    /// historical flat 256 MB over-reserved a bookkeeping-only context;
    /// `ggml_init` mallocs the full `mem_size` even with `no_alloc=true`).
    /// Only touches `context_bytes`/`graph_size` (thread-independent), so it
    /// is stable against parallel-test env mutation.
    #[test]
    fn ctc_head_graph_context_is_right_sized_not_flat_256mb() {
        let config = dolphin_ctc_head_graph_config(GgmlCpuGraphBackend::Cpu);
        assert!(config.graph_size >= DOLPHIN_CTC_HEAD_GRAPH_SIZE);
        assert!(
            config.context_bytes
                >= GgmlCpuGraphConfig::metadata_context_bytes(DOLPHIN_CTC_HEAD_GRAPH_SIZE)
        );
        assert!(
            config.context_bytes < 16 * 1024 * 1024,
            "dolphin CTC-head metadata context regrew toward the old flat 256 MB: {}",
            config.context_bytes
        );
    }
}
