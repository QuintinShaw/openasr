//! Snapshot re-decode streaming for families without an online decoder state.
//! Adaptive polls only refresh the display. A separate sample-domain scan finds
//! sample-domain pauses and bounded fallback cuts. Only a decode of the exact
//! committed PCM prefix may retire that audio; wall-clock timing cannot move cuts.

use std::time::Instant;

use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrPreparedAudioView, GgmlAsrStreamingSessionRequest,
};
use crate::models::ggml_streaming_audio::{FrameTimelineError, GgmlStreamingAudioBuffer};
use crate::models::ggml_streaming_session::{
    GgmlAsrStreamingTranscriptDriver, GgmlAsrStreamingTranscriptSession,
    GgmlAsrStreamingTranscriptUpdate, TranscriptRevisions,
};
use crate::models::graph_runtime_config::install_request_inference_threads_override;
use crate::models::streaming_partial_cadence::PartialDecodeCadence;
use crate::{NativeAsrSession, RealtimeAudioFrame, StreamingPartialGranularity, Transcription};

// Whisper-Streaming best practice: a PARTIAL re-decodes the whole current segment
// with full context, not a tiny sliding window — a small window loses context and
// produces mid-utterance garbage. Bound display work even if no reliable pause
// arrives; this is not permission to drop undecoded audio from the final.
const DEFAULT_TOKEN_INCREMENTAL_WINDOW_MS: u64 = 30_000;
pub(crate) const STREAMING_PARTIAL_PROMPT_TAIL_WORDS: usize = 32;
// A UTF-8 byte can produce at most one byte-level BPE token. One additional
// token is reserved for the separator when this tail follows a user prompt.
pub(crate) const STREAMING_PROMPT_TAIL_TOKEN_LIMIT: usize = 128;
const STREAMING_WARM_UP_AUDIO_MS: usize = 1_000;
const SAMPLES_PER_MS_16KHZ: usize = 16;
// Three seconds gives short snapshots enough speech context to avoid turning
// rhetorical pauses into hallucinated sentences. Both limits are sample based.
const MIN_SENTENCE_SAMPLES: usize = 3_000 * SAMPLES_PER_MS_16KHZ;
// Do not strand a very short successor after a speculative sentence cut.
const SENTENCE_LOOKAHEAD_SAMPLES: usize = 1_800 * SAMPLES_PER_MS_16KHZ;
const SENTENCE_FOLLOWING_SPEECH_SAMPLES: usize = 1_200 * SAMPLES_PER_MS_16KHZ;
const UNCOMMITTED_PROBE_INTERVAL_SAMPLES: usize = 5_000 * SAMPLES_PER_MS_16KHZ;
const MIN_COMMIT_SAMPLES: usize = 12_000 * SAMPLES_PER_MS_16KHZ;
const ENERGY_BLOCK_SAMPLES: usize = 10 * SAMPLES_PER_MS_16KHZ;
// A 200 ms valley can be probed for terminal punctuation; unconditional
// long-segment cuts retain the original 240 ms confirmation requirement.
const SENTENCE_PAUSE_SAMPLES: usize = 200 * SAMPLES_PER_MS_16KHZ;
const QUIET_PAUSE_SAMPLES: usize = 240 * SAMPLES_PER_MS_16KHZ;
const QUIET_BLOCK_POWER: i64 = 128 * 128 * ENERGY_BLOCK_SAMPLES as i64;
const NOISE_FLOOR_BLOCKS: usize = 10;

#[derive(Default)]
struct CommitPauseScan {
    scanned: usize,
    quiet_samples: usize,
    peak_power: i64,
    floor_power: Option<i64>,
    recent_power: [i64; NOISE_FLOOR_BLOCKS],
    recent_len: usize,
    recent_index: usize,
    recent_sum: i64,
    candidate: Option<usize>,
}

impl CommitPauseScan {
    fn next_cut(&mut self, samples: &[i16]) -> Option<usize> {
        for block in samples[self.scanned..].chunks_exact(ENERGY_BLOCK_SAMPLES) {
            self.scanned += ENERGY_BLOCK_SAMPLES;
            let power = block.iter().map(|&s| i64::from(s).pow(2)).sum::<i64>();
            self.peak_power = self.peak_power.max(power);
            if power != 0 {
                if self.recent_len == NOISE_FLOOR_BLOCKS {
                    self.recent_sum -= self.recent_power[self.recent_index];
                } else {
                    self.recent_len += 1;
                }
                self.recent_power[self.recent_index] = power;
                self.recent_sum += power;
                self.recent_index = (self.recent_index + 1) % NOISE_FLOOR_BLOCKS;
                if self.recent_len == NOISE_FLOOR_BLOCKS {
                    let average = self.recent_sum / NOISE_FLOOR_BLOCKS as i64;
                    self.floor_power =
                        Some(self.floor_power.map_or(average, |floor| floor.min(average)));
                }
            }
            // A quiet block must be close to the 100 ms noise floor and at
            // least 12 dB below the peak. Digital zeros do not lower the floor.
            let floor = self.floor_power.unwrap_or(power);
            let threshold = floor.saturating_mul(4).max(QUIET_BLOCK_POWER);
            if self.peak_power == 0
                || power > threshold
                || power.saturating_mul(16) > self.peak_power
            {
                self.quiet_samples = 0;
                if let Some(cut) = self.candidate.take() {
                    return Some(cut);
                }
                continue;
            }
            self.quiet_samples += ENERGY_BLOCK_SAMPLES;
            if self.quiet_samples >= SENTENCE_PAUSE_SAMPLES {
                let cut = self.scanned - self.quiet_samples / 2;
                if cut >= MIN_SENTENCE_SAMPLES
                    && (cut < MIN_COMMIT_SAMPLES || self.quiet_samples >= QUIET_PAUSE_SAMPLES)
                {
                    self.candidate = Some(cut);
                }
            }
        }
        None
    }
}

struct PendingPause {
    cut: usize,
    scanned: usize,
    speech: usize,
}

impl PendingPause {
    fn new(cut: usize) -> Self {
        Self {
            cut,
            scanned: 0,
            speech: 0,
        }
    }

    fn update_speech(&mut self, samples: &[i16], peak: i64) {
        for block in samples[self.cut + self.scanned..].chunks_exact(ENERGY_BLOCK_SAMPLES) {
            let power = block.iter().map(|&s| i64::from(s).pow(2)).sum::<i64>();
            if power.saturating_mul(16) > peak {
                self.speech += ENERGY_BLOCK_SAMPLES;
            }
            self.scanned += ENERGY_BLOCK_SAMPLES;
        }
    }
}

/// Find the least energetic 40 ms region in the second half of the fixed
/// prefix. The prefix limit, not the size of a caller's push, fixes the cut.
fn fallback_cut(samples: &[i16], limit: usize, minimum: usize) -> Option<usize> {
    let last = limit.min(samples.len().checked_sub(minimum)?);
    let first = (limit / 2).max(minimum);
    if first > last {
        return None;
    }
    let width = 4 * ENERGY_BLOCK_SAMPLES;
    let mut best: Option<(i64, usize)> = None;
    if limit >= width {
        for start in (0..=limit - width).step_by(ENERGY_BLOCK_SAMPLES) {
            let cut = start + width / 2;
            if cut < first || cut > last {
                continue;
            }
            let power = samples[start..start + width]
                .iter()
                .map(|&s| i64::from(s).pow(2))
                .sum();
            if best.is_none_or(|(old, _)| power < old) {
                best = Some((power, cut));
            }
        }
    }
    // A very short envelope may not contain a full 40 ms energy window.
    // Compare centered, up-to-2 ms windows instead, normalized at the edges.
    best.map(|(_, cut)| cut).or_else(|| {
        let start = first.div_ceil(SAMPLES_PER_MS_16KHZ) * SAMPLES_PER_MS_16KHZ;
        (start..=last)
            .step_by(SAMPLES_PER_MS_16KHZ)
            .min_by_key(|&cut| {
                let left = cut.saturating_sub(SAMPLES_PER_MS_16KHZ);
                let right = (cut + SAMPLES_PER_MS_16KHZ).min(limit);
                let sum = samples[left..right]
                    .iter()
                    .map(|&s| i64::from(s).pow(2))
                    .sum::<i64>();
                sum / (right - left) as i64
            })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamingPartialTuning {
    min_partial_interval_ms: u32,
    first_partial_audio_ms: u32,
    window_ms: u64,
    partial_prompt_tail_words: Option<usize>,
    /// Fewest raw samples this family's encoder can turn into at least one
    /// output frame. `None` means every family sharing this tuning constant
    /// has no declared pre-decode floor. Set per-session via
    /// `with_minimum_encodable_samples` whenever a sub-frame tail cannot be
    /// decoded, whether the family would error (FireRed-AED) or abort
    /// (Dolphin). Below this floor the driver skips the
    /// decode call entirely instead of attempting one the encoder cannot run.
    minimum_encodable_samples: Option<usize>,
}

impl StreamingPartialTuning {
    const fn new(
        min_partial_interval_ms: u32,
        first_partial_audio_ms: u32,
        partial_prompt_tail_words: Option<usize>,
    ) -> Self {
        Self {
            min_partial_interval_ms,
            first_partial_audio_ms,
            window_ms: DEFAULT_TOKEN_INCREMENTAL_WINDOW_MS,
            partial_prompt_tail_words,
            minimum_encodable_samples: None,
        }
    }

    /// Attach a per-session minimum encodable sample count (computed from the
    /// pack's own resolved config, e.g. dolphin's language scheme -> frontend
    /// framing -> encoder receptive field), without disturbing the shared
    /// `const` tuning profile other families reuse.
    pub(crate) const fn with_minimum_encodable_samples(mut self, samples: usize) -> Self {
        self.minimum_encodable_samples = Some(samples);
        self
    }

    pub(crate) const fn min_partial_interval_ms(&self) -> u32 {
        self.min_partial_interval_ms
    }

    pub(crate) const fn first_partial_audio_ms(&self) -> u32 {
        self.first_partial_audio_ms
    }

    pub(crate) const fn window_ms(&self) -> u64 {
        self.window_ms
    }

    pub(crate) const fn partial_prompt_tail_words(&self) -> Option<usize> {
        self.partial_prompt_tail_words
    }

    pub(crate) const fn minimum_encodable_samples(&self) -> Option<usize> {
        self.minimum_encodable_samples
    }
}

/// Heavy seq2seq/LLM packs need enough initial context to avoid visibly wrong
/// first captions, but 1s makes the UI feel stuck. Keep this shared profile under
/// the qwen/cohere/whisper family calls so future tuning stays model-class based
/// instead of drifting into per-executor magic numbers.
// First-partial floor: a heavy seq2seq decode over <0.5s of speech routinely
// hallucinates (measured: a 400ms first window produced a confident wrong
// sentence that was later fully rewritten). 800ms trades a little first-paint
// latency for not showing garbage as the very first caption.
pub(crate) const STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ: StreamingPartialTuning =
    StreamingPartialTuning::new(300, 800, Some(STREAMING_PARTIAL_PROMPT_TAIL_WORDS));

pub(crate) const STREAMING_PARTIAL_TUNING_WHISPER_SEQ2SEQ: StreamingPartialTuning =
    StreamingPartialTuning::new(250, 800, Some(STREAMING_PARTIAL_PROMPT_TAIL_WORDS));

/// Fast encoder-decoder and CTC snapshot families can attempt partials as soon as
/// audio exists. Speech-gated server Poll keeps silence/pauses at zero decode.
pub(crate) const STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT: StreamingPartialTuning =
    StreamingPartialTuning::new(150, 0, None);

/// Heavier snapshot families that re-decode via the full offline executor each
/// partial (no cheap CTC greedy path), e.g. Dolphin's CTC/attention joint decode.
/// Like the fast snapshot they carry no decode prompt (not autoregressive text
/// continuation), but a short first-partial floor avoids paying a full joint
/// decode over a sub-half-second window; the adaptive cadence backs the interval
/// off further whenever a decode runs long.
pub(crate) const STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT: StreamingPartialTuning =
    StreamingPartialTuning::new(300, 500, None);

/// Short trailing silence appended only to [`StreamingPartialGranularity::UtteranceComplete`]
/// PARTIAL windows so ChatML utterance LLMs treat the current speech as complete
/// enough to emit text. Never applied to FINAL or FinalizeReuse.
pub(crate) const UTTERANCE_COMPLETE_PARTIAL_ENDPOINT_SILENCE_MS: u64 = 400;

/// Build the streaming driver for a runtime family's `start_streaming_session`.
/// Each decode rebuilds [`GgmlAsrExecutionViewRequest`] from `request` plus the
/// current audio and installs the request's thread-count override on the decode
/// thread.
pub(crate) fn build_streaming_driver<E, FDecode>(
    executor: E,
    executor_id: &'static str,
    adapter_id: &'static str,
    request: &GgmlAsrStreamingSessionRequest,
    tuning: StreamingPartialTuning,
    decode: FDecode,
) -> Box<dyn GgmlAsrStreamingTranscriptDriver>
where
    E: Clone + Send + 'static,
    FDecode: Fn(
            &E,
            &GgmlAsrExecutionViewRequest,
        ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError>
        + Send
        + 'static,
{
    let session_suffix = &request.session_context.session_id.0;
    let utterance_id = format!("utt_{session_suffix}");
    let segment_id = format!("seg_{session_suffix}");
    let partial_results = request.session_config.partial_results;
    let partial_floor_ms = request
        .session_config
        .partial_floor_ms(tuning.min_partial_interval_ms);

    // Clone the shared request fields once; each driver closure rebuilds the
    // per-decode request from them plus the (windowed) prepared audio.
    let execution_services = std::sync::Arc::clone(&request.execution_services);
    let decode_execution_services = std::sync::Arc::clone(&request.execution_services);
    let resident_decoder_state = request.decoder_state.clone();
    let window_ms =
        resident_decoder_state
            .invocation_envelope()
            .map_or(tuning.window_ms, |envelope| {
                tuning
                    .window_ms
                    .min((envelope.max_samples() / SAMPLES_PER_MS_16KHZ) as u64)
            });
    let verified_pack = request.verified_pack.clone();
    let selected_family = request.selected_family.clone();
    let request_options = request.request_options.clone();
    let inference_threads = request_options.inference_threads;
    let backend_preference = request.backend_preference;
    // Resolved once for the whole session (this is a `Copy` value carried on
    // the session request, not a thread-local): every per-frame request this
    // driver builds for the life of the session copies it in directly.
    let resolved_runtime = request.resolved_runtime;
    let decode_execution_lane = request.execution_lane.clone();
    let frame_execution_context = request.per_frame_execution_context(
        "per-frame streaming decode has no independent cancel/pause surface; the live session \
         ends when its caller drops it",
    );
    let partial_granularity = crate::arch::streaming_partial_granularity_for_model_architecture(
        request.selected_family.model_architecture,
    );
    let make_request = move |audio: &GgmlAsrPreparedAudioView<'static>,
                             partial_prompt: Option<&str>|
          -> Result<
        GgmlAsrExecutionViewRequest<'static>,
        GgmlAsrExecutionError,
    > {
        let mut request_options = request_options.clone();
        if let Some(prompt) =
            merge_partial_prompt(request_options.prompt.as_deref(), partial_prompt)
        {
            request_options.prompt = Some(prompt);
            request_options.prompt_token_ids = None;
        }
        let clipped_audio;
        let audio = match resident_decoder_state.invocation_envelope() {
            Some(envelope) => {
                match clip_streaming_audio_to_max_samples(audio, envelope.max_samples()) {
                    Some(clipped) => {
                        clipped_audio = clipped;
                        &clipped_audio
                    }
                    None => audio,
                }
            }
            None => audio,
        };
        let decoder_state = match resident_decoder_state.invocation_envelope() {
            None => resident_decoder_state.clone(),
            Some(envelope) => {
                let preflight = verified_pack.preflight();
                let planning_input = crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput::for_streaming_decode_view(
                    preflight,
                    audio,
                    envelope,
                    &request_options,
                    resolved_runtime.backend(),
                )
                .map_err(|error| {
                    GgmlAsrExecutionError::executor_failed(executor_id, adapter_id, error.to_string())
                })?;
                execution_services
                    .streaming_dispatch()
                    .replan_streaming_decoder_state(&selected_family, &planning_input)?
                    .with_resident_demands_from(&resident_decoder_state)
                    .map_err(|error| {
                        GgmlAsrExecutionError::executor_failed(
                            executor_id,
                            adapter_id,
                            error.to_string(),
                        )
                    })?
            }
        };
        Ok(GgmlAsrExecutionViewRequest {
            execution_services: std::sync::Arc::clone(&execution_services),
            decoder_state,
            verified_pack: verified_pack.clone(),
            selected_family: selected_family.clone(),
            prepared_audio: audio.clone(),
            request_options,
            backend_preference,
            resolved_runtime,
            // Per-frame streaming partials/finals have no client-visible
            // transcription id and no cancel/pause control surface today --
            // an uncancellable context is a real, well-formed context that
            // simply has no other holder, not an omitted one.
            execution_context: {
                // Snapshot Poll is synchronous: the websocket only sees events after
                // greedy returns. Installing a per-token observer here would collect
                // one prefix per token and fan them out as transcript.partials, which
                // trips Native ASR `max_queued_events` (64) and kills the live session.
                // The completed window text below is the one overlay this driver emits.
                std::sync::Arc::clone(&frame_execution_context)
            },
        })
    };

    let transcribe = Box::new(
        move |audio: &GgmlAsrPreparedAudioView<'static>,
              partial_prompt: Option<&str>,
              _kind: StreamingDecodeKind| {
            let _execution_scope =
                crate::models::native_execution_services::install_native_execution_services(
                    decode_execution_services.as_ref(),
                );
            let _resolved_lane =
                crate::models::native_execution_services::install_resolved_execution_lane(
                    decode_execution_lane.clone(),
                );
            let _thread_override = install_request_inference_threads_override(inference_threads);
            // This direct family call bypasses dispatch, so reinstall the
            // immutable lane itself above. Installing the coarse request
            // preference here would lose the selected physical device.
            let transcription = decode(&executor, &make_request(audio, partial_prompt)?)
                .map(|result| result.transcription)?;
            Ok(StreamingDecodeOutput { transcription })
        },
    );
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        executor_id,
        adapter_id,
        utterance_id,
        segment_id,
        1,
        transcribe,
    )
    .with_partial_results(partial_results)
    .with_partial_cadence(partial_floor_ms)
    .with_first_partial_audio_ms(u64::from(tuning.first_partial_audio_ms))
    .with_partial_window_ms(window_ms)
    .with_partial_prompt_tail_words(tuning.partial_prompt_tail_words())
    .with_partial_granularity(partial_granularity);
    if let Some(minimum_encodable_samples) = tuning.minimum_encodable_samples() {
        driver = driver.with_minimum_encodable_samples(minimum_encodable_samples);
    }
    Box::new(driver)
}

/// Shared `start_streaming_session` body for the seq2seq GGML families
/// (qwen / cohere / whisper / moonshine): validate the requested adapter, build the
/// re-decode streaming driver, and wrap it in a session. Only `family_label`, the
/// ids, the tuning profile, and the decode fn differ per family.
pub(crate) fn build_seq2seq_streaming_session<E, FDecode>(
    executor: E,
    executor_id: &'static str,
    adapter_id: &'static str,
    family_label: &str,
    request: &GgmlAsrStreamingSessionRequest,
    tuning: StreamingPartialTuning,
    decode: FDecode,
) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError>
where
    E: Clone + Send + 'static,
    FDecode: Fn(
            &E,
            &GgmlAsrExecutionViewRequest,
        ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError>
        + Send
        + 'static,
{
    if request.selected_family.adapter_id != adapter_id {
        return Err(GgmlAsrExecutionError::ExecutorFailed {
            executor_id,
            adapter_id: request.selected_family.adapter_id,
            reason: format!(
                "{family_label} streaming executor requires adapter '{adapter_id}', got '{}'",
                request.selected_family.adapter_id
            ),
        });
    }
    let driver = build_streaming_driver(executor, executor_id, adapter_id, request, tuning, decode);
    let session = GgmlAsrStreamingTranscriptSession::new(executor_id, request, driver)?;
    Ok(Box::new(session))
}

/// Decode audio for a streaming display snapshot, a committed segment, or warm-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamingDecodeKind {
    Partial,
    Final,
    WarmUp,
}

pub(crate) struct StreamingDecodeOutput {
    transcription: Transcription,
}

type StreamingTranscriber = dyn FnMut(
        &GgmlAsrPreparedAudioView<'static>,
        Option<&str>,
        StreamingDecodeKind,
    ) -> Result<StreamingDecodeOutput, GgmlAsrExecutionError>
    + Send;

fn merge_partial_prompt(base_prompt: Option<&str>, partial_prompt: Option<&str>) -> Option<String> {
    let partial = partial_prompt
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())?;
    let Some(base) = base_prompt
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
    else {
        return Some(partial.to_string());
    };
    Some(format!("{base}\n{partial}"))
}

fn audio_with_endpoint_silence(
    audio: &GgmlAsrPreparedAudioView<'static>,
    silence_ms: u64,
) -> GgmlAsrPreparedAudioView<'static> {
    let extra = (silence_ms as usize).saturating_mul(SAMPLES_PER_MS_16KHZ);
    let mut samples = audio.samples_f32.to_vec();
    samples.resize(samples.len().saturating_add(extra), 0.0);
    GgmlAsrPreparedAudioView::mono_16khz(samples)
}

/// Keep the trailing `max_samples` when a live Poll outgrows the resident
/// invocation envelope. `None` means the buffer already fits.
fn clip_streaming_audio_to_max_samples(
    audio: &GgmlAsrPreparedAudioView<'static>,
    max_samples: usize,
) -> Option<GgmlAsrPreparedAudioView<'static>> {
    let len = audio.samples_f32.len();
    if len <= max_samples {
        return None;
    }
    Some(GgmlAsrPreparedAudioView::mono_16khz(
        audio.samples_f32[len - max_samples..].to_vec(),
    ))
}

/// A PARTIAL decode that covered the WHOLE current buffer, kept so a terminal
/// finalize over an unchanged buffer can reuse it instead of re-running the
/// byte-identical full-buffer decode. Reuse is only taken when the buffer's
/// (start, end, sample-count) coverage AND the decode prompt still match, so
/// the reused text is exactly what `decode_full_buffer` would recompute over
/// the same samples with the same prompt through the same deterministic
/// executor. Any new audio or a drain changes the coverage and forces the full
/// re-decode fallback, so parity with the offline batch is never at risk.
#[derive(Debug, Clone)]
struct FinalizeReuse {
    start_ms: Option<u64>,
    end_ms: Option<u64>,
    sample_count: usize,
    prompt: Option<String>,
    raw_text: String,
}

pub(crate) struct IncrementalStreamingTranscriptDriver {
    executor_id: &'static str,
    adapter_id: &'static str,
    utterance_id_prefix: String,
    segment_id_prefix: String,
    utterance_index: u64,
    /// Monotonic per-segment counter. Each finalized sentence segment (and each new
    /// utterance) advances it so every emitted segment gets a unique `segment_id`.
    segment_index: u64,
    buffer: GgmlStreamingAudioBuffer,
    commit_scan: CommitPauseScan,
    pending_pause: Option<PendingPause>,
    last_uncommitted_probe: Option<usize>,
    transcribe: Box<StreamingTranscriber>,
    partial_results: bool,
    cadence: PartialDecodeCadence,
    partial_floor_ms: u64,
    first_partial_audio_ms: u64,
    revisions: TranscriptRevisions,
    /// Safety ceiling on the display-only decode span (ms).
    window_ms: u64,
    /// Last finalized segment text, used only as the optional decode prompt for
    /// families that opt into prompt conditioning. No live transcript state is
    /// accumulated across re-decodes (that is what caused boundary drift).
    prompt_context: String,
    partial_prompt_tail_words: Option<usize>,
    /// Fewest raw samples the family's encoder can turn into at least one
    /// output frame (see `StreamingPartialTuning::minimum_encodable_samples`).
    /// Below this floor, `poll_updates`/`finish_updates` skip the decode call
    /// and return a clean empty result instead of attempting a decode the
    /// encoder cannot run: a too-short trailing window (e.g. a very brief
    /// press-to-talk) is normal usage, not an error.
    minimum_encodable_samples: Option<usize>,
    /// Cached whole-buffer PARTIAL decode reused by an unchanged terminal
    /// finalize (see [`FinalizeReuse`]).
    finalize_reuse: Option<FinalizeReuse>,
    /// How this family's incomplete windows produce partials. Drives the
    /// utterance-complete endpoint-silence hint; FINAL never consults it for
    /// audio contents.
    partial_granularity: StreamingPartialGranularity,
}

impl IncrementalStreamingTranscriptDriver {
    pub(crate) fn new(
        executor_id: &'static str,
        adapter_id: &'static str,
        utterance_id: impl Into<String>,
        segment_id: impl Into<String>,
        first_revision: u64,
        transcribe: Box<StreamingTranscriber>,
    ) -> Self {
        let mut driver = Self {
            executor_id,
            adapter_id,
            utterance_id_prefix: String::new(),
            segment_id_prefix: String::new(),
            utterance_index: 1,
            segment_index: 1,
            buffer: GgmlStreamingAudioBuffer::default(),
            commit_scan: CommitPauseScan::default(),
            pending_pause: None,
            last_uncommitted_probe: None,
            transcribe,
            partial_results: true,
            cadence: PartialDecodeCadence::every_frame(),
            partial_floor_ms: 0,
            first_partial_audio_ms: 0,
            revisions: TranscriptRevisions::new(
                utterance_id.into(),
                segment_id.into(),
                first_revision,
            ),
            window_ms: DEFAULT_TOKEN_INCREMENTAL_WINDOW_MS,
            prompt_context: String::new(),
            partial_prompt_tail_words: None,
            minimum_encodable_samples: None,
            finalize_reuse: None,
            partial_granularity: StreamingPartialGranularity::RevisableSnapshot,
        };
        driver.utterance_id_prefix = driver.revisions.utterance_id.clone();
        driver.segment_id_prefix = driver.revisions.segment_id.clone();
        driver
    }

    pub(crate) fn with_partial_results(mut self, partial_results: bool) -> Self {
        self.partial_results = partial_results;
        self
    }

    pub(crate) fn with_partial_cadence(mut self, min_partial_interval_ms: u64) -> Self {
        self.partial_floor_ms = min_partial_interval_ms;
        self.cadence = self.new_cadence();
        self
    }

    pub(crate) fn with_first_partial_audio_ms(mut self, first_partial_audio_ms: u64) -> Self {
        self.first_partial_audio_ms = first_partial_audio_ms;
        self.cadence = self.new_cadence();
        self
    }

    /// Bound each PARTIAL decode to the trailing `window_ms` of audio. Turns the
    /// unbounded O(buffer²)-over-an-utterance partial cost into O(window) per tick;
    /// the FINAL is unaffected (full buffer).
    pub(crate) fn with_partial_window_ms(mut self, window_ms: u64) -> Self {
        self.window_ms = window_ms.max(1);
        self
    }

    pub(crate) fn with_partial_prompt_tail_words(mut self, tail_words: Option<usize>) -> Self {
        self.partial_prompt_tail_words = tail_words.filter(|words| *words > 0);
        self
    }

    /// See the field doc on `minimum_encodable_samples`.
    pub(crate) fn with_minimum_encodable_samples(mut self, samples: usize) -> Self {
        self.minimum_encodable_samples = Some(samples);
        self
    }

    pub(crate) fn with_partial_granularity(
        mut self,
        partial_granularity: StreamingPartialGranularity,
    ) -> Self {
        self.partial_granularity = partial_granularity;
        self
    }

    /// Whether the current buffer has fewer samples than the family's encoder
    /// can turn into output (a no-op / `None` floor never blocks a decode).
    fn buffer_below_minimum_encodable_samples(&self) -> bool {
        self.minimum_encodable_samples
            .is_some_and(|minimum| self.buffer.sample_count() < minimum)
    }

    fn new_cadence(&self) -> PartialDecodeCadence {
        PartialDecodeCadence::with_floor_ms(self.partial_floor_ms)
            .with_first_decode_min_audio_ms(self.first_partial_audio_ms)
    }

    fn hard_cap_samples(&self) -> usize {
        let window = (self.window_ms as usize).saturating_mul(SAMPLES_PER_MS_16KHZ);
        let margin = (window / 10).clamp(SAMPLES_PER_MS_16KHZ, 1_000 * SAMPLES_PER_MS_16KHZ);
        window.saturating_sub(margin).max(SAMPLES_PER_MS_16KHZ)
    }

    fn driver_failed(&self, reason: impl Into<String>) -> GgmlAsrExecutionError {
        GgmlAsrExecutionError::ExecutorFailed {
            executor_id: self.executor_id,
            adapter_id: self.adapter_id,
            reason: reason.into(),
        }
    }

    fn map_timeline_error(&self, error: FrameTimelineError) -> GgmlAsrExecutionError {
        self.driver_failed(error.to_string())
    }

    /// Decode whatever audio remains in the buffer (the current trailing segment).
    /// Used for the FINAL. `prompt` carries the same committed-prefix context the
    /// segment's partials used, so the FINAL stays consistent with the last partial.
    fn decode_full_buffer(
        &mut self,
        prompt: Option<&str>,
    ) -> Result<Transcription, GgmlAsrExecutionError> {
        let audio = self.buffer.prepared_audio_snapshot();
        Ok((self.transcribe)(&audio, prompt, StreamingDecodeKind::Final)?.transcription)
    }

    fn decode_warm_up_silence(&mut self) -> Result<(), GgmlAsrExecutionError> {
        let audio = GgmlAsrPreparedAudioView::mono_16khz(vec![
            0.0;
            STREAMING_WARM_UP_AUDIO_MS
                * SAMPLES_PER_MS_16KHZ
        ]);
        let _ = (self.transcribe)(&audio, None, StreamingDecodeKind::WarmUp)?;
        Ok(())
    }

    fn poll_with_elapsed_ms(
        &mut self,
        elapsed_ms: impl FnOnce(Instant) -> u64,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        let commits = self.settle_audio_prefixes()?;
        if !commits.is_empty() {
            return Ok(commits);
        }
        if !self.partial_results
            || self.revisions.final_emitted
            || self.buffer.is_empty()
            || self.buffer_below_minimum_encodable_samples()
        {
            return Ok(Vec::new());
        }
        let audio_end_ms = self.buffer.end_ms().unwrap_or(0);
        if !self.cadence.should_decode(audio_end_ms) {
            return Ok(Vec::new());
        }
        let started = Instant::now();
        let updates = self.decode_display_window()?;
        self.cadence
            .record_decode(audio_end_ms, elapsed_ms(started));
        Ok(updates)
    }

    fn reset_current_utterance(&mut self) {
        self.buffer.clear();
        self.commit_scan = CommitPauseScan::default();
        self.pending_pause = None;
        self.last_uncommitted_probe = None;
        self.revisions.reset_utterance();
        self.cadence = self.new_cadence();
        self.prompt_context.clear();
        self.finalize_reuse = None;
        self.utterance_index = self.utterance_index.saturating_add(1);
        self.revisions.utterance_id =
            format!("{}_{:06}", self.utterance_id_prefix, self.utterance_index);
        self.segment_index = self.segment_index.saturating_add(1);
        self.revisions.segment_id = format!("{}_{:06}", self.segment_id_prefix, self.segment_index);
    }

    /// Emit a settled prefix as a finalized caption segment with its own
    /// `segment_id`. Does NOT set `final_emitted` — the utterance continues; only
    /// `finish_updates` ends it. The caller drains the finalized audio from the
    /// buffer after the last cut.
    fn emit_segment_final(
        &mut self,
        text: &str,
        start_ms: u64,
        end_ms: u64,
    ) -> Option<GgmlAsrStreamingTranscriptUpdate> {
        if text.is_empty() {
            return None;
        }
        let text = text.to_owned();
        let update = self.revisions.update(text.clone(), start_ms, end_ms);
        // The finalized prefix becomes the decode prompt context for continuity.
        self.prompt_context = text;
        self.revisions.last_text = None;
        self.segment_index = self.segment_index.saturating_add(1);
        self.revisions.segment_id = format!("{}_{:06}", self.segment_id_prefix, self.segment_index);
        Some(GgmlAsrStreamingTranscriptUpdate::final_(update))
    }

    /// The cached whole-buffer PARTIAL decode text, iff it still exactly
    /// describes the current buffer coverage and finalize prompt. When it does,
    /// reusing it is byte-identical to re-running `decode_full_buffer` (same
    /// samples, same prompt, same deterministic executor), so a terminal
    /// finalize can skip the redundant full re-decode. The cache is single-use
    /// per finalize, so it is taken whether or not it matches.
    fn take_reusable_finalize_text(&mut self, prompt: Option<&str>) -> Option<String> {
        let cache = self.finalize_reuse.take()?;
        (cache.start_ms == self.buffer.start_ms()
            && cache.end_ms == self.buffer.end_ms()
            && cache.sample_count == self.buffer.sample_count()
            && cache.prompt.as_deref() == prompt)
            .then_some(cache.raw_text)
    }

    /// Last finalized segment as the optional decode prompt (for families that opt
    /// into prompt conditioning); gives continuity across cuts without
    /// accumulating any live state.
    fn partial_prompt_tail(&self) -> Option<String> {
        let tail_words = self.partial_prompt_tail_words?;
        let context = self.prompt_context.trim();
        if context.is_empty() {
            return None;
        }
        let words: Vec<&str> = context.split_whitespace().collect();
        let start = words.len().saturating_sub(tail_words);
        let tail = words[start..].join(" ");
        let mut byte_start = tail.len().saturating_sub(STREAMING_PROMPT_TAIL_TOKEN_LIMIT);
        while !tail.is_char_boundary(byte_start) {
            byte_start += 1;
        }
        Some(tail[byte_start..].to_owned())
    }

    fn decode_display_window(
        &mut self,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        let audio = self.buffer.prepared_audio_window(self.window_ms);
        let spans_whole_buffer = audio.samples_f32.len() == self.buffer.sample_count();
        let used_endpoint_hint = self.partial_granularity.allows_partial_endpoint_hint();
        let audio = if used_endpoint_hint {
            audio_with_endpoint_silence(&audio, UTTERANCE_COMPLETE_PARTIAL_ENDPOINT_SILENCE_MS)
        } else {
            audio
        };
        let prompt = self.partial_prompt_tail();
        let output = (self.transcribe)(&audio, prompt.as_deref(), StreamingDecodeKind::Partial)?;
        let raw_text = output.transcription.text;
        // Only cache a decode of the exact, unpadded PCM used by finish.
        self.finalize_reuse = (spans_whole_buffer && !used_endpoint_hint).then(|| FinalizeReuse {
            start_ms: self.buffer.start_ms(),
            end_ms: self.buffer.end_ms(),
            sample_count: self.buffer.sample_count(),
            prompt,
            raw_text: raw_text.trim().to_owned(),
        });
        Ok(self
            .revisions
            .emit(&self.buffer, &raw_text, false)
            .into_iter()
            .collect())
    }

    fn settle_audio_prefixes(
        &mut self,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        if self.revisions.final_emitted {
            return Ok(Vec::new());
        }
        let mut updates = Vec::new();
        // Leave 10%, capped at one second, for frame-size and planning margins.
        let cap = self.hard_cap_samples();
        loop {
            let available = self.buffer.sample_count().min(cap);
            let mut pending = self.pending_pause.take().or_else(|| {
                self.commit_scan
                    .next_cut(&self.buffer.samples()[..available])
                    .map(PendingPause::new)
            });
            if !self.partial_results && pending.as_ref().is_some_and(|p| p.cut < MIN_COMMIT_SAMPLES)
            {
                continue;
            }
            let minimum = self.minimum_encodable_samples.unwrap_or(0);
            let short_tail = pending.as_mut().is_some_and(|p| {
                if p.cut < MIN_COMMIT_SAMPLES {
                    // Evaluate the early candidate only through the 12-second
                    // boundary, even when polling is sparse. Otherwise an old
                    // unresolved pause can hide a later long-segment pause.
                    let horizon = self.buffer.sample_count().min(MIN_COMMIT_SAMPLES);
                    p.update_speech(
                        &self.buffer.samples()[..horizon],
                        self.commit_scan.peak_power,
                    );
                    horizon - p.cut < minimum.max(SENTENCE_LOOKAHEAD_SAMPLES)
                        || p.speech < SENTENCE_FOLLOWING_SPEECH_SAMPLES
                } else {
                    self.buffer.sample_count() - p.cut < minimum
                }
            });
            if short_tail
                && self.buffer.sample_count() >= MIN_COMMIT_SAMPLES
                && pending.as_ref().is_some_and(|p| p.cut < MIN_COMMIT_SAMPLES)
            {
                continue;
            }
            if short_tail && self.buffer.sample_count() < cap {
                self.pending_pause = pending;
                break;
            }
            let forced = (pending.is_none() || short_tail) && self.buffer.sample_count() >= cap;
            let cut = match pending {
                Some(p) if !short_tail => p.cut,
                _ if forced => {
                    let minimum = self
                        .minimum_encodable_samples
                        .unwrap_or(0)
                        .div_ceil(SAMPLES_PER_MS_16KHZ)
                        * SAMPLES_PER_MS_16KHZ;
                    fallback_cut(self.buffer.samples(), cap, minimum).ok_or_else(|| {
                        self.driver_failed("streaming window cannot retain the encoder minimum on both sides of a cut")
                    })?
                }
                _ => break,
            };
            if !forced
                && cut < MIN_COMMIT_SAMPLES
                && self.last_uncommitted_probe.is_some_and(|last| {
                    cut.saturating_sub(last) < UNCOMMITTED_PROBE_INTERVAL_SAMPLES
                })
            {
                continue;
            }
            if self.minimum_encodable_samples.is_some_and(|min| cut < min) {
                if forced {
                    return Err(
                        self.driver_failed("streaming window is shorter than the encoder minimum")
                    );
                }
                continue;
            }
            let audio = self.buffer.prepared_audio_prefix(cut);
            let prompt = self.partial_prompt_tail();
            let started = Instant::now();
            let text = (self.transcribe)(&audio, prompt.as_deref(), StreamingDecodeKind::Final)?
                .transcription
                .text;
            // This decode substitutes for a display refresh at this poll;
            // its cost never feeds the acoustic scan or changes any cut.
            self.cadence.record_decode(
                self.buffer.end_ms().unwrap_or(0),
                started.elapsed().as_millis() as u64,
            );
            let text = text.trim();
            let sentence_end = text
                .chars()
                .last()
                .is_some_and(|c| matches!(c, '.' | '!' | '?' | '。' | '！' | '？'));
            if !forced && cut < MIN_COMMIT_SAMPLES && !sentence_end {
                self.last_uncommitted_probe = Some(cut);
                continue;
            }
            let start_ms = self.buffer.start_ms().unwrap_or(0);
            let end_ms = start_ms + (cut / SAMPLES_PER_MS_16KHZ) as u64;
            if let Some(update) = self.emit_segment_final(text, start_ms, end_ms) {
                updates.push(update);
            }
            // Even an empty transcription decoded this prefix and must not pin
            // the buffer forever (e.g. continuous silence with VAD disabled).
            self.buffer.drain_before(end_ms);
            self.finalize_reuse = None;
            self.commit_scan = CommitPauseScan::default();
            self.pending_pause = None;
            self.last_uncommitted_probe = None;
        }
        Ok(updates)
    }
}

impl GgmlAsrStreamingTranscriptDriver for IncrementalStreamingTranscriptDriver {
    fn warm_up(&mut self) -> Result<(), GgmlAsrExecutionError> {
        self.decode_warm_up_silence()
    }

    fn reset_utterance(&mut self) -> Result<(), GgmlAsrExecutionError> {
        self.reset_current_utterance();
        Ok(())
    }

    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        self.buffer
            .push_frame(frame)
            .map_err(|error| self.map_timeline_error(error))?;
        // Polling is optional, so enforce the bound on input as well.
        if self.buffer.sample_count() >= self.hard_cap_samples() {
            self.settle_audio_prefixes()
        } else {
            Ok(Vec::new())
        }
    }

    fn poll_updates(
        &mut self,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        self.poll_with_elapsed_ms(|started| started.elapsed().as_millis() as u64)
    }

    fn settle_segments(
        &mut self,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        self.settle_audio_prefixes()
    }

    fn flush_updates(
        &mut self,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        self.finish_updates()
    }

    fn promote_pending_partial(&self) -> bool {
        // An empty final cannot be replaced with an arbitrary prior snapshot.
        false
    }

    fn finish_updates(
        &mut self,
    ) -> Result<Vec<GgmlAsrStreamingTranscriptUpdate>, GgmlAsrExecutionError> {
        if self.revisions.final_emitted {
            return Ok(Vec::new());
        }
        // In production a fixed encoder floor prevents both partial and final
        // decodes below it. Draining a prefix also clears its display text.
        if self.buffer.is_empty() || self.buffer_below_minimum_encodable_samples() {
            self.revisions.final_emitted = true;
            return Ok(Vec::new());
        }
        // The FINAL decodes whatever audio remains in the buffer — i.e. the current
        // (still-uncut) trailing segment, since earlier sentences were already
        // finalized and their audio drained. It reuses the same prompt context the
        // segment's partials used, so the FINAL is consistent with the last partial.
        let prompt = self.partial_prompt_tail();
        // Fast path: if the last whole-buffer PARTIAL decode still describes the
        // exact current buffer + prompt, its result IS what `decode_full_buffer`
        // would recompute, so reuse it and skip the redundant full re-decode.
        // Otherwise (new tail audio, a drain, or a prompt change) fall back to the
        // full re-decode, which keeps the terminal FINAL byte-identical to batch.
        let raw_text = match self.take_reusable_finalize_text(prompt.as_deref()) {
            Some(cached) => cached,
            None => self
                .decode_full_buffer(prompt.as_deref())?
                .text
                .trim()
                .to_string(),
        };
        let update = self.revisions.emit(&self.buffer, &raw_text, true);
        self.revisions.final_emitted = true;
        Ok(update.into_iter().collect())
    }
}

#[cfg(test)]
mod pause_tests;

#[cfg(test)]
mod tests {
    use std::{
        collections::VecDeque,
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use super::*;
    use crate::{RealtimeAudioFormat, Segment};

    fn frame(seq: u64, start_ms: u64) -> RealtimeAudioFrame {
        RealtimeAudioFrame::new(
            seq,
            start_ms,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            vec![1; 320],
        )
        .unwrap()
    }

    fn transcription(text: &str) -> Transcription {
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: text.to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 0.02,
                text: text.to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            longform: None,
            language: None,
            ..Default::default()
        }
    }

    fn text_only_transcription(text: &str) -> Transcription {
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: text.to_string(),
            segments: Vec::new(),
            longform: None,
            language: None,
            ..Default::default()
        }
    }

    fn decode_ok(
        transcription: Transcription,
    ) -> Result<StreamingDecodeOutput, GgmlAsrExecutionError> {
        Ok(StreamingDecodeOutput { transcription })
    }

    /// Build a driver whose streaming decode returns scripted text per tick.
    fn driver(script: VecDeque<&'static str>) -> IncrementalStreamingTranscriptDriver {
        let mut script = script;
        IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_tok",
            "seg_tok",
            10,
            Box::new(move |audio, _prompt, _kind| {
                assert!(!audio.samples_f32.is_empty());
                let text = script.pop_front().unwrap_or("");
                decode_ok(transcription(text))
            }),
        )
    }

    fn text_of(update: &GgmlAsrStreamingTranscriptUpdate) -> (&str, u64, bool) {
        match update {
            GgmlAsrStreamingTranscriptUpdate::Partial(u) => (&u.text, u.revision, false),
            GgmlAsrStreamingTranscriptUpdate::Final(u) => (&u.text, u.revision, true),
        }
    }

    #[test]
    fn warm_up_decodes_silence_without_touching_the_live_buffer() {
        let calls = Arc::new(AtomicUsize::new(0));
        let sample_lengths = Arc::new(Mutex::new(Vec::new()));
        let calls_for_decode = Arc::clone(&calls);
        let lengths_for_decode = Arc::clone(&sample_lengths);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_warm",
            "seg_warm",
            1,
            Box::new(move |audio, _prompt, _kind| {
                calls_for_decode.fetch_add(1, Ordering::SeqCst);
                lengths_for_decode
                    .lock()
                    .expect("sample length mutex poisoned")
                    .push(audio.samples_f32.len());
                decode_ok(transcription("ignored warm text"))
            }),
        );

        driver.warm_up().unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            *sample_lengths.lock().expect("sample length mutex poisoned"),
            vec![16_000]
        );
        assert_eq!(driver.buffer.sample_count(), 0);
        assert!(driver.revisions.last_text.is_none());
    }

    /// A windowed driver whose decode returns one word per 20 ms of the audio it is
    /// given (`w0 w1 …`), with timestamps — modelling a real windowed re-decode.
    fn windowed_transcription(audio: &GgmlAsrPreparedAudioView) -> Transcription {
        let dur_ms = (audio.samples_f32.len() / 16) as u64;
        let n = (dur_ms / 20) as usize;
        let start_word = (audio.samples_f32[0] * 32768.0).round() as usize - 1;
        let words: Vec<crate::WordTimestamp> = (0..n)
            .map(|i| crate::WordTimestamp {
                word: format!("w{}", start_word + i),
                start: (i as f32) * 0.02,
                end: ((i + 1) as f32) * 0.02,
                confidence: None,
            })
            .collect();
        let text = words
            .iter()
            .map(|w| w.word.clone())
            .collect::<Vec<_>>()
            .join(" ");
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: text.clone(),
            segments: vec![Segment {
                start: 0.0,
                end: dur_ms as f32 / 1000.0,
                text,
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words,
            }],
            longform: None,
            language: None,
            ..Default::default()
        }
    }

    fn windowed_driver(window_ms: u64) -> IncrementalStreamingTranscriptDriver {
        IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_win",
            "seg_win",
            0,
            // Model a real windowed re-decode: emit one word per 20 ms of the window
            // it is handed, named by ABSOLUTE index. `vframe` encodes the absolute
            // frame index in the sample value, so a window starting at a moved anchor
            // still produces stable absolute word names (w0 w1 …) — exactly what a
            // real model would, giving a deterministic, reproducible decode to test
            // the proportional time-stability segmentation against.
            Box::new(|audio, _prompt, _kind| decode_ok(windowed_transcription(audio))),
        )
        .with_partial_window_ms(window_ms)
    }

    /// A 20 ms frame whose sample value encodes its absolute index (start_ms/20 + 1),
    /// so a windowed decode can recover which absolute word the window starts at.
    fn vframe(seq: u64, start_ms: u64) -> RealtimeAudioFrame {
        let value = (start_ms / 20 + 1) as i16;
        RealtimeAudioFrame::new(
            seq,
            start_ms,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            vec![value; 320],
        )
        .unwrap()
    }

    #[test]
    fn windowed_partials_commit_settled_words_monotonically() {
        // With a full-buffer window the partial is the whole current decode each
        // tick, so it grows monotonically as new audio is appended.
        let mut driver = windowed_driver(30_000);
        let texts: Vec<String> = (1..=4)
            .flat_map(|i| {
                driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
                driver
                    .poll_updates()
                    .unwrap()
                    .into_iter()
                    .map(|u| text_of(&u).0.to_string())
            })
            .collect();

        // Partials grow monotonically; older words become the committed prefix.
        assert_eq!(texts, vec!["w0", "w0 w1", "w0 w1 w2", "w0 w1 w2 w3"]);

        // The FINAL re-decodes the whole buffer (byte-identical to offline).
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("w0 w1 w2 w3", 4, true));
    }

    #[test]
    fn partial_prompt_stays_empty_until_a_segment_finalizes_and_final_is_unprompted() {
        // The decode prompt now derives from the last FINALIZED segment, not a
        // live committed tail. This mock has no sentence punctuation, so no segment
        // finalizes and every decode (partials + final) is unprompted.
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let prompts_for_decode = Arc::clone(&prompts);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_prompt",
            "seg_prompt",
            0,
            Box::new(move |audio, prompt, _kind| {
                prompts_for_decode
                    .lock()
                    .expect("prompt mutex poisoned")
                    .push(prompt.map(str::to_string));
                decode_ok(windowed_transcription(audio))
            }),
        )
        // Keep this prompt-only fixture below the forced-commit window.
        .with_partial_window_ms(1_000)
        .with_partial_prompt_tail_words(Some(STREAMING_PARTIAL_PROMPT_TAIL_WORDS));

        for i in 1..=3 {
            driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
            let _ = driver.poll_updates().unwrap();
        }
        // Exercise the terminal decode rather than its unchanged-snapshot cache.
        driver.finalize_reuse = None;
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("w0 w1 w2", 3, true));

        assert_eq!(
            *prompts.lock().expect("prompt mutex poisoned"),
            vec![None, None, None, None]
        );
    }

    #[test]
    fn partial_prompt_is_disabled_unless_family_opts_in() {
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let prompts_for_decode = Arc::clone(&prompts);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_no_prompt",
            "seg_no_prompt",
            0,
            Box::new(move |audio, prompt, _kind| {
                prompts_for_decode
                    .lock()
                    .expect("prompt mutex poisoned")
                    .push(prompt.map(str::to_string));
                decode_ok(windowed_transcription(audio))
            }),
        )
        .with_partial_window_ms(1_000);

        for i in 1..=3 {
            driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
            let _ = driver.poll_updates().unwrap();
        }

        assert_eq!(
            *prompts.lock().expect("prompt mutex poisoned"),
            vec![None, None, None]
        );
    }

    #[test]
    fn text_only_partial_transcriptions_are_segmented_for_streaming_updates() {
        let mut script = VecDeque::from(["hello", "hello world"]);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_text_only",
            "seg_text_only",
            0,
            Box::new(move |_audio, _prompt, _kind| {
                let text = script.pop_front().unwrap_or("");
                decode_ok(text_only_transcription(text))
            }),
        )
        .with_partial_window_ms(2_000);

        driver.push_audio(frame(1, 0)).unwrap();
        let first = driver.poll_updates().unwrap();
        assert_eq!(text_of(&first[0]), ("hello", 0, false));

        driver.push_audio(frame(2, 20)).unwrap();
        let second = driver.poll_updates().unwrap();
        assert_eq!(text_of(&second[0]), ("hello world", 1, false));
    }

    #[test]
    fn cadence_throttles_windowed_partial_decodes_but_always_emits_final() {
        let mut driver = windowed_driver(30_000).with_partial_cadence(60);

        driver.push_audio(vframe(1, 0)).unwrap();
        let cold = driver.poll_updates().unwrap(); // end 20 -> cold start
        assert_eq!(text_of(&cold[0]), ("w0", 0, false));
        driver.push_audio(vframe(2, 20)).unwrap();
        assert!(driver.poll_updates().unwrap().is_empty()); // end 40
        driver.push_audio(vframe(3, 40)).unwrap();
        assert!(driver.poll_updates().unwrap().is_empty()); // end 60
        driver.push_audio(vframe(4, 60)).unwrap();
        let second = driver.poll_updates().unwrap(); // end 80 -> decode
        assert_eq!(text_of(&second[0]), ("w0 w1 w2 w3", 1, false));

        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("w0 w1 w2 w3", 2, true));
    }

    #[test]
    fn reset_utterance_reopens_cold_partial_with_new_ids() {
        let mut driver = windowed_driver(30_000).with_partial_cadence(400);

        driver.push_audio(vframe(1, 0)).unwrap();
        let first_partial = driver.poll_updates().unwrap();
        let first_final = driver.finish_updates().unwrap();
        assert_eq!(text_of(&first_partial[0]), ("w0", 0, false));
        assert_eq!(text_of(&first_final[0]), ("w0", 1, true));
        let first_id = match &first_final[0] {
            GgmlAsrStreamingTranscriptUpdate::Final(update) => {
                (update.utterance_id.clone(), update.segment_id.clone())
            }
            _ => unreachable!("expected final update"),
        };

        driver.reset_utterance().unwrap();
        driver.push_audio(vframe(1, 0)).unwrap();
        let second_partial = driver.poll_updates().unwrap();

        assert_eq!(text_of(&second_partial[0]), ("w0", 2, false));
        let second_id = match &second_partial[0] {
            GgmlAsrStreamingTranscriptUpdate::Partial(update) => {
                (update.utterance_id.clone(), update.segment_id.clone())
            }
            _ => unreachable!("expected partial update"),
        };
        assert_ne!(second_id, first_id);
        assert_eq!(second_id.0.0, "utt_win_000002");
        assert_eq!(second_id.1.0, "seg_win_000002");
    }

    #[test]
    fn disabled_partials_emit_only_the_final() {
        // Partials off: push_audio never decodes, so the single scripted entry is
        // consumed by the FINAL decode in finish_updates.
        let mut driver = driver(VecDeque::from(["final text"])).with_partial_results(false);
        assert!(driver.push_audio(frame(1, 0)).unwrap().is_empty());
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("final text", 10, true));
    }

    /// A windowed driver whose decode counts calls, so a test can prove the
    /// terminal finalize reused a cached whole-buffer PARTIAL instead of
    /// re-decoding. The returned text encodes the absolute window like
    /// `windowed_transcription`, so reuse is verifiably byte-identical to a
    /// fresh decode of the same audio.
    fn counting_windowed_driver(
        window_ms: u64,
        calls: Arc<AtomicUsize>,
    ) -> IncrementalStreamingTranscriptDriver {
        IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_reuse",
            "seg_reuse",
            0,
            Box::new(move |audio, _prompt, _kind| {
                calls.fetch_add(1, Ordering::SeqCst);
                decode_ok(windowed_transcription(audio))
            }),
        )
        .with_partial_window_ms(window_ms)
    }

    #[test]
    fn terminal_finalize_reuses_unchanged_whole_buffer_partial_decode() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut driver = counting_windowed_driver(30_000, Arc::clone(&calls));
        for i in 1..=4 {
            driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
        }
        // One whole-buffer PARTIAL decode; it populates the finalize reuse cache.
        let partial = driver.poll_updates().unwrap();
        assert_eq!(text_of(&partial[0]).0, "w0 w1 w2 w3");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // No new audio: the terminal finalize must reuse the cached decode and
        // NOT call the executor again, yet emit the byte-identical final text.
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("w0 w1 w2 w3", 1, true));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "finalize must reuse the cached whole-buffer decode, not re-decode"
        );
    }

    #[test]
    fn terminal_finalize_redecodes_when_tail_audio_arrived_after_last_partial() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut driver = counting_windowed_driver(30_000, Arc::clone(&calls));
        for i in 1..=4 {
            driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
        }
        let _ = driver.poll_updates().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // A grace-tail frame arrives after the last partial decode: the buffer
        // coverage no longer matches the cache, so finalize must fall back to a
        // full re-decode (parity with batch over the tail-inclusive audio).
        driver.push_audio(vframe(5, 80)).unwrap();
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("w0 w1 w2 w3 w4", 1, true));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "new tail audio must force a full re-decode at finalize"
        );
    }

    #[test]
    fn reused_finalize_text_is_byte_identical_to_a_full_redecode() {
        // Same audio, two drivers: one finalizes via reuse (a partial ran), the
        // other via the full re-decode fallback (partials disabled). The emitted
        // terminal FINAL text must be identical -- the reuse cannot drift from
        // the offline/batch decode.
        let reuse_calls = Arc::new(AtomicUsize::new(0));
        let mut reuse_driver = counting_windowed_driver(30_000, Arc::clone(&reuse_calls));
        for i in 1..=4 {
            reuse_driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
        }
        let _ = reuse_driver.poll_updates().unwrap();
        let reused = reuse_driver.finish_updates().unwrap();
        assert_eq!(reuse_calls.load(Ordering::SeqCst), 1);

        let redecode_calls = Arc::new(AtomicUsize::new(0));
        let mut redecode_driver = counting_windowed_driver(30_000, Arc::clone(&redecode_calls))
            .with_partial_results(false);
        for i in 1..=4 {
            redecode_driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
        }
        let _ = redecode_driver.poll_updates().unwrap();
        let redecoded = redecode_driver.finish_updates().unwrap();
        assert_eq!(redecode_calls.load(Ordering::SeqCst), 1);

        assert_eq!(text_of(&reused[0]).0, text_of(&redecoded[0]).0);
    }

    // --- minimum-encodable-samples short-tail guard -------------------------
    //
    // Regression coverage for the dolphin idle_unload crash: a streaming FINAL
    // (or, defensively, a PARTIAL) over a trailing window shorter than the
    // family's encoder can turn into output must finish cleanly with no
    // decode attempt, not surface an error or crash.

    #[test]
    fn finish_skips_decode_and_returns_empty_below_the_minimum_encodable_samples_floor() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_for_decode = Arc::clone(&calls);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_min_final",
            "seg_min_final",
            0,
            Box::new(move |_audio, _prompt, _kind| {
                calls_for_decode.fetch_add(1, Ordering::SeqCst);
                decode_ok(transcription("should never be reached"))
            }),
        )
        .with_partial_results(false)
        .with_minimum_encodable_samples(1_000);

        // One 20 ms frame is 320 samples, well under the 1,000-sample floor.
        driver.push_audio(frame(0, 0)).unwrap();
        let final_ = driver.finish_updates().unwrap();
        assert!(
            final_.is_empty(),
            "a too-short trailing window must finish with an empty (not erroring) result"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "must not attempt a decode the encoder cannot run"
        );
    }

    #[test]
    fn finish_decodes_normally_once_the_buffer_reaches_the_minimum_encodable_samples_floor() {
        let mut driver = driver(VecDeque::from(["ok"])).with_minimum_encodable_samples(100);
        // frame() pushes 320 samples, at/over the 100-sample floor.
        driver.push_audio(frame(1, 0)).unwrap();
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]).0, "ok");
    }

    #[test]
    fn poll_updates_skips_decode_below_the_minimum_encodable_samples_floor() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut driver = counting_windowed_driver(30_000, Arc::clone(&calls))
            .with_minimum_encodable_samples(1_000);

        // One 20 ms frame is 320 samples, under the floor: poll must not decode.
        driver.push_audio(vframe(1, 0)).unwrap();
        let updates = driver.poll_updates().unwrap();
        assert!(updates.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        // Once enough audio has accumulated, partials resume normally.
        for i in 2..=4 {
            driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
        }
        let updates = driver.poll_updates().unwrap();
        assert_eq!(text_of(&updates[0]).0, "w0 w1 w2 w3");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn no_minimum_encodable_samples_floor_never_blocks_a_decode() {
        // Default (no family opted in): even a single-frame buffer decodes
        // normally, matching every family's behavior before this guard existed.
        let mut driver = driver(VecDeque::from(["ok"]));
        driver.push_audio(frame(1, 0)).unwrap();
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]).0, "ok");
    }

    #[test]
    fn finish_below_the_floor_with_nothing_ever_shown_stays_a_true_no_op() {
        // The empty-buffer and sub-floor short circuits share the same
        // terminal-snapshot helper; when nothing was ever shown (`last_text`
        // is `None`, as in the pre-existing
        // `finish_skips_decode_and_returns_empty_below_the_minimum_encodable_samples_floor`
        // scenario) there is nothing to promote and finish must stay empty.
        let mut driver = counting_windowed_driver(30_000, Arc::new(AtomicUsize::new(0)))
            .with_minimum_encodable_samples(2_000);
        driver.push_audio(vframe(1, 0)).unwrap();
        assert!(driver.revisions.last_text.is_none());

        let final_ = driver.finish_updates().unwrap();
        assert!(final_.is_empty());
        assert!(driver.revisions.final_emitted);
    }

    #[test]
    fn poll_updates_below_the_floor_leaves_an_already_shown_partial_untouched() {
        // Pinning the current (correct) contract: once a PARTIAL has been
        // shown, a later poll tick whose buffer sits below the floor must
        // stay a pure no-op -- it must not re-emit, promote to FINAL, or
        // clear `last_text`. The utterance is still ongoing, so the
        // already-shown partial simply stands until either more audio lifts
        // the buffer back over the floor or the utterance finishes.
        let calls = Arc::new(AtomicUsize::new(0));
        let mut driver = counting_windowed_driver(30_000, Arc::clone(&calls));

        for i in 1..=4 {
            driver.push_audio(vframe(i, (i - 1) * 20)).unwrap();
        }
        let partial = driver.poll_updates().unwrap();
        assert_eq!(text_of(&partial[0]).0, "w0 w1 w2 w3");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Impose a floor above the current buffer so the next poll tick
        // short-circuits without decoding.
        driver.minimum_encodable_samples = Some(driver.buffer.sample_count() + 1);
        let updates = driver.poll_updates().unwrap();
        assert!(updates.is_empty());
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "must not attempt a decode below the floor"
        );
        assert_eq!(driver.revisions.last_text.as_deref(), Some("w0 w1 w2 w3"));
        assert!(!driver.revisions.final_emitted);
    }

    /// Regression test for the streaming backend-override bypass: `transcribe`
    /// (built by `build_streaming_driver`) calls a family's `decode` fn
    /// directly instead of going through `GgmlAsrExecutionDispatch::execute`,
    /// so it must install the request's `backend_preference` -- and now also
    /// the resolved family runtime input -- itself. Before the fix only the
    /// thread-count override was installed here, so an explicit `Accelerated`
    /// streaming request never reached the resolved backend and a fully
    /// GPU-gated family (dolphin, pinned to CPU-only auto-selection at the
    /// time) silently decoded on CPU even with GPU explicitly selected.
    #[test]
    fn streaming_transcribe_closure_installs_request_backend_override() {
        use crate::ggml_runtime::{
            GgmlCpuGraphBackend, GgmlCpuGraphConfig, RequestBackendPreference,
        };
        fn session_request(
            backend_preference: crate::GgmlAsrBackendPreference,
        ) -> GgmlAsrStreamingSessionRequest {
            let request_attempt_id =
                crate::RequestAttemptId::parse("00112233445566778899aabbccddeeff").unwrap();
            let receipt = crate::NativeExecutionReceiptCollector::new();
            let resolved_runtime = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                backend_preference.request_backend_override(),
                crate::arch::family_auto_gpu_policy_for_model_architecture(
                    crate::arch::QWEN3_ASR_GGML_ARCHITECTURE_ID,
                ),
            );
            let runtime_source_preflight =
                crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight();
            GgmlAsrStreamingSessionRequest {
                execution_services:
                    crate::models::native_execution_services::test_native_execution_services(),
                decoder_state:
                    crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
                verified_pack:
                    crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                        runtime_source_preflight,
                        crate::arch::QWEN3_ASR_GGML_ARCHITECTURE_ID,
                    ),
                selected_family: crate::arch::builtin_adapter_descriptor(
                    crate::arch::QWEN3_ASR_GGML_ARCHITECTURE_ID,
                ),
                request_options: crate::GgmlAsrExecutionOptions::default(),
                configured_diarize: false,
                backend_preference,
                resolved_runtime,
                execution_lane:
                    crate::models::native_execution_services::current_execution_lane_key(
                        resolved_runtime.backend(),
                    ),
                final_text_processor: None,
                session_context: crate::NativeAsrSessionContext::new("rt_backend_override_test")
                    .with_request_attempt_id(request_attempt_id)
                    .with_native_execution_receipt(receipt),
                session_config: crate::NativeAsrStreamingSessionConfig::new()
                    .with_partial_results(true)
                    .into(),
            }
        }

        // Drives one warm-up decode through the real `build_streaming_driver`
        // closure and records what the decode fn observed via the
        // thread-local override, plus what `_request.resolved_runtime`
        // reports at that instant -- the same field the driver itself copies
        // from the session request, resolved from the request's
        // architecture-declared `AutoGpuPolicy`.
        fn observed_backend_during_decode(
            backend_preference: crate::GgmlAsrBackendPreference,
        ) -> GgmlCpuGraphBackend {
            let request = session_request(backend_preference);
            let expected_lane = request.execution_lane.clone();
            let expected_attempt = request.session_context.request_attempt_id();
            type ObservedDecode = (
                Option<RequestBackendPreference>,
                GgmlCpuGraphBackend,
                Option<crate::models::native_execution_services::ExecutionLaneKey>,
                Option<crate::RequestAttemptId>,
                bool,
            );
            let observed: Arc<Mutex<Option<ObservedDecode>>> = Arc::new(Mutex::new(None));
            let observed_for_decode = Arc::clone(&observed);
            let mut driver = build_streaming_driver(
                (),
                "backend-override-test-executor",
                crate::QWEN3_ASR_GGML_ADAPTER_ID,
                &request,
                STREAMING_PARTIAL_TUNING_FAST_SNAPSHOT,
                move |_executor: &(), _request: &GgmlAsrExecutionViewRequest| {
                    *observed_for_decode.lock().unwrap() = Some((
                        crate::ggml_runtime::request_backend_override(),
                        _request.resolved_runtime.backend(),
                        _request.execution_context.native_execution_lane().cloned(),
                        _request.execution_context.request_attempt_id(),
                        _request
                            .execution_context
                            .native_execution_receipt()
                            .is_some(),
                    ));
                    Ok(GgmlAsrExecutionResult {
                        transcription: transcription(""),
                        carry_context: None,
                        decode_truncation: None,
                    })
                },
            );
            driver.warm_up().expect("warm up should decode once");
            let (backend_override, backend, execution_lane, request_attempt_id, has_receipt) =
                observed
                    .lock()
                    .unwrap()
                    .take()
                    .expect("decode closure should have run");
            assert_eq!(execution_lane, Some(expected_lane.clone()));
            assert_eq!(request_attempt_id, expected_attempt);
            assert!(
                has_receipt,
                "per-frame decode must retain receipt authority"
            );
            assert_eq!(
                backend_override,
                Some(expected_lane.request_backend_preference())
            );
            backend
        }

        // Auto: qwen3-asr's policy is `AllBackends` (a no-op gate), so the
        // resolved input must match the generic Auto-mode resolution exactly.
        // The direct decode still installs the candidate-resolved lane rather
        // than leaving an absent/coarse thread-local preference.
        let expected_auto_backend = GgmlCpuGraphConfig::runtime_default().backend;
        let auto_backend = observed_backend_during_decode(crate::GgmlAsrBackendPreference::Auto);
        assert_eq!(auto_backend, expected_auto_backend);

        // Explicit Accelerated: the transcribe closure installs the resolved
        // physical lane, so it cannot fall back to whatever Auto would pick.
        let accel_backend =
            observed_backend_during_decode(crate::GgmlAsrBackendPreference::Accelerated);
        assert_ne!(accel_backend, GgmlCpuGraphBackend::Cpu);
    }

    #[test]
    fn snapshot_poll_keeps_overlay_events_under_native_backpressure() {
        // Native ASR sessions cap queued events at 64. A snapshot Poll that
        // fanned out one transcript.partial per decoded token would kill a live
        // FireRed/Qwen session mid-utterance. The overlay is one window text.
        let window: String = (0..80).map(|index| format!("token{index} ")).collect();
        let window_for_decode = window.clone();
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_backpressure",
            "seg_backpressure",
            1,
            Box::new(move |audio, _prompt, kind| {
                assert_eq!(kind, StreamingDecodeKind::Partial);
                assert!(!audio.samples_f32.is_empty());
                decode_ok(transcription(&window_for_decode))
            }),
        );
        driver.push_audio(frame(1, 0)).unwrap();
        let updates = driver.poll_updates().unwrap();
        assert!(
            updates.len() < 64,
            "snapshot poll emitted {} events, which would trip max_queued_events",
            updates.len()
        );
        assert_eq!(updates.len(), 1);
        assert_eq!(text_of(&updates[0]).0, window.trim());
        assert!(!text_of(&updates[0]).2);
    }

    #[test]
    fn clip_streaming_audio_keeps_the_trailing_envelope() {
        let samples: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let audio = GgmlAsrPreparedAudioView::mono_16khz(samples);
        assert!(clip_streaming_audio_to_max_samples(&audio, 8).is_none());
        assert!(clip_streaming_audio_to_max_samples(&audio, 9).is_none());
        let clipped = clip_streaming_audio_to_max_samples(&audio, 3).expect("overflow");
        assert_eq!(clipped.samples_f32.as_ref(), &[5.0, 6.0, 7.0]);
    }

    #[test]
    fn utterance_complete_endpoint_silence_is_partial_only_and_final_matches_unpadded_greedy() {
        let kinds = Arc::new(Mutex::new(Vec::new()));
        let lengths = Arc::new(Mutex::new(Vec::new()));
        let kinds_for_decode = Arc::clone(&kinds);
        let lengths_for_decode = Arc::clone(&lengths);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_endpoint",
            "seg_endpoint",
            1,
            Box::new(move |audio, _prompt, kind| {
                kinds_for_decode.lock().expect("kind mutex").push(kind);
                lengths_for_decode
                    .lock()
                    .expect("length mutex")
                    .push(audio.samples_f32.len());
                let text = match kind {
                    StreamingDecodeKind::WarmUp => "",
                    StreamingDecodeKind::Partial | StreamingDecodeKind::Final => "hello",
                };
                decode_ok(transcription(text))
            }),
        )
        .with_partial_granularity(StreamingPartialGranularity::UtteranceComplete)
        .with_partial_window_ms(30_000);

        driver.push_audio(frame(1, 0)).unwrap();
        let partial = driver.poll_updates().unwrap();
        assert_eq!(text_of(&partial[0]), ("hello", 1, false));
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("hello", 2, true));

        let recorded_kinds = kinds.lock().expect("kind mutex").clone();
        let recorded_lengths = lengths.lock().expect("length mutex").clone();
        assert_eq!(
            recorded_kinds,
            vec![StreamingDecodeKind::Partial, StreamingDecodeKind::Final]
        );
        assert_eq!(recorded_lengths.len(), 2);
        assert!(
            recorded_lengths[0] > recorded_lengths[1],
            "partial must carry endpoint silence the final does not: {recorded_lengths:?}"
        );
        assert_eq!(
            recorded_lengths[0] - recorded_lengths[1],
            (UTTERANCE_COMPLETE_PARTIAL_ENDPOINT_SILENCE_MS as usize) * SAMPLES_PER_MS_16KHZ
        );
    }

    #[test]
    fn empty_stripped_partial_does_not_swallow_a_later_non_empty_update() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_for_decode = Arc::clone(&calls);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "token-incremental-test-executor",
            crate::QWEN3_ASR_GGML_ADAPTER_ID,
            "utt_sil",
            "seg_sil",
            1,
            Box::new(move |audio, _prompt, kind| {
                assert!(!audio.samples_f32.is_empty());
                let text = match kind {
                    StreamingDecodeKind::WarmUp => "",
                    StreamingDecodeKind::Partial => {
                        if calls_for_decode.fetch_add(1, Ordering::SeqCst) == 0 {
                            ""
                        } else {
                            "hello"
                        }
                    }
                    StreamingDecodeKind::Final => "hello",
                };
                decode_ok(transcription(text))
            }),
        );
        driver.push_audio(frame(1, 0)).unwrap();
        let first = driver.poll_updates().unwrap();
        assert!(
            first.is_empty(),
            "stripped-empty incomplete window must not emit a successful empty partial: {first:?}"
        );
        let mut second = Vec::new();
        for i in 2..=8 {
            driver.push_audio(frame(i, (i - 1) * 20)).unwrap();
            second = driver.poll_updates().unwrap();
            if !second.is_empty() {
                break;
            }
        }
        assert_eq!(text_of(&second[0]), ("hello", 1, false));
        let final_ = driver.finish_updates().unwrap();
        assert_eq!(text_of(&final_[0]), ("hello", 2, true));
    }
}
