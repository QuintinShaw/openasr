use super::*;

pub(super) const DEFAULT_NATIVE_LONGFORM_AUTO_TRIGGER_SECONDS: f32 = 30.0;
/// Chunk-length ceiling for the decode-side `ConservativeSeq2SeqV1`
/// repetition-guard profile (issue #60: cohere-transcribe, moonshine,
/// firered-aed). Historically this was a hard-coded `10.0` with no model
/// basis -- a defensive patch from when the repetition failure mode was
/// first found, predating the structural fix (the shared greedy-decode
/// driver's degenerate-loop guard, which is the actual anti-repetition
/// mechanism and stays in place regardless of chunk length). That 10s value
/// has since been surveyed against the industry evidence backing
/// `DEFAULT_ENCODER_CHUNK_SECONDS` (Whisper/Moonshine/NeMo/FunASR/
/// Dolphin/Cohere all converge near 30s) and found to have no independent
/// justification, so it is unified with that default: the previous name
/// (`COHERE_LONGFORM_MAX_CHUNK_SECONDS`) was also misleading on both counts
/// (not 10s anymore, and not cohere-only -- moonshine and firered-aed carry
/// the same profile).
///
/// It follows the *quality* default rather than
/// `arch::DEFAULT_ENCODER_SAFE_CHUNK_SECONDS` because that is the evidence it
/// actually rests on: this cap exists to keep decode well inside the regime
/// these families transcribe reliably in, not to bound encoder memory. The
/// memory ceiling applies separately and independently
/// (`apply_encoder_attention_span_longform_safety_policy`); a family carrying
/// both gets whichever is tighter.
pub(super) const CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS: f32 =
    DEFAULT_ENCODER_CHUNK_SECONDS;
pub(super) const CONSERVATIVE_SEQ2SEQ_LONGFORM_OVERLAP_SECONDS: f32 = 0.0;

/// RAII cleanup for one native transcription's progress-registry entry:
/// removes it on normal completion, an early `?` return, or a panic, so a
/// finished run's progress is never read as still in-flight. Created once per
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LongformPromptCarryMode {
    Disabled,
    Text,
    TokenHistory,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct NativeLongformPolicyResolution {
    pub(super) options: crate::LongFormOptions,
    pub(super) provenance: Vec<String>,
}

/// Resolve the long-form VAD provider for this request, returning the
/// provider and a label for the engine that ran. Stream-VAD is the sole VAD
/// engine and is vendored (`include_bytes!`), so in practice this always
/// loads (a build-integrity problem otherwise); still, fail closed with a
/// typed `BackendError` on the request path instead of panicking.
pub(super) fn resolve_longform_vad_provider(
    _options: &crate::LongFormOptions,
    backend: GgmlCpuGraphBackend,
    placement: crate::device::execution_policy::ExecutionPlacement,
) -> Result<(Box<dyn LongFormVadProvider>, &'static str), BackendError> {
    let provider = crate::diarize::vad::FireRedStreamVadProvider::shared_for_backend_and_placement(
        backend, placement,
    )
    .ok_or_else(|| BackendError::NativeFailClosed {
        reason: "Stream-VAD is unavailable: vendored weights failed to parse \
                         (build-integrity problem)"
            .to_string(),
    })?;
    let label = match backend {
        GgmlCpuGraphBackend::Cpu => "firered-stream-cpu",
        GgmlCpuGraphBackend::Metal => "firered-stream-metal",
        GgmlCpuGraphBackend::Gpu => "firered-stream-gpu",
    };
    Ok((Box::new(provider), label))
}

pub(super) fn default_file_policy(
    request: &TranscriptionRequest,
    speaker_plan: SpeakerPlan,
    model_architecture: &str,
) -> Option<crate::arch::DefaultFilePolicy> {
    if request.longform.is_some()
        || speaker_plan != SpeakerPlan::Off
        || !matches!(
            request.source,
            crate::RequestSource::CliTranscribe | crate::RequestSource::ServerTranscribe
        )
    {
        return None;
    }
    crate::arch::OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(model_architecture)?
        .execution_contract
        .default_file_policy
}

pub(super) fn resolve_native_longform_policy(
    requested: Option<&crate::LongFormOptions>,
    audio_duration_seconds: f32,
    model_architecture: &str,
) -> NativeLongformPolicyResolution {
    resolve_native_longform_policy_for_backend(
        requested,
        audio_duration_seconds,
        model_architecture,
        GgmlCpuGraphConfig::runtime_default().backend,
    )
}

pub(super) fn resolve_native_longform_policy_for_backend(
    requested: Option<&crate::LongFormOptions>,
    audio_duration_seconds: f32,
    model_architecture: &str,
    _backend: GgmlCpuGraphBackend,
) -> NativeLongformPolicyResolution {
    let mut options = if let Some(options) = requested {
        options.clone()
    } else if audio_duration_seconds > DEFAULT_NATIVE_LONGFORM_AUTO_TRIGGER_SECONDS {
        crate::LongFormOptions::default()
    } else {
        crate::LongFormOptions {
            mode: LongFormMode::Off,
            ..crate::LongFormOptions::default()
        }
    };
    let mut provenance = Vec::new();
    if !matches!(options.mode, LongFormMode::Off)
        && scoped_slice_recording_fits_one_decode(
            model_architecture,
            audio_duration_seconds,
            requested,
        )
    {
        options.mode = LongFormMode::Off;
        provenance.push(format!(
            "core.native.longform.policy:scoped-slices-integral,audio_seconds={audio_duration_seconds:.3}"
        ));
    }
    if !matches!(options.mode, LongFormMode::Off) {
        apply_scoped_slice_longform_window_policy(
            model_architecture,
            &mut options,
            &mut provenance,
        );
        apply_longform_safety_policy(model_architecture, &mut options, &mut provenance);
    }
    NativeLongformPolicyResolution {
        options,
        provenance,
    }
}

/// Whether this recording is short enough for a
/// [`OpenAsrLongformSliceShape::ScopedSlices`] family to decode it whole, in
/// which case slicing is skipped entirely.
///
/// For such a family slicing is a degradation rather than the normal path: the
/// in-decoder speaker numbering restarts at every seam, so cross-slice identity
/// has to be re-established from voice evidence alone, and the cut-point search
/// can clip speech. The family's `integral_seconds` is exactly how much audio
/// its decoder context can serve in one prompt, so anything at or under it is
/// decoded whole and only longer recordings fall back to slices.
///
/// An explicitly requested [`crate::LongFormOptions`] is honored as-is: a
/// caller that asked for specific slicing gets it, and this only decides the
/// automatic policy.
fn scoped_slice_recording_fits_one_decode(
    model_architecture: &str,
    audio_duration_seconds: f32,
    requested: Option<&crate::LongFormOptions>,
) -> bool {
    if requested.is_some() {
        return false;
    }
    let crate::arch::OpenAsrLongformSliceShape::ScopedSlices {
        integral_seconds, ..
    } = crate::arch::longform_slice_shape_for_model_architecture(model_architecture)
    else {
        return false;
    };
    audio_duration_seconds <= integral_seconds
}

/// Installs the slice window an
/// [`OpenAsrLongformSliceShape::ScopedSlices`] family declares.
///
/// Unlike the safety caps below this is not a clamp in one direction: the
/// declared window is the family's decoder-context fact, so it replaces the
/// shared default whether that default was wider or (as with the 30s generic
/// target) much narrower. A family that folds a whole slice into one
/// autoregressive prompt gets *worse*, not safer, when handed thirty-second
/// windows -- the prompt overhead is paid per slice and its in-decoder speaker
/// numbering restarts at every seam. The safety caps still run afterwards and
/// may narrow this further; they only ever clamp downward, so the effective
/// window stays the min of every applicable rule.
///
/// Three shared options are also pinned for this shape, all consequences of
/// "the slice audio *is* the decode unit":
/// - lead-in/lead-out padding is dropped, because such a family timestamps
///   relative to the buffer it was handed while the assembler maps slice-
///   relative times from `content_start_sample`; any padding is a straight
///   bias on every timestamp in the slice;
/// - prompt carry is disabled, because the decode prompt is a fixed
///   fine-tuned instruction, not a free-text context window;
/// - the slicing mode is pinned to the contiguous, full-coverage
///   [`LongFormMode::Energy`] planner, because `Auto` may elect a *packed*
///   layout that splices the recording's speech spans together and elides
///   everything its energy VAD read as silence. See below.
///
/// The packed layout is a legitimate optimization for a family that decodes a
/// slice as plain speech-to-text, but it is structurally wrong here on two
/// counts. It hands the decoder audio that does not exist -- turns spliced
/// end-to-end across a seam of a few zero samples -- while this family's whole
/// job is to tell speakers apart from continuous acoustic context, pauses
/// included. And its timeline map collapses each elided region to a seam, so a
/// segment whose two ends straddle one is stretched across audio the decoder
/// never saw: a real Mandarin meeting recording (speech peaking near -44 dBFS,
/// well under the pipeline's -38 dBFS `energy_silence_threshold_db`) had 47% of
/// its 360s elided, and the surviving turns were blanketed over the gaps
/// (one 5-character turn spanning 30.7s across two other speakers' lost
/// content). `enforce_coverage_dominance` could not catch that case at the
/// time: it measured "audible" against the same floor the energy VAD elides
/// by, so the guard read its own input back and always said no. That closed
/// loop has since been broken -- the guard now judges against a
/// recording-relative reference (`longform::audibility`) and does disqualify
/// this shape -- but the pin stays, because it is not a level question here:
/// splicing away the pauses is wrong for a family whose job is to tell
/// speakers apart from continuous acoustic context, at any level. This shape
/// takes the planner that cannot elide at all -- the energy planner slices
/// contiguously from the first sample to the last and only chooses *where* to
/// cut (see `plan_energy_slices_contiguous`).
fn apply_scoped_slice_longform_window_policy(
    model_architecture: &str,
    options: &mut crate::LongFormOptions,
    provenance: &mut Vec<String>,
) {
    let crate::arch::OpenAsrLongformSliceShape::ScopedSlices {
        target_seconds,
        max_seconds,
        ..
    } = crate::arch::longform_slice_shape_for_model_architecture(model_architecture)
    else {
        return;
    };
    options.mode = LongFormMode::Energy;
    options.chunk_seconds = target_seconds;
    options.max_chunk_seconds = max_seconds.max(target_seconds);
    options.min_chunk_seconds = options.min_chunk_seconds.min(target_seconds);
    options.padding_seconds = 0.0;
    options.carry_prompt_across_slices = false;
    provenance.push(format!(
        "core.native.longform.policy:scoped-slices,mode=energy,target_seconds={target_seconds},max_seconds={max_seconds}"
    ));
}

/// Applies every family-specific longform safety cap for `model_architecture`.
/// Two independent caps can apply to the same architecture (e.g.
/// firered-aed/cohere/moonshine carry both), and they are combined by never
/// letting a later cap *widen* a value an earlier cap already narrowed --
/// each helper only clamps downward, so the net effect is always the min of
/// whichever caps apply. Order does not matter for that reason; the
/// repetition-guard profile runs first only because it is the
/// longer-standing check.
fn apply_longform_safety_policy(
    model_architecture: &str,
    options: &mut crate::LongFormOptions,
    provenance: &mut Vec<String>,
) {
    apply_invocation_span_longform_policy(model_architecture, options, provenance);
    apply_conservative_seq2seq_longform_safety_policy(model_architecture, options, provenance);
    apply_encoder_attention_span_longform_safety_policy(model_architecture, options, provenance);
}

/// Enforces the family runtime's semantic maximum for one executor call.
/// This is not memory-pressure adaptation: a fixed-window frontend would
/// otherwise discard audio, while explicit-limit families would fail only
/// after slicing had already selected an invalid unit. The bound is stable
/// across execution candidates, so CPU/GPU choice cannot change transcript
/// segmentation.
fn apply_invocation_span_longform_policy(
    model_architecture: &str,
    options: &mut crate::LongFormOptions,
    provenance: &mut Vec<String>,
) {
    let Some(max_seconds) = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(model_architecture)
        .and_then(|descriptor| descriptor.max_single_invocation_seconds())
    else {
        return;
    };
    if clamp_longform_chunks_to_ceiling(options, max_seconds) {
        provenance.push(format!(
            "core.native.longform.policy:invocation-span-cap={max_seconds}"
        ));
    }
}

/// Caps longform chunking for the decode-side `ConservativeSeq2SeqV1`
/// repetition-guard profile (issue #60): plain `<sos>`-prompted AED decoders
/// with a small effective context (cohere-transcribe, moonshine, firered-aed)
/// repeat/hallucinate on long, pause-free chunks, so prompt carry across
/// slices is disabled here. The chunk-length cap itself
/// (`CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS`) is *not* the
/// repetition fix -- that is the shared greedy-decode driver's
/// degenerate-loop guard, which applies regardless of chunk length -- so
/// this cap uses the same industry-surveyed default as the encoder-memory
/// cap below rather than an arbitrarily tighter number. This is a decode
/// semantics cap, independent of the encoder-memory cap below (which caps a
/// different, larger set of architectures for a different reason); the two
/// happen to share the same default value today, but remain conceptually
/// distinct and compose by taking the min if a future override diverges them.
fn apply_conservative_seq2seq_longform_safety_policy(
    model_architecture: &str,
    options: &mut crate::LongFormOptions,
    provenance: &mut Vec<String>,
) {
    let Ok(policy) = resolve_builtin_decode_policy_for_architecture(model_architecture) else {
        return;
    };
    if policy.longform_profile != BuiltinDecodePolicyLongformProfile::ConservativeSeq2SeqV1 {
        return;
    }
    let mut changed = false;
    if options.chunk_seconds > CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS {
        options.chunk_seconds = CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS;
        changed = true;
    }
    if options.max_chunk_seconds > CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS {
        options.max_chunk_seconds = CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS;
        changed = true;
    }
    if options.min_chunk_seconds > CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS {
        options.min_chunk_seconds = CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS;
        changed = true;
    }
    if options.max_chunk_seconds < options.chunk_seconds {
        options.max_chunk_seconds = options.chunk_seconds;
        changed = true;
    }
    if options.min_chunk_seconds > options.chunk_seconds {
        options.min_chunk_seconds = options.chunk_seconds;
        changed = true;
    }
    if (options.overlap_seconds - CONSERVATIVE_SEQ2SEQ_LONGFORM_OVERLAP_SECONDS).abs()
        > f32::EPSILON
    {
        options.overlap_seconds = CONSERVATIVE_SEQ2SEQ_LONGFORM_OVERLAP_SECONDS;
        changed = true;
        provenance.push(format!(
            "core.native.longform.policy:conservative-seq2seq-overlap={}",
            CONSERVATIVE_SEQ2SEQ_LONGFORM_OVERLAP_SECONDS
        ));
    }
    if options.carry_prompt_across_slices {
        options.carry_prompt_across_slices = false;
        changed = true;
        provenance.push(
            "core.native.longform.policy:conservative-seq2seq-disable-prompt-carry".to_string(),
        );
    }
    if changed {
        provenance.push(format!(
            "core.native.longform.policy:conservative-seq2seq-chunk-cap={}",
            CONSERVATIVE_SEQ2SEQ_LONGFORM_MAX_CHUNK_SECONDS
        ));
    }
}

/// Caps longform chunking to the architecture's declared
/// `OpenAsrEncoderAttentionSpan::GlobalQuadratic` safety ceiling (issue #68):
/// a global-quadratic-attention encoder's activation memory grows with the
/// square of chunk length, so a long, pause-free recording that lets the
/// auto/energy/VAD slicer grow a chunk up to the (much larger)
/// `LongFormOptions::default().max_chunk_seconds` can exhaust RAM. Whisper
/// (`FixedWindow`) and zipformer (`LocalChunked`) need no cap here -- their
/// encoders do not scale with the logical chunk length -- so this is a no-op
/// for them. Only ever clamps downward, so it composes safely with
/// `apply_conservative_seq2seq_longform_safety_policy`'s tighter cap on the
/// families that carry both.
fn apply_encoder_attention_span_longform_safety_policy(
    model_architecture: &str,
    options: &mut crate::LongFormOptions,
    provenance: &mut Vec<String>,
) {
    let Some(descriptor) =
        OpenAsrArchitectureRegistry::with_builtins().find_by_model_architecture(model_architecture)
    else {
        return;
    };
    let Some(max_safe_chunk_seconds) = descriptor.longform_max_safe_chunk_seconds() else {
        return;
    };
    if clamp_longform_chunks_to_encoder_memory_ceiling(options, max_safe_chunk_seconds) {
        provenance.push(format!(
            "core.native.longform.policy:encoder-attention-span-chunk-cap={max_safe_chunk_seconds}"
        ));
    }
}

/// The clamp itself, split out from the registry lookup so it can be exercised
/// against a ceiling that differs from `LongFormOptions`' default chunk
/// length. That the two can differ is the whole point of the split described
/// on `arch::DEFAULT_ENCODER_SAFE_CHUNK_SECONDS`: this function must narrow
/// toward whatever memory ceiling it is given, never toward the chunk length
/// the slicer happens to prefer. Returns whether anything moved.
pub(super) fn clamp_longform_chunks_to_encoder_memory_ceiling(
    options: &mut crate::LongFormOptions,
    max_safe_chunk_seconds: f32,
) -> bool {
    clamp_longform_chunks_to_ceiling(options, max_safe_chunk_seconds)
}

fn clamp_longform_chunks_to_ceiling(
    options: &mut crate::LongFormOptions,
    max_chunk_seconds: f32,
) -> bool {
    let mut changed = false;
    if options.chunk_seconds > max_chunk_seconds {
        options.chunk_seconds = max_chunk_seconds;
        changed = true;
    }
    if options.max_chunk_seconds > max_chunk_seconds {
        options.max_chunk_seconds = max_chunk_seconds;
        changed = true;
    }
    if options.min_chunk_seconds > max_chunk_seconds {
        options.min_chunk_seconds = max_chunk_seconds;
        changed = true;
    }
    if options.max_chunk_seconds < options.chunk_seconds {
        options.max_chunk_seconds = options.chunk_seconds;
        changed = true;
    }
    if options.min_chunk_seconds > options.chunk_seconds {
        options.min_chunk_seconds = options.chunk_seconds;
        changed = true;
    }
    changed
}

pub(super) fn combined_longform_provenance(policy: &[String], plan: &[String]) -> Vec<String> {
    let mut combined = Vec::with_capacity(policy.len().saturating_add(plan.len()));
    combined.extend(policy.iter().cloned());
    combined.extend(plan.iter().cloned());
    combined
}

/// Whole-slice RMS against an absolute dBFS line. The one caller is the
/// opt-in `suppress_silent_slices` skip (default off), which is a *decision*
/// use of `energy_silence_threshold_db` -- it chooses not to decode a slice.
/// It is deliberately not the standard any plan validation measures against;
/// see `longform::audibility` for why judging an elision by the same line
/// that produced it is a closed loop.
pub(super) fn is_effectively_silent(samples: &[f32], threshold_db: f32) -> bool {
    if samples.is_empty() {
        return true;
    }
    let mut sum_sq = 0.0f64;
    for sample in samples {
        let value = *sample as f64;
        sum_sq += value * value;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    if rms <= f32::EPSILON {
        return true;
    }
    let db = 20.0 * rms.log10();
    db <= threshold_db
}

pub(super) fn append_context_tail(existing: &str, new_text: &str, max_chars: usize) -> String {
    let merged = if existing.trim().is_empty() {
        new_text.trim().to_string()
    } else {
        format!("{} {}", existing.trim(), new_text.trim())
    };
    take_tail_chars(&merged, max_chars)
}

fn take_tail_chars(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let total = value.chars().count();
    value.chars().skip(total - max_chars).collect()
}

pub(super) fn build_longform_metadata(
    options: &crate::LongFormOptions,
    chunk_count: usize,
    skipped_silent_chunks: usize,
    duplicate_merge_count: usize,
    slice_kind_summary: &'static str,
    timeline_kind: &'static str,
    extra_provenance: &[String],
    resolved_backend: GgmlCpuGraphBackend,
) -> TranscriptionLongFormMetadata {
    let mode = match options.mode {
        LongFormMode::Off => "off",
        LongFormMode::Auto => "auto",
        LongFormMode::Fixed => "fixed",
        LongFormMode::Energy => "energy",
        LongFormMode::Vad => "vad",
    };
    let mut provenance = vec![
        format!("core.longform.plan:{mode}"),
        format!("core.longform.slice-kind:{slice_kind_summary}"),
        format!("core.longform.timeline:{timeline_kind}"),
        format!(
            "core.native.backend:{}",
            native_runtime_backend_label(resolved_backend)
        ),
        "core.longform.assembler".to_string(),
        "core.native.ggml".to_string(),
    ];
    provenance.extend(extra_provenance.iter().cloned());
    TranscriptionLongFormMetadata {
        chunk_count,
        skipped_silent_chunks,
        duplicate_merge_count,
        provenance,
    }
}

pub(super) fn summarize_slice_kinds(slices: &[crate::AudioSlice]) -> &'static str {
    let has_vad = slices
        .iter()
        .any(|slice| matches!(slice.kind, AudioSliceKind::Vad));
    let has_energy = slices
        .iter()
        .any(|slice| matches!(slice.kind, AudioSliceKind::Energy));
    let has_fixed = slices
        .iter()
        .any(|slice| matches!(slice.kind, AudioSliceKind::Fixed));
    let has_full = slices
        .iter()
        .any(|slice| matches!(slice.kind, AudioSliceKind::Full));
    if has_vad {
        "vad"
    } else if has_energy {
        "energy"
    } else if has_fixed {
        "fixed"
    } else if has_full {
        "full"
    } else {
        "unknown"
    }
}

pub(super) fn with_longform_metadata(
    mut transcription: Transcription,
    metadata: Option<TranscriptionLongFormMetadata>,
) -> Transcription {
    transcription.longform = metadata;
    transcription
}

pub(super) fn longform_prompt_carry_mode(
    options: &crate::LongFormOptions,
    model_architecture: &str,
    is_rumble: bool,
) -> LongformPromptCarryMode {
    if matches!(options.mode, LongFormMode::Off) || !options.carry_prompt_across_slices {
        return LongformPromptCarryMode::Disabled;
    }
    // Rumble shares Qwen's architecture ID, but retains text carry when enabled.
    if is_rumble {
        return LongformPromptCarryMode::Text;
    }
    resolve_builtin_decode_policy_for_architecture(model_architecture)
        .map(|policy| match policy.longform_prompt_carry_mode {
            BuiltinDecodePolicyLongformPromptCarryMode::Disabled => {
                LongformPromptCarryMode::Disabled
            }
            BuiltinDecodePolicyLongformPromptCarryMode::Text => LongformPromptCarryMode::Text,
            BuiltinDecodePolicyLongformPromptCarryMode::TokenHistory => {
                LongformPromptCarryMode::TokenHistory
            }
        })
        .unwrap_or(LongformPromptCarryMode::Text)
}

pub(super) fn longform_slice_options(
    request_options: &GgmlAsrExecutionOptions,
    mode: LongformPromptCarryMode,
    rolling_text: &str,
    rolling_tokens: &[u32],
) -> GgmlAsrExecutionOptions {
    let mut options = request_options.clone();
    match mode {
        LongformPromptCarryMode::Text if !rolling_text.trim().is_empty() => {
            options.prompt = Some(rolling_text.trim().to_string());
        }
        LongformPromptCarryMode::TokenHistory if !rolling_tokens.is_empty() => {
            options.prompt = None;
            options.prompt_token_ids = Some(rolling_tokens.to_vec());
        }
        _ => {}
    }
    options
}

fn prefers_cpu_decoder_for_multichunk_metal(model_architecture: &str) -> bool {
    OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(model_architecture)
        .is_some_and(|descriptor| {
            descriptor
                .optimization_contract
                .prefer_cpu_decoder_for_multichunk_metal
        })
}

pub(super) fn should_prefer_cpu_decoder_for_multichunk_metal(
    model_architecture: &str,
    request_intent: &ExecutionIntent,
    chunk_count: usize,
    resolved_backend: GgmlCpuGraphBackend,
) -> bool {
    // This is an Auto-mode performance hint, never a license to rewrite an
    // explicit execution contract. If the user selected any accelerated
    // target (generic or provider-constrained), every neural stage stays on
    // that resolved accelerator even when a CPU decoder benchmarked faster.
    matches!(request_intent, ExecutionIntent::Auto)
        && chunk_count > 1
        && resolved_backend == GgmlCpuGraphBackend::Metal
        && prefers_cpu_decoder_for_multichunk_metal(model_architecture)
}
