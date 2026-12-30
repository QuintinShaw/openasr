use super::*;

/// Post-hoc precise timeline refine for a finished transcription.
///
/// Does **not** re-run ASR. Re-validates word anchors against `prepared_audio`
/// (16 kHz mono f32). When the timeline is already precise and validates,
/// re-projects reading + subtitle views and returns without loading the
/// Forced Aligner. Otherwise runs the whole-document forced aligner, then
/// projects dual views with [`TimelineQuality::ForcedAligned`].
///
/// Speaker labels / person attribution on segments are preserved; only word
/// timestamps and the dual-view projection change. Missing Forced Aligner pack
/// fails closed with [`BackendError::WordTimestampAlignmentPackMissing`] (no
/// silent download).
/// The explicit request context supplies progress identity and cooperative
/// pause/cancel control, including the already-precise fast path.
pub fn refine_existing_transcription_timeline(
    transcription: Transcription,
    prepared_audio_16khz_mono: &[f32],
    execution_services: &NativeExecutionServices,
    execution_target: crate::ExecutionTarget,
    language_hint: Option<&str>,
    keep_word_timestamps: bool,
    execution_context: &crate::RequestExecutionContext,
) -> Result<Transcription, BackendError> {
    if execution_context.control.wait_at_slice_boundary()
        == super::super::transcription_control::SliceBoundaryControl::Canceled
    {
        return Err(BackendError::TranscriptionCanceled);
    }
    if prepared_audio_16khz_mono.is_empty() {
        return Err(BackendError::WordTimestampAlignmentFailed {
            reason: "audio is empty; cannot refine timeline without PCM samples".into(),
        });
    }
    if transcription.segments.is_empty() {
        return Err(BackendError::WordTimestampAlignmentFailed {
            reason: "transcription has no timed segments to align".into(),
        });
    }
    let audio_duration_s = prepared_audio_16khz_mono.len() as f32 / 16_000.0;
    let validation = crate::subtitle::validate_word_anchors(&transcription, audio_duration_s);
    let already_precise = matches!(
        transcription.timeline_quality,
        Some(crate::subtitle::TimelineQuality::NativeReliable)
            | Some(crate::subtitle::TimelineQuality::ForcedAligned)
    );
    if already_precise && validation.is_reliable() {
        let quality = transcription
            .timeline_quality
            .unwrap_or(crate::subtitle::TimelineQuality::NativeReliable);
        return Ok(crate::subtitle::project_transcription(
            transcription,
            crate::subtitle::TimelineProjectOptions {
                timeline_quality: quality,
                strip_words: !keep_word_timestamps,
                audio_duration_s: Some(audio_duration_s),
            },
        ));
    }

    let pcm = PcmBuffer::from_vec(prepared_audio_16khz_mono.to_vec());
    let request_intent = ExecutionIntent::from(execution_target);
    let backend_class = progress_backend_class(&request_intent);
    let _progress_handle = ProgressRegistryHandle::new(execution_context.request_id.clone());
    let progress = ProgressReporter::install(
        execution_context.request_id.clone(),
        ProgressPlan::post_hoc_align(audio_duration_s, backend_class),
    );
    // Align is a separate heavyweight phase; drop idle primary ASR caches so
    // the aligner can quote its graph against free headroom.
    execution_services.unload_idle_native_model_runtime_caches();
    let refined = refine_transcription_word_timestamps_with_forced_aligner_policy(
        transcription,
        pcm.full_slice(),
        language_hint,
        execution_services,
        &request_intent,
        execution_context,
        Some(&progress),
        crate::subtitle::ForcedAlignmentFailurePolicy::FailClosed,
    )?;
    progress.complete_stage_brief(TranscriptionStage::Project);
    Ok(crate::subtitle::project_transcription(
        refined,
        crate::subtitle::TimelineProjectOptions {
            timeline_quality: crate::subtitle::TimelineQuality::ForcedAligned,
            strip_words: !keep_word_timestamps,
            audio_duration_s: Some(audio_duration_s),
        },
    ))
}

/// Align a user-provided plain-text transcript onto audio.
///
/// Does **not** run ASR. Builds a single full-span segment from `transcript`
/// and reuses [`refine_existing_transcription_timeline`] / the Qwen3 Forced
/// Aligner pack. Text normalization matches the aligner's tokenizer:
///
/// - split on ASCII whitespace
/// - keep letters, numbers, and apostrophes; strip other punctuation
/// - case is preserved
/// - each CJK ideograph becomes its own token
/// - Japanese and Korean fail closed (morphological segmenters are not ported)
///
/// Missing pack, unsupported language or Japanese/Korean script, empty
/// normalized text, audio past the timestamp grid, a prompt past decoder
/// context, a degenerate (collapsed) alignment, or an acoustically
/// unconfident manuscript fail closed instead of returning a fabricated
/// timeline.
pub fn align_plain_transcript_to_audio(
    transcript: String,
    prepared_audio_16khz_mono: &[f32],
    execution_services: &NativeExecutionServices,
    execution_target: crate::ExecutionTarget,
    language_hint: Option<&str>,
    keep_word_timestamps: bool,
    execution_context: &crate::RequestExecutionContext,
) -> Result<Transcription, BackendError> {
    if prepared_audio_16khz_mono.is_empty() {
        return Err(BackendError::WordTimestampAlignmentFailed {
            reason: "audio is empty; cannot align a transcript without PCM samples".into(),
        });
    }
    let transcript = transcript.trim().to_string();
    if transcript.is_empty() {
        return Err(BackendError::WordTimestampAlignmentFailed {
            reason: "transcript is empty".into(),
        });
    }
    let language = language_hint
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
        .unwrap_or("en")
        .to_string();
    let normalized_words = word_list_for_language(&transcript, &language).map_err(|error| {
        BackendError::WordTimestampAlignmentFailed {
            reason: error.to_string(),
        }
    })?;
    if normalized_words.is_empty() {
        return Err(BackendError::WordTimestampAlignmentFailed {
            reason: crate::subtitle::ForcedAlignmentMismatch::EmptyWordList.to_string(),
        });
    }
    let audio_duration_s = prepared_audio_16khz_mono.len() as f32 / 16_000.0;
    let transcription = Transcription {
        text: transcript.clone(),
        language: Some(language.clone()),
        segments: vec![crate::Segment {
            start: 0.0,
            end: audio_duration_s,
            text: transcript,
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: Vec::new(),
        }],
        ..Default::default()
    };
    let refined = refine_existing_transcription_timeline(
        transcription,
        prepared_audio_16khz_mono,
        execution_services,
        execution_target,
        Some(language.as_str()),
        true,
        execution_context,
    )?;
    if keep_word_timestamps {
        Ok(refined)
    } else {
        let mut stripped = refined;
        crate::subtitle::strip_unrequested_word_timestamps(&mut stripped);
        Ok(stripped)
    }
}

/// Maps a resolved provider/placement pair to one measured aligner topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ForcedAlignerSessionPlan {
    Uniform,
    GpuAudioHybrid,
}

pub(super) fn forced_aligner_session_plan(
    placement: ExecutionPlacement,
    provider: ExecutionProvider,
) -> Result<ForcedAlignerSessionPlan, &'static str> {
    match (placement, provider) {
        (ExecutionPlacement::CpuOnly, ExecutionProvider::Cpu) => {
            Ok(ForcedAlignerSessionPlan::Uniform)
        }
        (ExecutionPlacement::FullDevice, ExecutionProvider::Metal) => {
            Ok(ForcedAlignerSessionPlan::Uniform)
        }
        (
            ExecutionPlacement::Hybrid,
            ExecutionProvider::Cuda | ExecutionProvider::Hip | ExecutionProvider::Vulkan,
        ) => Ok(ForcedAlignerSessionPlan::GpuAudioHybrid),
        _ => Err("forced-aligner execution topology is not validated for this provider"),
    }
}

/// Reuses the exact normalized PCM backing decoded by the main request and
/// loads the installed Qwen3-ForcedAligner pack once. Each already-bounded ASR
/// segment is aligned independently, then its local spans are mapped back to
/// the recording clock. This keeps graph memory bounded by the largest decode
/// segment instead of growing with the whole meeting. Segment text and speaker
/// attribution are left untouched; only `words` changes.
///
/// When `progress` is set, stage_fraction advances by **audio duration weight**
/// (sum of segment durations), not bare segment index.
pub(crate) fn refine_transcription_word_timestamps_with_forced_aligner_policy(
    transcription: Transcription,
    prepared_audio: PcmSlice,
    language_hint: Option<&str>,
    execution_services: &NativeExecutionServices,
    request_intent: &ExecutionIntent,
    execution_context: &crate::RequestExecutionContext,
    progress: Option<&ProgressReporter>,
    gate_policy: crate::subtitle::ForcedAlignmentFailurePolicy,
) -> Result<Transcription, BackendError> {
    let _abort_callback_guard = execution_context
        .control
        .arm_for_native_decode_if_cancellable();
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    let pack_path = forced_aligner_pack::resolve_forced_aligner_pack_path()
        .ok_or(BackendError::WordTimestampAlignmentPackMissing { backend: "native" })?;
    let language = transcription
        .language
        .clone()
        .or_else(|| language_hint.map(str::to_string))
        .unwrap_or_else(|| "en".to_string());
    let verified_forced_aligner = verify_forced_aligner_pack(&pack_path)
        .map_err(|error| forced_alignment_error_to_backend(execution_context, error.to_string()))?;
    let execution_plan = resolve_auxiliary_execution_plan(
        execution_services,
        crate::models::qwen::QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID,
        request_intent,
    )?;
    if let Some(progress) = progress {
        progress.enter_stage(TranscriptionStage::Align);
    }
    // Total alignable duration for duration-weighted stage_fraction.
    let total_align_duration_s: f64 = transcription
        .segments
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .map(|s| (f64::from(s.end) - f64::from(s.start)).max(0.0))
        .sum();
    let result = run_auxiliary_stage_with_policy(
        execution_services,
        &execution_plan,
        "qwen3-forced-aligner",
        crate::models::native_execution_services::CandidateActivationQuoteSource::Pack(
            verified_forced_aligner.clone(),
        ),
        |candidate| {
            if execution_context.is_canceled() {
                return Err(BackendError::TranscriptionCanceled);
            }
            let resolved_runtime = crate::models::policy_resolved_aux_runtime::resolved_runtime_for_auxiliary_candidate(candidate);
            let backend = resolved_runtime.backend();
            let session_load_started = Instant::now();
            let session_plan =
                forced_aligner_session_plan(candidate.placement, candidate.device.route.provider)
                    .map_err(|reason| BackendError::NativeFailClosed {
                    reason: format!(
                        "{reason}: provider={:?} placement={:?}",
                        candidate.device.route.provider, candidate.placement,
                    ),
                })?;
            let session = match session_plan {
                ForcedAlignerSessionPlan::Uniform => Qwen3ForcedAlignerSession::load_verified(
                    verified_forced_aligner.clone(),
                    resolved_runtime,
                ),
                ForcedAlignerSessionPlan::GpuAudioHybrid => {
                    Qwen3ForcedAlignerSession::load_verified_gpu_audio_hybrid(
                        verified_forced_aligner.clone(),
                        resolved_runtime,
                    )
                }
            }
            .map_err(|error| {
                forced_alignment_error_to_backend(execution_context, error.to_string())
            })?;
            crate::stage_timing::log_detail_stage(
                "forced_aligner",
                "session_load",
                session_load_started.elapsed(),
            );
            let mut refined = transcription.clone();
            // `transcription` stays available after this closure so a
            // DegradeToApproximate policy can restore the pre-align words.
            let audio_samples = prepared_audio.as_slice().len();
            let mut completed_align_duration_s = 0.0f64;
            let mut boundary_log_probs = Vec::new();
            for (index, segment) in refined.segments.iter_mut().enumerate() {
                if execution_context.control.wait_at_slice_boundary()
                    == super::super::transcription_control::SliceBoundaryControl::Canceled
                {
                    return Err(BackendError::TranscriptionCanceled);
                }
                if segment.text.trim().is_empty() {
                    continue;
                }
                let range = forced_alignment_segment_sample_range(segment, audio_samples)
                    .ok_or_else(|| BackendError::WordTimestampAlignmentFailed {
                        reason: format!(
                            "segment {index} has no valid audio span for non-empty text: start={} end={}",
                            segment.start, segment.end
                        ),
                    })?;
                let segment_audio_seconds = range.len() as f64 / 16_000.0;
                let segment_duration_s =
                    (f64::from(segment.end) - f64::from(segment.start)).max(0.0);
                let alignment_started = Instant::now();
                let items = if let Some(progress) = progress {
                    let completed_before_segment = completed_align_duration_s;
                    let mut report_inner = |event| {
                        let inner_fraction = forced_aligner_inner_fraction(event, backend);
                        let stage_fraction = duration_weighted_fraction(
                            completed_before_segment + segment_duration_s * inner_fraction,
                            total_align_duration_s,
                        );
                        progress.report(
                            stage_fraction,
                            None,
                            None,
                            Some(forced_aligner_progress_detail(index, event)),
                        );
                    };
                    session.align_with_progress(
                        prepared_audio.slice(range),
                        &segment.text,
                        &language,
                        &mut report_inner,
                    )
                } else {
                    session.align(prepared_audio.slice(range), &segment.text, &language)
                }
                .map_err(|error| {
                    forced_alignment_error_to_backend(
                        execution_context,
                        format!("segment {index}: {error}"),
                    )
                })?;
                if execution_context.is_canceled() {
                    return Err(BackendError::TranscriptionCanceled);
                }
                crate::stage_timing::log_detail_event(
                    "forced_aligner",
                    format_args!(
                        "stage=segment_align index={index} audio_duration_s={segment_audio_seconds:.3} words={} duration_ms={:.3}",
                        items.len(),
                        alignment_started.elapsed().as_secs_f64() * 1000.0,
                    ),
                );
                for item in &items {
                    boundary_log_probs.push(item.start_log_prob);
                    boundary_log_probs.push(item.end_log_prob);
                }
                assign_local_aligned_words(segment, &items);
                completed_align_duration_s += segment_duration_s;
                if let Some(progress) = progress {
                    progress.report_fraction(duration_weighted_fraction(
                        completed_align_duration_s,
                        total_align_duration_s,
                    ));
                }
            }
            Ok((refined, boundary_log_probs))
        },
    );
    let (result, boundary_log_probs) = match result {
        Ok(result) => result,
        Err(error)
            if execution_context.is_canceled()
                || is_cooperative_cancel_reason(&error.to_string()) =>
        {
            return Err(BackendError::TranscriptionCanceled);
        }
        Err(error) => return Err(required_auxiliary_stage_error(error)),
    };
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    if let Some(progress) = progress {
        progress.complete_stage();
    }
    let audio_duration_s = prepared_audio.as_slice().len() as f32 / 16_000.0;
    let gate = crate::subtitle::evaluate_forced_alignment_gates(
        &result,
        &boundary_log_probs,
        audio_duration_s,
    );
    if let Ok(score) = gate {
        crate::stage_timing::log_detail_event(
            "forced_aligner",
            format_args!("stage=acoustic_confidence mean_log_prob={score:.4}"),
        );
    }
    crate::subtitle::apply_forced_alignment_gate_policy(transcription, result, gate, gate_policy)
        .map_err(|mismatch| BackendError::WordTimestampAlignmentFailed {
            reason: mismatch.to_string(),
        })
}

/// Converts real ForcedAligner execution milestones into a calibrated share of
/// one segment's work. Graph internals stay monolithic for peak memory and
/// throughput; these cumulative boundaries make the observable progress less
/// sparse without pretending to have layer-level completion signals.
pub(super) fn forced_aligner_inner_fraction(
    event: crate::models::qwen::ForcedAlignerProgressEvent,
    backend: crate::ggml_runtime::GgmlCpuGraphBackend,
) -> f64 {
    use crate::models::qwen::ForcedAlignerProgressEvent;

    // Cumulative medians measured by `forced_aligner_aux_audio_benchmark` on
    // the bound Q8_0 pack and 59.712 s reference fixture. CPU: mel=.01743,
    // audio=.25288, prompt=.25467, decoder=.99134, timestamp=.99952. M1 Metal:
    // mel=.06287, audio=.39172, prompt=.39563, decoder=.90061,
    // timestamp=.99865. Rounded values avoid false precision while explicit
    // `*Started` events describe monolithic graph work in flight. Unmeasured
    // generic GPU routes retain the conservative CPU profile.
    let (mel, audio, prompt, decoder, timestamp_span) = match backend {
        crate::ggml_runtime::GgmlCpuGraphBackend::Metal => (0.063, 0.392, 0.396, 0.901, 0.098),
        crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
        | crate::ggml_runtime::GgmlCpuGraphBackend::Gpu => (0.017, 0.253, 0.255, 0.991, 0.008),
    };
    match event {
        ForcedAlignerProgressEvent::MelReady | ForcedAlignerProgressEvent::AudioEncodingStarted => {
            mel
        }
        ForcedAlignerProgressEvent::AudioEncoded => audio,
        ForcedAlignerProgressEvent::PromptPrepared
        | ForcedAlignerProgressEvent::DecoderPrefillStarted => prompt,
        ForcedAlignerProgressEvent::DecoderPrefilled
        | ForcedAlignerProgressEvent::TimestampLogitsStarted { .. } => decoder,
        ForcedAlignerProgressEvent::TimestampLogits { completed, total } => {
            decoder + timestamp_span * f64::from(completed_work_fraction(completed, total))
        }
        ForcedAlignerProgressEvent::Finalized => 1.0,
    }
}

pub(super) fn forced_aligner_progress_detail(
    segment_index: usize,
    event: crate::models::qwen::ForcedAlignerProgressEvent,
) -> String {
    use crate::models::qwen::ForcedAlignerProgressEvent;

    let phase = match event {
        ForcedAlignerProgressEvent::MelReady => "mel_ready".to_string(),
        ForcedAlignerProgressEvent::AudioEncodingStarted => "audio_encoding".to_string(),
        ForcedAlignerProgressEvent::AudioEncoded => "audio_encoded".to_string(),
        ForcedAlignerProgressEvent::PromptPrepared => "prompt_prepared".to_string(),
        ForcedAlignerProgressEvent::DecoderPrefillStarted => "decoder_prefill".to_string(),
        ForcedAlignerProgressEvent::DecoderPrefilled => "decoder_prefilled".to_string(),
        ForcedAlignerProgressEvent::TimestampLogitsStarted { total } => {
            format!("timestamp_logits:0/{total}")
        }
        ForcedAlignerProgressEvent::TimestampLogits { completed, total } => {
            format!("timestamp_logits:{completed}/{total}")
        }
        ForcedAlignerProgressEvent::Finalized => "finalized".to_string(),
    };
    format!("forced_aligner segment={segment_index} phase={phase}")
}

pub(super) fn forced_alignment_error_to_backend(
    execution_context: &crate::RequestExecutionContext,
    reason: String,
) -> BackendError {
    if execution_context.is_canceled() || is_cooperative_cancel_reason(&reason) {
        BackendError::TranscriptionCanceled
    } else {
        BackendError::WordTimestampAlignmentFailed { reason }
    }
}

pub(super) fn forced_alignment_segment_sample_range(
    segment: &Segment,
    audio_samples: usize,
) -> Option<std::ops::Range<usize>> {
    let start_s = f64::from(segment.start).max(0.0);
    let end_s = f64::from(segment.end).max(start_s);
    let start = ((start_s * 16_000.0).floor() as usize).min(audio_samples);
    let end = ((end_s * 16_000.0).ceil() as usize).min(audio_samples);
    (start < end).then_some(start..end)
}

pub(super) fn assign_local_aligned_words(segment: &mut Segment, items: &[ForcedAlignItem]) {
    if items.is_empty() {
        return;
    }
    let offset = f64::from(segment.start);
    let segment_end = f64::from(segment.end);
    segment.words = items
        .iter()
        .map(|item| {
            let start = (offset + item.start_time_s).clamp(offset, segment_end);
            let end = (offset + item.end_time_s)
                .clamp(start, segment_end)
                .max(start);
            WordTimestamp {
                word: item.text.clone(),
                start: start as f32,
                end: end as f32,
                confidence: crate::subtitle::chosen_bin_probability(
                    item.start_log_prob,
                    item.end_log_prob,
                ),
            }
        })
        .collect();
}

/// Distributes forced-aligner word spans onto the (time-ordered,
/// non-overlapping) segments they fall into: each item's start time selects
/// the last segment whose own start is `<=` it (segments are sorted and cover
/// the whole file, so this always finds the enclosing segment for a
/// well-formed decode). A segment with no aligned words keeps its prior
/// (family-approximate) word list rather than being emptied -- most often
/// because there is exactly one segment and the whole item list lands in it.
#[cfg(test)]
pub(super) fn assign_aligned_words_to_segments(
    segments: &mut [Segment],
    items: &[ForcedAlignItem],
) {
    if segments.is_empty() || items.is_empty() {
        return;
    }
    let mut buckets: Vec<Vec<WordTimestamp>> = segments.iter().map(|_| Vec::new()).collect();
    for item in items {
        let segment_index = segments
            .iter()
            .rposition(|segment| f64::from(segment.start) <= item.start_time_s)
            .unwrap_or(0);
        buckets[segment_index].push(WordTimestamp {
            word: item.text.clone(),
            start: item.start_time_s as f32,
            end: item.end_time_s as f32,
            confidence: None,
        });
    }
    for (segment, bucket) in segments.iter_mut().zip(buckets) {
        if !bucket.is_empty() {
            segment.words = bucket;
        }
    }
}
