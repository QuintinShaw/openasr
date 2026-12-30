use super::*;

/// One slice's place in the concurrent pipeline: the slice itself, its sample
/// weight for progress, and whether it was suppressed as silent (silence is
/// decided once up front on the main thread, exactly as the serial loop does).
struct SlicePlanItem {
    slice: crate::longform::AudioSlice,
    slice_samples: u64,
    silent: bool,
}

/// A worker's decoded output for one slice, carried back to the main thread for
/// in-order assembly. Deliberately owns only the plain data the ordered
/// integration needs -- text, segments, truncation, GPU-fallback tag -- so
/// nothing family-specific or non-`Send` crosses the thread boundary.
struct DecodedSlice {
    text: String,
    segments: Vec<Segment>,
    truncation: Option<DecodeTruncation>,
    fallback: Option<SliceExecutionFallback>,
}

/// Borrowed context for one concurrent long-audio slice-pipeline run. Grouped
/// into a struct so the entry point stays one readable call instead of a
/// twenty-argument function.
pub(super) struct ConcurrentSlicePipeline<'a> {
    pub(super) width: usize,
    pub(super) slices: Vec<crate::longform::AudioSlice>,
    pub(super) source_timeline: &'a TimelineMap,
    pub(super) plan_audio: &'a PcmBuffer,
    pub(super) dispatch: &'a GgmlAsrExecutionDispatch,
    pub(super) execution_services: &'a Arc<NativeExecutionServices>,
    pub(super) verified_pack: &'a VerifiedPack,
    pub(super) selected_family: &'a GgmlFamilyAdapterDescriptor,
    pub(super) request_options: &'a GgmlAsrExecutionOptions,
    pub(super) execution_plan: &'a ExecutionPlan,
    pub(super) auto_gpu_policy: crate::ggml_runtime::AutoGpuPolicy,
    pub(super) execution_context: &'a Arc<crate::RequestExecutionContext>,
    pub(super) longform_options: &'a crate::LongFormOptions,
    pub(super) speaker_plan: SpeakerPlan,
    pub(super) decode_progress: &'a DecodeProgress,
    pub(super) assembler: &'a mut TranscriptAssembler,
    pub(super) ran_any_slice: &'a mut bool,
    pub(super) suppressed_slice_count: &'a mut usize,
    pub(super) degraded_slice_fallbacks: &'a mut Vec<(usize, SliceExecutionFallback)>,
    pub(super) truncated_slices: &'a mut Vec<String>,
    pub(super) truncated_decodes: &'a mut Vec<TruncatedDecode>,
    pub(super) speaker_scope_count: &'a mut usize,
}

/// Long-audio slice pipeline: decode up to `width` slices concurrently and
/// assemble their results in slice order.
///
/// This is the carry-light path (see module notes on `carry_prompt_mode`): the
/// cross-slice prompt carry the serial loop threads between slices is a strict
/// serial dependency, so the concurrent path drops it -- slice N+1 no longer
/// waits on slice N's transcript. The output is otherwise assembled from the
/// same per-slice results, in the same order, so it is byte-identical to the
/// serial path except where a family's decode genuinely depended on the carried
/// prompt.
///
/// The five correctness properties the concurrent path must preserve:
/// 1. Ordered assembly: workers finish out of order, results are routed back by
///    slice position and integrated strictly in slice order.
/// 2. Cancel / pause: each worker gates on the shared control at every slice
///    boundary (pause blocks it, cancel stops it), arms the ggml abort callback
///    on its own thread for mid-graph cancel, and the shared greedy driver still
///    polls cancel per token via the job-carried control.
/// 3. Progress: `DecodeProgress` accumulates atomically and the registry clamps
///    every report upward, so concurrent completions never move the bar back.
/// 4. Memory: `width` is already capacity-gated by the caller
///    (`effective_slice_pipeline_width`).
/// 5. Errors / truncation: a worker's error and truncated-slice facts are routed
///    back and integrated in order; the first (lowest-index) error fails the run
///    closed, exactly like the serial `?`.
pub(super) fn run_concurrent_slice_pipeline(
    pipeline: ConcurrentSlicePipeline,
) -> Result<(), BackendError> {
    let ConcurrentSlicePipeline {
        width,
        slices,
        source_timeline,
        plan_audio,
        dispatch,
        execution_services,
        verified_pack,
        selected_family,
        request_options,
        execution_plan,
        auto_gpu_policy,
        execution_context,
        longform_options,
        speaker_plan,
        decode_progress,
        assembler,
        ran_any_slice,
        suppressed_slice_count,
        degraded_slice_fallbacks,
        truncated_slices,
        truncated_decodes,
        speaker_scope_count,
    } = pipeline;

    // Pre-scan on the main thread: decide silence once (identical predicate to
    // the serial loop), fold each silent slice's share into progress up front,
    // and record which positions actually need a decode worker.
    let mut plan_items: Vec<SlicePlanItem> = Vec::with_capacity(slices.len());
    let mut decode_positions: Vec<usize> = Vec::new();
    for slice in slices {
        let slice_samples = slice.duration_samples() as u64;
        let relative_start = slice
            .content_start_sample
            .saturating_sub(slice.start_sample);
        let relative_end = slice
            .content_end_sample
            .saturating_sub(slice.start_sample)
            .min(slice.duration_samples());
        let chunk = &plan_audio[slice.start_sample..slice.end_sample];
        let silent = longform_options.suppress_silent_slices
            && is_effectively_silent(
                &chunk[relative_start..relative_end],
                longform_options.energy_silence_threshold_db,
            );
        if silent {
            decode_progress.complete_slice(slice_samples);
        } else {
            decode_positions.push(plan_items.len());
        }
        plan_items.push(SlicePlanItem {
            slice,
            slice_samples,
            silent,
        });
    }

    // Results routed back by slice position; silent positions stay `None`.
    let mut results: Vec<Option<Result<DecodedSlice, BackendError>>> =
        (0..plan_items.len()).map(|_| None).collect();

    if !decode_positions.is_empty() {
        let cursor = AtomicUsize::new(0);
        // Set on cancel or the first worker error so peers stop pulling new work
        // promptly instead of decoding slices whose result will be discarded.
        let stop = AtomicBool::new(false);
        let worker_count = width.min(decode_positions.len()).max(1);
        let (result_tx, result_rx) = mpsc::channel::<(usize, Result<DecodedSlice, BackendError>)>();
        let items = &plan_items;
        let decode_positions_ref = &decode_positions;
        let cursor_ref = &cursor;
        let stop_ref = &stop;
        // Concurrent slices are one request, not independent candidates.
        // Each worker still opens its own attempt journal, so without a
        // parent activation cohort they mint distinct exclusive gates and
        // fail closed with DeviceDomainBusy while a sibling's pack import
        // or runner-context is still pending. Install the request cohort
        // before capturing TLS so workers inherit it.
        let request_activation_cohort = crate::ActivationReservationContext::mint();
        let _request_activation_cohort =
            crate::models::native_execution_services::install_activation_reservation_context(Some(
                request_activation_cohort,
            ));
        // `thread::scope` does not inherit TLS. Capture the complete request
        // execution context once so every slice worker keeps the same broker,
        // Exact route namespace, telemetry, and transactional observation
        // parent as the request thread. Candidate attempts installed below the
        // worker then publish into that parent instead of silently losing the
        // evidence stream on concurrent long audio.
        let native_execution_context =
            crate::models::native_execution_services::current_native_execution_context();
        // The orchestration thread can sit above the per-candidate service
        // scope, so `current_native_execution_context()` is legitimately None
        // while an audit sink is still installed around the whole request.
        // Carry that parent independently; the worker's candidate transaction
        // will derive its attempt-local sink from it.
        let execution_observation_sink =
            crate::models::native_execution_services::current_execution_observation_sink();
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                let result_tx = result_tx.clone();
                let native_execution_context = native_execution_context.clone();
                let execution_observation_sink = execution_observation_sink.clone();
                scope.spawn(move || {
                    let _request_activation_cohort = crate::models::native_execution_services::install_activation_reservation_context(
                        Some(request_activation_cohort),
                    );
                    let _native_execution_context = native_execution_context.map(
                        crate::models::native_execution_services::install_native_execution_context,
                    );
                    let _execution_observation_sink = execution_observation_sink.map(
                        crate::models::native_execution_services::install_execution_observation_sink,
                    );
                    // Arm this worker thread's ggml abort callback when the
                    // request has a cancel source, so a mid-graph cancel aborts
                    // this worker too. Between-step cancel is already covered
                    // by the shared greedy driver's per-token control poll.
                    let _abort_guard = execution_context
                        .control
                        .arm_for_native_decode_if_cancellable();
                    loop {
                        if stop_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        // Slice-boundary pause/cancel gate, mirroring the serial
                        // loop: pause blocks this worker here; cancel stops it.
                        if execution_context.control.wait_at_slice_boundary()
                            == super::super::transcription_control::SliceBoundaryControl::Canceled
                        {
                            stop_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                        let next = cursor_ref.fetch_add(1, Ordering::Relaxed);
                        if next >= decode_positions_ref.len() {
                            break;
                        }
                        let pos = decode_positions_ref[next];
                        let item = &items[pos];
                        // Carry-light: no cross-slice prompt carry in the
                        // concurrent path (that is the serial dependency this
                        // path trades away for overlap).
                        let mut slice_options = request_options.clone();
                        slice_options.concurrent_slice_width = worker_count;
                        let chunk =
                            plan_audio.slice(item.slice.start_sample..item.slice.end_sample);
                        let outcome = run_dispatch_once_with_progress_and_policy(
                            dispatch,
                            execution_services,
                            verified_pack,
                            selected_family,
                            chunk,
                            slice_options,
                            execution_plan,
                            auto_gpu_policy,
                            execution_context,
                            decode_progress,
                            item.slice_samples,
                            &format!("concurrent-pos={pos}"),
                        )
                        .map(|(result, fallback)| DecodedSlice {
                            text: result.transcription.text,
                            segments: result.transcription.segments,
                            truncation: result.decode_truncation,
                            fallback,
                        });
                        let is_err = outcome.is_err();
                        if result_tx.send((pos, outcome)).is_err() {
                            break;
                        }
                        if is_err {
                            // First failure stops the pipeline (property 6):
                            // peers stop pulling, and the main thread returns the
                            // lowest-index error, matching the serial `?`.
                            stop_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                });
            }
            // Drop the main thread's spare sender so the receiver below ends once
            // every worker has finished and dropped its clone.
            drop(result_tx);
            for (pos, outcome) in result_rx {
                results[pos] = Some(outcome);
            }
        });
    }

    // Ordered integration on the main thread (property 1): replay the serial
    // loop's post-decode bookkeeping in slice order, so `slice_index`, the
    // provenance vectors, and the assembler see exactly the serial sequence.
    // `slice_index` is bumped only on a decoded (non-silent) slice, exactly as
    // the serial loop does, so the 1-based indices stamped into truncation and
    // GPU-fallback provenance match byte-for-byte.
    let mut slice_index = 0usize;
    let mut first_error: Option<BackendError> = None;
    for (position, item) in plan_items.into_iter().enumerate() {
        if item.silent {
            *suppressed_slice_count += 1;
            assembler.push_slice_result(SliceTranscript {
                slice: item.slice,
                text: String::new(),
                segments: Vec::new(),
                time_domain: SegmentTimeDomain::AbsoluteOriginal,
            });
            continue;
        }
        match results[position].take() {
            Some(Ok(decoded)) => {
                slice_index += 1;
                if let Some(fallback) = decoded.fallback {
                    degraded_slice_fallbacks.push((slice_index, fallback));
                }
                if let Some(truncation) = decoded.truncation {
                    let source_audio_range =
                        source_audio_range_for_slice(&item.slice, source_timeline);
                    truncated_slices.push(format_truncated_slice_provenance(
                        slice_index,
                        &truncation,
                        source_audio_range,
                    ));
                    truncated_decodes.push(TruncatedDecode {
                        slice_index: Some(slice_index),
                        truncation,
                    });
                }
                *ran_any_slice = true;
                let transcript = SliceTranscript {
                    slice: item.slice,
                    text: decoded.text,
                    segments: decoded.segments,
                    time_domain: SegmentTimeDomain::RelativeToSliceInput,
                };
                if speaker_plan == SpeakerPlan::InDecoder {
                    let scope = *speaker_scope_count;
                    *speaker_scope_count += 1;
                    assembler.push_slice_result_with_speaker_scope(transcript, scope);
                } else {
                    assembler.push_slice_result(transcript);
                }
            }
            // Keep the first (lowest-index) error so the returned failure matches
            // the serial `?`, which fails at the earliest bad slice.
            Some(Err(err)) if first_error.is_none() => {
                first_error = Some(err);
            }
            Some(Err(_)) => {}
            None => {
                // A decodable position with no result only happens when a worker
                // stopped early (a peer error already set `first_error`, or a
                // cancel, checked below). Nothing to integrate here.
            }
        }
    }

    // Cancel wins over a partial assembly (property 2 + 6): a cancel that raced
    // the workers leaves some positions undecoded, so surface it as the typed
    // cancel rather than a truncated transcript.
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    if let Some(err) = first_error {
        return Err(err);
    }
    Ok(())
}
