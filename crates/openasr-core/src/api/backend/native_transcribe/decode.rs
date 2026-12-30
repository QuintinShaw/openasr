use super::*;

pub(super) fn run_native_transcription_impl(
    mut request: TranscriptionRequest,
    execution_services: &Arc<NativeExecutionServices>,
    execution_intent: Option<ExecutionIntent>,
    runtime_pack_input: NativeRuntimePackInput,
    progress: &ProgressReporter,
) -> Result<NativeTranscriptionOutcome, BackendError> {
    // Captured up front and threaded explicitly through the dispatch calls
    // below (never a thread-local): every cooperative cancel checkpoint in
    // this function and the shared decode driver reads this same `Arc`.
    let execution_context = Arc::clone(&request.execution_context);
    // Taken up front before `requested_model_id` borrows `request`. The value
    // is already an immutable shared owner; moving it here preserves the
    // exact backing while later ASR/Voice-ID/aligner stages clone only views.
    let prepared_samples = request.prepared_samples.take();
    progress.enter_stage_indeterminate(TranscriptionStage::LoadModel);
    let model_resolve_started = Instant::now();
    let requested_model_id = normalize_and_validate_model_id(&request)?;
    let model_pack_path = request
        .model_pack_path
        .as_deref()
        .ok_or(BackendError::NativeModelPackPathRequired)?;
    let batch_file = matches!(&runtime_pack_input, NativeRuntimePackInput::BatchFile(_))
        && super::super::offline_file_request(&request);
    let verified_pack = match runtime_pack_input {
        NativeRuntimePackInput::CandidatePath => {
            let runtime_source =
                super::super::native_path::validate_local_native_runtime_source(model_pack_path)?;
            Arc::new(
                PackVerifier
                    .verify_runtime_source(runtime_source)
                    .map_err(|error| BackendError::NativeFailClosed {
                        reason: format!(
                            "runtime pack verification failed for '{}': {error}",
                            model_pack_path.display()
                        ),
                    })?,
            )
        }
        NativeRuntimePackInput::Verified(verified_pack)
        | NativeRuntimePackInput::BatchFile(verified_pack) => {
            if verified_pack.preflight().runtime_source().path() != model_pack_path {
                return Err(BackendError::NativeFailClosed {
                    reason: format!(
                        "verified runtime pack path '{}' does not match request path '{}'",
                        verified_pack.preflight().runtime_source().path().display(),
                        model_pack_path.display()
                    ),
                });
            }
            verified_pack
        }
    };
    if !matches!(verified_pack.route(), PackRoute::Asr { .. }) {
        return Err(BackendError::NativeFailClosed {
            reason: format!(
                "runtime pack '{}' is auxiliary and cannot execute as an ASR model",
                model_pack_path.display()
            ),
        });
    }
    let runtime_preflight = verified_pack.preflight();
    let selection_metadata = selection_metadata_from_gguf(&runtime_preflight.metadata);
    let selected_family = validate_runtime_source_and_select_adapter(
        requested_model_id,
        &verified_pack,
        &selection_metadata,
    )?;
    crate::models::qwen::rumble::validate_controls(
        request.rumble,
        crate::models::qwen::rumble::supports_controls(
            selected_family.model_architecture,
            &selection_metadata,
        ),
    )?;
    let emits_punctuation =
        emits_punctuation_for_model_architecture(selected_family.model_architecture);
    let request_execution_intent = execution_intent
        .unwrap_or_else(|| request_execution_intent(request.execution_target.clone()));
    let mut execution_plan = resolve_native_execution_plan(
        execution_services.as_ref(),
        &selected_family,
        request_execution_intent.clone(),
    )?;
    let auto_gpu_policy = crate::arch::family_auto_gpu_policy_for_model_architecture(
        selected_family.model_architecture,
    );
    // Fail closed up front on task/language a non-Whisper family cannot honor,
    // rather than silently transcribing or erroring deep in the decode loop.
    let language_mode = crate::models::language::resolve_language_mode(
        selected_family.language_family_hint,
        &runtime_preflight.metadata,
    );
    crate::api::backend::reject_unsupported_task_or_language(
        selected_family.adapter_id,
        language_mode,
        request.task.unwrap_or_default(),
        request.language.as_deref(),
    )?;
    // The effective source language to stamp on the finished transcription:
    // honest per the resolved mode, and None when the model does not determine it.
    let reported_language = crate::models::language::effective_reported_language(
        language_mode,
        request.language.as_deref(),
    );
    crate::api::backend::reject_unsupported_phrase_bias_for_model(
        selected_family.adapter_id,
        selected_family.model_family,
        super::super::native_runtime_descriptor_supports_phrase_bias(
            &selected_family,
            Some(runtime_preflight.tensor_index.as_ref()),
        ),
        request.phrase_bias.as_ref(),
    )?;
    // Resolve the one segmentation source for this request. Exactly one runs:
    // the family's own decode, or the external segment/embed/cluster pass --
    // never both, so nothing can overwrite the other's labels downstream.
    let speaker_plan = SpeakerPlan::resolve(
        request.voice_id || request.anonymous_diarize,
        selected_family.speaker_segmentation,
    );
    let selected_nemotron =
        request.voice_id_segmenter == crate::config::VoiceIdSegmenterPreference::Nemotron;
    if selected_nemotron {
        validate_nemotron_plan(
            speaker_plan,
            request.diarize_speakers,
            selected_family.adapter_id,
        )?;
    }
    if request.diarize_speakers.is_some() {
        // Fail closed instead of silently ignoring the clustering hint: it
        // needs Voice ID on, and only the external clustering path clusters.
        if !request.voice_id && !request.anonymous_diarize {
            return Err(BackendError::DiarizeSpeakersRequiresDiarization);
        }
        if speaker_plan == SpeakerPlan::InDecoder {
            return Err(BackendError::RequestOptionUnsupportedByModel {
                adapter: selected_family.adapter_id,
                option: "speakers hint",
                reason: "The model separates speakers in-decoder; the exact-speaker-count hint only applies to the external segment/embed/cluster path.",
            });
        }
    }
    reject_return_speaker_embeddings_for_plan(
        request.return_speaker_embeddings,
        speaker_plan,
        selected_family.adapter_id,
    )?;
    // OPENASR_TIMING=1 detail: model-pack path validation + gguf metadata/
    // tensor-index preflight + family/adapter selection, i.e. everything
    // above this point in the request path. Nested inside the coarse
    // `inference` stage the caller (`run_native_transcription`) already logs
    // unconditionally.
    crate::stage_timing::log_detail_stage(
        "native_transcribe",
        "model_resolve",
        model_resolve_started.elapsed(),
    );
    progress.report_fraction(1.0);
    progress.complete_stage();
    progress.enter_stage_indeterminate(TranscriptionStage::Prepare);
    let prepared_sample_attach_started = Instant::now();
    let prepared_audio = resolve_prepared_audio_samples(&request.input_path, prepared_samples)
        .map_err(|error| BackendError::NativeUnsupportedInputFormat {
            reason: error.to_string(),
        })?;
    let prepared_sample_attach_duration = prepared_sample_attach_started.elapsed();
    crate::stage_timing::log_stage(
        "native_transcribe",
        "prepared_sample_attach",
        prepared_sample_attach_duration,
    );
    if let Some(receipt) = execution_context.native_execution_receipt() {
        receipt.record_phase_duration(
            crate::RequestExecutionPhase::PreparedSampleAttach,
            prepared_sample_attach_duration,
        );
    }
    progress.report_fraction(1.0);
    progress.complete_stage();
    // Empty-but-valid PCM must reach the ASR family's established empty-input
    // behavior without first materializing Voice ID. No acoustic evidence can
    // produce a speaker label, so its effective speaker plan is off.
    let speaker_plan = if prepared_audio.is_empty() {
        SpeakerPlan::Off
    } else {
        speaker_plan
    };
    // Rebuild plan with known duration / speaker path so overall weights match
    // the remaining real stages (external: diarize+identify before decode;
    // in-decoder: identify after decode).
    if let Some(hint) = execution_context.file_preference.as_ref()
        && crate::NativeBackendBatch::short_sample_count(prepared_audio.len())
        && accepts_file_calibration(&request, emits_punctuation)
    {
        execution_plan.prefer_measured_file_route(hint, verified_pack.content_id());
    }
    let audio_duration_s = prepared_audio.len() as f32 / 16_000.0;
    let mut backend_class = progress_backend_class(&request_execution_intent);
    let external_diarize = speaker_plan == SpeakerPlan::External;
    let mut segmenter_kind = ProgressSegmenterKind::from_preference(request.voice_id_segmenter);
    progress.replace_plan(ProgressPlan::build(ProgressPlanInput {
        audio_duration_s,
        voice_id: speaker_plan != SpeakerPlan::Off,
        external_diarize,
        segmenter: segmenter_kind,
        punctuate: false, // postprocess rebuilds after emits_punctuation
        align: request_may_need_align(&request),
        backend: backend_class,
        persist: false,
    }));

    // Voice ID auxiliary load (embedder / segmenter packs) is not "准备中".
    // Re-enter LoadModel so the UI says "加载模型" until diarize/decode starts.
    if speaker_plan != SpeakerPlan::Off {
        progress.enter_stage_indeterminate(TranscriptionStage::LoadModel);
    }

    // Resolve the dependencies shared by every Voice ID path before probing
    // the external-only segmenter. This keeps the failure deterministic when
    // both packs are absent, avoids constructing either runtime on a known
    // incomplete stack, and still lets valid empty audio follow the family's
    // established empty-input behavior without auxiliary models.
    let nemotron = selected_nemotron && speaker_plan == SpeakerPlan::External;
    let needs_embedder = speaker_plan.needs_embedder(
        nemotron,
        request.voice_id,
        request.return_speaker_embeddings,
    );
    validate_recording_embedder(&request, needs_embedder)?;
    if nemotron && !crate::diarize::nemotron::pack_installed() {
        return Err(BackendError::ExternalDiarizationFailed {
            reason:
                "The selected nemotron-3-diarization pack is missing. Install it before retrying."
                    .to_string(),
        });
    }
    if speaker_plan == SpeakerPlan::External
        && !nemotron
        && crate::diarize::segment::selected_segmenter_pack(request.voice_id_segmenter).is_none()
    {
        return Err(BackendError::DiarizationSegmenterUnavailable);
    }

    let external_diarizer_plan = if speaker_plan == SpeakerPlan::External && !nemotron {
        Some(
            crate::diarize::external::PreparedExternalDiarizer::prepare(request.voice_id_segmenter)
                .map_err(external_diarization_error_to_backend)?,
        )
    } else {
        None
    };
    // Once prepare pins the real segmenter, rebuild weights (Auto may have
    // selected DiariZen, which is heavier than the provisional Auto profile).
    if let Some(ref prepared) = external_diarizer_plan {
        let resolved = progress_segmenter_kind_for_provider(prepared.segmenter_provider());
        if resolved != segmenter_kind {
            segmenter_kind = resolved;
            progress.replace_plan(ProgressPlan::build(ProgressPlanInput {
                audio_duration_s,
                voice_id: speaker_plan != SpeakerPlan::Off,
                external_diarize,
                segmenter: segmenter_kind,
                punctuate: false,
                align: request_may_need_align(&request),
                backend: backend_class,
                persist: false,
            }));
            // replace_plan restores the open stage; keep LoadModel visible
            // while auxiliary packs are still materializing.
            if speaker_plan != SpeakerPlan::Off {
                progress.enter_stage_indeterminate(TranscriptionStage::LoadModel);
            }
        }
    }

    let audio_duration_seconds = prepared_audio.len() as f32 / 16_000.0;
    // Stream-VAD, ReDimNet, and the segmenter admit through SystemMemoryOwner,
    // which requires the process-wide broker. Install NES before materialize,
    // not only around compute_speaker_attribution: 0.1.37 --diarize failed
    // closed with VadUnavailable because admission ran with no broker.
    let _voice_id_memory_context = (speaker_plan != SpeakerPlan::Off).then(|| {
        crate::models::native_execution_services::install_native_execution_services(
            execution_services.as_ref(),
        )
    });
    let speaker_runtime = if !needs_embedder {
        None
    } else {
        Some(
            crate::diarize::embed::PolicyResolvedSpeakerRuntime::load_with_preference(
                Arc::clone(execution_services),
                request_execution_intent.clone(),
                request.voice_id_embedder,
            )
            .map_err(|error| BackendError::NativeFailClosed {
                reason: format!("could not construct the admitted speaker runtime: {error}"),
            })?
            .ok_or(BackendError::DiarizationNotSupported { backend: "native" })?,
        )
    };
    let external_diarizer = if let Some(prepared) = external_diarizer_plan {
        let speaker_runtime = speaker_runtime
            .as_ref()
            .expect("external speaker plan materialized speaker runtime");
        Some(
            prepared
                .materialize(
                    Arc::clone(execution_services),
                    request_execution_intent.clone(),
                    speaker_runtime.shared_embedder(),
                )
                .map_err(external_diarization_error_to_backend)?,
        )
    } else {
        None
    };
    if speaker_plan != SpeakerPlan::Off {
        progress.report_fraction(1.0);
        progress.complete_stage();
    }
    let voice_id_embedder = speaker_runtime
        .as_ref()
        .map(|runtime| runtime.shared_embedder());
    // Compute speaker turns up front (independent of the transcript) so they can
    // be attributed onto whichever transcription path runs below.
    let voice_id_audio = voice_id_audio_view(&prepared_audio, speaker_plan);
    let export_policy = request
        .return_speaker_embeddings
        .then_some(request.speaker_embedding_policy);
    let speaker_turns = if nemotron {
        let started = Instant::now();
        progress.enter_stage(TranscriptionStage::Diarize);
        let segment_progress = progress.clone();
        let observer = crate::api::backend::WorkProgressObserver::new(move |done, total| {
            segment_progress.report_fraction(completed_work_fraction(done, total));
        });
        let samples = prepared_audio.full_slice();
        let (timeline, budget) = crate::diarize::nemotron::diarize(
            samples.clone(),
            Arc::clone(execution_services),
            request_execution_intent.clone(),
            request.inference_threads,
            &|| execution_context.is_canceled(),
            &observer,
        )?;
        let mut attribution = finish_speaker_attribution(
            timeline,
            samples,
            voice_id_embedder.as_deref(),
            request.voice_id,
            export_policy,
            &execution_context,
            progress,
            started,
        )?;
        attribution._turn_budget = budget;
        attribution
    } else if let Some(diarizer) = external_diarizer.as_ref() {
        let hint = match request.diarize_speakers {
            Some(speakers) => crate::diarize::contract::DiarizeHint::NumSpeakers(speakers),
            None => crate::diarize::contract::DiarizeHint::Auto,
        };
        compute_speaker_attribution(
            diarizer,
            voice_id_audio
                .as_ref()
                .expect("external speaker plan retains a Voice ID PCM view")
                .clone(),
            voice_id_embedder
                .as_deref()
                .expect("external speaker plan has a resolved embedder"),
            hint,
            request.voice_id,
            &execution_context,
            progress,
        )?
    } else {
        SpeakerAttribution::default()
    };
    // Copy centroids while the embedder is still live. External plans drop the
    // ReDimNet lease before ASR admission; the payload is then just data.
    let speaker_embeddings = speaker_embeddings_payload(
        export_policy,
        speaker_plan,
        &speaker_turns.timeline,
        voice_id_embedder.as_deref(),
    )?;
    // External attribution is pure data at this point: both the timeline and
    // enrolled-person assignments have been copied out of the auxiliary
    // runtimes. Do not retain the segmenter/ReDimNet candidate leases while
    // the primary ASR candidate is admitted. In-decoder identity still needs
    // the shared embedder after decode, so only that plan carries it forward.
    let voice_id_embedder = (speaker_plan == SpeakerPlan::InDecoder)
        .then_some(voice_id_embedder)
        .flatten();
    drop(external_diarizer);
    drop(speaker_runtime);
    let dispatch = execution_services.offline_dispatch();
    use crate::arch::DefaultFilePolicy;
    let file_policy =
        default_file_policy(&request, speaker_plan, selected_family.model_architecture);
    let planned_file = match file_policy {
        Some(DefaultFilePolicy::Conditional {
            provenance,
            matches,
            plan,
        }) if audio_duration_seconds > DEFAULT_NATIVE_LONGFORM_AUTO_TRIGGER_SECONDS
            && matches(&selection_metadata) =>
        {
            plan(&prepared_audio, &|| execution_context.is_canceled())
                .map_err(|error| {
                    longform_planning_error_to_backend(LongFormSlicePlanningError::Planning(error))
                })?
                .map(|(options, plan)| (options, plan, provenance))
        }
        _ => None,
    };
    let longform_resolution = if let Some((options, _, provenance)) = &planned_file {
        NativeLongformPolicyResolution {
            options: options.clone(),
            provenance: vec![(*provenance).to_owned()],
        }
    } else if let Some(DefaultFilePolicy::Fixed {
        options,
        provenance,
        ..
    }) = file_policy
    {
        NativeLongformPolicyResolution {
            options: options(prepared_audio.len()),
            provenance: vec![provenance.to_owned()],
        }
    } else {
        resolve_native_longform_policy(
            request.longform.as_ref(),
            audio_duration_seconds,
            selected_family.model_architecture,
        )
    };
    let longform_options = longform_resolution.options.clone();
    let run_longform = !matches!(longform_options.mode, LongFormMode::Off);
    let execution_longform =
        (!matches!(longform_options.mode, LongFormMode::Off)).then(|| longform_options.clone());
    let mut request_options = GgmlAsrExecutionOptions::from_transcription_request_with_phrase_bias(
        request.language.clone(),
        request.prompt.clone(),
        request.phrase_bias.clone(),
        execution_longform,
    );
    if batch_file && crate::NativeBackendBatch::short_sample_count(prepared_audio.len()) {
        let width =
            crate::models::native_execution_services::current_file_batch_width().unwrap_or(1);
        request_options.concurrent_slice_width = dispatch
            .offline_batching(&selected_family, None)
            .file_decoder_width(width);
    }
    request_options.rumble = request.rumble;
    request_options.task = request.task.unwrap_or_default();
    request_options.inference_threads = request.inference_threads.map(usize::from);
    request_options.serve_batch = crate::models::serve_batch_env::ServeBatchPolicy {
        max_native_sessions: request.serve_batch_max_native_sessions.unwrap_or(1).max(1),
    };
    // VAD diarization needs word anchors to split multi-speaker transcript
    // segments at speaker-turn boundaries (X-ASR batch emits one monolithic
    // segment for the whole file). For most native families word timings are
    // free — pure post-processing of token emission times already captured
    // during decode — so force them on while diarizing and strip them from the
    // result below when the caller did not ask for word timestamps. Whisper is
    // the exception: user-requested word timestamps switch its decode path to
    // collect cross-attention (and disable cross flash attention), which can
    // perturb the transcript via FP accumulation differences. The
    // forced-for-diarization marker below tells whisper to keep the decode
    // path identical to a non-diarized run and derive word anchors post hoc
    // from the generated tokens instead.
    // Every family's transcript is re-segmented into subtitle-grade cues after
    // decode (see `cue_segmentation`); the splitter needs word anchors to place
    // cue boundaries. For all families except whisper these are free -- pure
    // post-processing of decode-time emission/token times already captured
    // during decode -- so force them on and strip them again if the caller did
    // not ask for them. Whisper is the exception: user-requested word timestamps
    // switch its decode path to collect cross-attention (which can perturb the
    // transcript), so it is left alone here and its cues fall back to
    // proportional splitting when a segment exceeds the caps.
    let force_word_timestamps_for_segmentation = matches!(
        selected_family.word_timestamps,
        crate::arch::OpenAsrWordTimestampStrategy::DecodeInvariant
    ) && !request.word_timestamps;
    let external_speakers = speaker_plan == SpeakerPlan::External;
    request_options.word_timestamps =
        request.word_timestamps || external_speakers || force_word_timestamps_for_segmentation;
    let strip_forced_word_timestamps =
        (external_speakers || force_word_timestamps_for_segmentation) && !request.word_timestamps;
    request_options.word_timestamps_forced_for_diarization = strip_forced_word_timestamps;
    // Decode-sensitive families preserve their ordinary decode when words
    // are forced only for speaker attribution. Their batch lane also produces
    // post-hoc estimates; batch eligibility is not proof of cross-attention
    // anchors even if a particular request ultimately executes serially.
    let word_timestamp_source = if (strip_forced_word_timestamps
        || request_options.serve_batch.enabled())
        && selected_family.word_timestamps
            == crate::arch::OpenAsrWordTimestampStrategy::DecodeSensitive
    {
        crate::arch::WordTimestampSource::NativeApproximate
    } else {
        selected_family.word_timestamp_source
    };
    // Only the in-decoder path consumes this flag; the external
    // VAD + speaker-embedder pass runs separately. `SpeakerPlan` already made
    // the two mutually exclusive, and this is where that decision reaches the
    // family executor.
    request_options.in_decoder_speakers = speaker_plan == SpeakerPlan::InDecoder;
    let primary_candidate = execution_plan
        .candidates()
        .first()
        .expect("execution policy plans are non-empty");
    let resolved_runtime_for_request =
        crate::models::device_greedy_token::resolved_runtime_for_family_candidate(
            primary_candidate,
            auto_gpu_policy,
            selected_family.adapter_id,
            decode_logits_consumers_for_options(selected_family.adapter_id, &request_options),
        );
    // Actual device class after candidate selection: Auto may land on Metal/GPU
    // even though the intent-only provisional plan used AutoOrCpu weights.
    let resolved_backend_class =
        progress_backend_class_for_resolved(resolved_runtime_for_request.backend());
    if resolved_backend_class != backend_class {
        backend_class = resolved_backend_class;
        progress.replace_plan(ProgressPlan::build(ProgressPlanInput {
            audio_duration_s,
            voice_id: speaker_plan != SpeakerPlan::Off,
            external_diarize,
            segmenter: segmenter_kind,
            punctuate: false,
            align: request_may_need_align(&request),
            backend: backend_class,
            persist: false,
        }));
    }
    // Per-request diagnostics line (source/model/quant/backend/audio shape) --
    // logged once here, after model resolution and audio prep have both
    // succeeded and the backend label is resolvable, and before decode
    // dispatch. Deliberately excludes `request.input_path`/
    // `request.display_file_name` and any decoded/transcribed text: see
    // `request_context`'s module doc for the privacy contract.
    log_request_context(
        request.source,
        requested_model_id,
        &quant_tag_for_log(requested_model_id, runtime_preflight.runtime_source.path()),
        native_runtime_backend_label(resolved_runtime_for_request.backend()),
        audio_duration_seconds,
        request.source_container.as_deref(),
        request.source_sample_rate_hz,
        request.source_channels,
    );
    let mut longform_metadata: Option<TranscriptionLongFormMetadata> = None;
    // Decodes that stopped short of their own audio, for every exit path of
    // this function. Declared out here rather than inside the long-form block
    // because the single-pass path can truncate too -- and that is the case
    // with no long-form metadata to hide the fact in, which is exactly how a
    // short recording used to come back silently cut with a success status.
    let mut truncated_decodes: Vec<TruncatedDecode> = Vec::new();
    if run_longform {
        let (mut plan, vad_engine_label) = if let Some((_, plan, _)) = planned_file {
            (plan, None)
        } else if let Some(DefaultFilePolicy::Fixed { plan, .. }) = file_policy {
            let plan =
                plan(&prepared_audio, &|| execution_context.is_canceled()).map_err(|error| {
                    longform_planning_error_to_backend(LongFormSlicePlanningError::Planning(error))
                })?;
            (plan, None)
        } else {
            let vad_execution_plan = resolve_longform_vad_execution_plan(
                execution_services.as_ref(),
                &request_execution_intent,
            )?;
            let vad_activation_quote =
                crate::models::native_execution_services::CandidateActivationQuoteSource::Declared(
                    crate::diarize::vad::FireRedStreamVadModel::system_memory_quote().map_err(
                        |reason| BackendError::NativeFailClosed {
                            reason: format!("longform Stream-VAD resident quote failed: {reason}"),
                        },
                    )?,
                );
            let (plan, vad_engine_label) = run_auxiliary_stage_with_policy(
                execution_services.as_ref(),
                &vad_execution_plan,
                "longform-vad",
                vad_activation_quote,
                |candidate| {
                    let (vad_provider, vad_engine_label) =
                        resolve_longform_vad_provider(
                            &longform_options,
                            resolved_runtime_for_candidate(
                                candidate,
                                crate::diarize::vad::STREAM_VAD_OFFLINE_AUTO_GPU_POLICY,
                            )
                            .backend(),
                            candidate.placement,
                        )?;
                    let plan = plan_longform_slices_with_materialization_gate(
                        &prepared_audio,
                        16_000,
                        &longform_options,
                        Some(vad_provider.as_ref()),
                        &|| execution_context.is_canceled(),
                        |packed_samples| {
                            // Packing a VAD timeline creates a second, recording-sized
                            // PCM buffer. Reject a known-impossible allocation before
                            // materializing it, while retaining broker headroom for
                            // driver and backend allocations outside OpenASR owners.
                            let packed_bytes = u64::try_from(packed_samples)
                                .unwrap_or(u64::MAX)
                                .saturating_mul(std::mem::size_of::<f32>() as u64);
                            let headroom_bytes =
                                execution_services.memory_broker().minimum_headroom_bytes();
                            let required_bytes = packed_bytes.saturating_add(headroom_bytes);
                            if let Some(available_bytes) = crate::host::host_available_memory_bytes()
                                && available_bytes < required_bytes
                            {
                                return Err(BackendError::NativeInsufficientHostMemory {
                                    reason: format!(
                                        "longform packed-audio materialization needs {packed_bytes} bytes in addition to broker headroom ({headroom_bytes} bytes), but only {available_bytes} bytes are currently available"
                                    ),
                                });
                            }
                            Ok(())
                        },
                    )
                    .map_err(longform_planning_error_to_backend)?;
                    Ok((plan, vad_engine_label))
                },
            )
            .map_err(required_auxiliary_stage_error)?;
            (plan, Some(vad_engine_label))
        };
        let plan_stats = plan.stats.clone();
        let mut longform_provenance =
            combined_longform_provenance(&longform_resolution.provenance, &plan_stats.provenance);
        // Record which VAD engine actually ran, so the slice-kind label (which
        // reflects the slicing algorithm) is never mistaken for the provider.
        if let Some(vad_engine_label) = vad_engine_label {
            longform_provenance.push(format!("core.native.vad.engine:{vad_engine_label}"));
        }
        request_options.longform_chunk_count_hint = Some(plan_stats.chunk_count);
        let multichunk_on_metal = should_prefer_cpu_decoder_for_multichunk_metal(
            selected_family.model_architecture,
            &request_execution_intent,
            plan_stats.chunk_count,
            resolved_runtime_for_request.backend(),
        );
        if multichunk_on_metal {
            request_options.auto_prefer_cpu_decoder_for_multichunk_metal = true;
        }
        if multichunk_on_metal {
            longform_provenance.push(
                "core.native.longform.policy:cohere-metal-multichunk-prefer-cpu-decoder"
                    .to_string(),
            );
        }
        let slice_kind_summary = summarize_slice_kinds(&plan.slices);
        let has_processed_audio = plan.processed_audio.is_some();
        let timeline_kind = if has_processed_audio {
            "packed"
        } else {
            "identity"
        };
        if plan.slices.is_empty() {
            return Ok(NativeTranscriptionOutcome {
                transcription: Transcription {
                    truncated_decodes: Vec::new(),
                    unnamed_speakers: Vec::new(),
                    text: String::new(),
                    segments: Vec::new(),
                    longform: Some(build_longform_metadata(
                        &longform_options,
                        plan_stats.chunk_count,
                        plan_stats.skipped_silent_chunks,
                        plan_stats.duplicate_merge_count,
                        slice_kind_summary,
                        timeline_kind,
                        &longform_provenance,
                        resolved_runtime_for_request.backend(),
                    )),
                    language: reported_language.clone(),
                    ..Default::default()
                },
                prepared_audio,
                emits_punctuation,
                word_timestamp_source,
                speaker_finalization: SpeakerFinalizationContext {
                    attribution: speaker_turns,
                    embedder: voice_id_embedder,
                    plan: speaker_plan,
                    scope_by_segment: Vec::new(),
                    name_enrolled: request.voice_id,
                    speaker_embeddings,
                },
                progress_backend: backend_class,
                progress_segmenter: segmenter_kind,
            });
        }
        if has_processed_audio || plan.slices.len() > 1 {
            let mut assembler =
                TranscriptAssembler::new(plan.timeline.clone(), SegmentMergePolicy::default())
                    .with_approximate_word_timestamps(
                        word_timestamp_source.has_synthetic_word_spans(),
                    );
            let mut rolling_prompt = request_options.prompt.clone().unwrap_or_default();
            let mut rolling_prompt_token_ids: Vec<u32> = Vec::new();
            let carry_prompt_mode =
                longform_prompt_carry_mode(&longform_options, selected_family.model_architecture);
            let mut ran_any_slice = false;
            let mut suppressed_slice_count = 0usize;
            // Silence packing necessarily creates different samples; move
            // that Vec into one new immutable backing. Identity plans clone
            // only the original backing handle. Every slice below is a range
            // view into whichever one applies.
            let plan_audio = plan
                .processed_audio
                .take()
                .map(PcmBuffer::from_vec)
                .unwrap_or_else(|| prepared_audio.clone());
            // Publish per-slice decode progress for the UI, weighted by each
            // slice's audio samples so the bar tracks decode time rather than slice
            // number. The forced-align refine (if any) continues the same monotonic
            // bar from the outer wrapper; the run-scoped handle removes this
            // request's registry entry on any exit. `word_timestamps_refine`
            // reserves headroom for that phase.
            let total_decode_samples: u64 = plan
                .slices
                .iter()
                .map(|slice| slice.duration_samples() as u64)
                .sum();
            let decode_progress = DecodeProgress::begin(progress.clone(), total_decode_samples);
            // In-session pause/cancel control for this in-flight transcription,
            // carried explicitly on `request.execution_context` (never a
            // thread-local). Checked at each slice boundary (L0): a cancel
            // unwinds cleanly with `TranscriptionCanceled` (dropping the
            // assembler and progress guard), and a pause blocks the worker here
            // until resume or cancel. The shared seq2seq greedy driver also
            // polls cancel at each token step (L1) so cancel does not wait for
            // the end of a long slice. A detached context (CLI / no control
            // registered) never trips either check, leaving the decode
            // byte-identical to before.
            let mut slice_index = 0usize;
            let mut degraded_slice_fallbacks: Vec<(usize, SliceExecutionFallback)> = Vec::new();
            // Slices whose decode stopped short of their own audio, rendered
            // for the provenance string channel (see
            // `format_truncated_slice_provenance`).
            let mut truncated_slices: Vec<String> = Vec::new();
            // Monotonic identity assigned to every slice that actually decoded
            // with an in-decoder speaker model. The assembler carries this
            // provenance beside each surviving segment through overlap trim and
            // de-duplication, so final identity matching never guesses a slice
            // from its timestamp.
            let mut speaker_scope_count = 0usize;
            // Production always runs serially, preserving cross-slice carry.
            #[cfg(test)]
            let pipeline_width =
                if plan.slices.len() > 1 && request.test_slice_pipeline_width.is_some() {
                    let batching = offline_batching(
                        execution_services,
                        &selected_family,
                        runtime_preflight,
                        &execution_plan,
                    );
                    effective_slice_pipeline_width(
                        test_slice_pipeline_requested_width(
                            request.test_slice_pipeline_width,
                            batching.shared_slice_limit(),
                        ),
                        &plan.slices,
                        runtime_preflight,
                        &execution_plan,
                        batching,
                    )
                } else {
                    1
                };
            match plan.slices {
                #[cfg(test)]
                slices if pipeline_width > 1 => {
                    run_concurrent_slice_pipeline(ConcurrentSlicePipeline {
                        width: pipeline_width,
                        slices,
                        source_timeline: &plan.timeline,
                        plan_audio: &plan_audio,
                        dispatch,
                        execution_services,
                        verified_pack: verified_pack.as_ref(),
                        selected_family: &selected_family,
                        request_options: &request_options,
                        execution_plan: &execution_plan,
                        auto_gpu_policy,
                        execution_context: &execution_context,
                        longform_options: &longform_options,
                        speaker_plan,
                        decode_progress: &decode_progress,
                        assembler: &mut assembler,
                        ran_any_slice: &mut ran_any_slice,
                        suppressed_slice_count: &mut suppressed_slice_count,
                        degraded_slice_fallbacks: &mut degraded_slice_fallbacks,
                        truncated_slices: &mut truncated_slices,
                        truncated_decodes: &mut truncated_decodes,
                        speaker_scope_count: &mut speaker_scope_count,
                    })?;
                }
                slices => {
                    let mut retry_budget = 12usize;
                    for slice in slices {
                        if execution_context.control.wait_at_slice_boundary()
                            == super::super::transcription_control::SliceBoundaryControl::Canceled
                        {
                            return Err(BackendError::TranscriptionCanceled);
                        }
                        let slice_samples = slice.duration_samples() as u64;
                        let relative_start = slice
                            .content_start_sample
                            .saturating_sub(slice.start_sample);
                        let relative_end = slice
                            .content_end_sample
                            .saturating_sub(slice.start_sample)
                            .min(slice.duration_samples());
                        let chunk = plan_audio.slice(slice.start_sample..slice.end_sample);
                        if longform_options.suppress_silent_slices
                            && is_effectively_silent(
                                &chunk[relative_start..relative_end],
                                longform_options.energy_silence_threshold_db,
                            )
                        {
                            suppressed_slice_count += 1;
                            assembler.push_slice_result(SliceTranscript {
                                slice,
                                text: String::new(),
                                segments: Vec::new(),
                                time_domain: SegmentTimeDomain::AbsoluteOriginal,
                            });
                            decode_progress.complete_slice(slice_samples);
                            continue;
                        }
                        let mut slice_options = request_options.clone();
                        match carry_prompt_mode {
                            LongformPromptCarryMode::Disabled => {}
                            LongformPromptCarryMode::Text => {
                                let trimmed = rolling_prompt.trim();
                                if !trimmed.is_empty() {
                                    slice_options.prompt = Some(trimmed.to_string());
                                }
                            }
                            LongformPromptCarryMode::TokenHistory => {
                                if !rolling_prompt_token_ids.is_empty() {
                                    slice_options.prompt = None;
                                    slice_options.prompt_token_ids =
                                        Some(rolling_prompt_token_ids.clone());
                                }
                            }
                        }
                        slice_index += 1;
                        let slice_decode_started = Instant::now();
                        let (result, slice_execution_fallback) =
                            run_dispatch_once_with_progress_and_policy(
                                dispatch,
                                execution_services,
                                verified_pack.as_ref(),
                                &selected_family,
                                chunk,
                                slice_options,
                                &execution_plan,
                                auto_gpu_policy,
                                &execution_context,
                                &decode_progress,
                                slice_samples,
                                &format!("index={slice_index}"),
                            )?;
                        if let Some(fallback) = slice_execution_fallback {
                            degraded_slice_fallbacks.push((slice_index, fallback));
                        }
                        // OPENASR_TIMING=1 detail: per-longform-slice decode time.
                        // Coarse by default (only the whole-request `inference` stage
                        // is logged unconditionally) since a long recording can chunk
                        // into many slices -- one line per slice would be noisy for
                        // the always-on tier.
                        crate::stage_timing::log_detail_event(
                            "native_transcribe",
                            format_args!(
                                "stage=longform_slice_decode index={slice_index} samples={slice_samples} duration_ms={:.3} input_start_sample={} input_end_sample={} content_start_sample={} content_end_sample={}",
                                slice_decode_started.elapsed().as_secs_f64() * 1000.0,
                                slice.start_sample,
                                slice.end_sample,
                                slice.content_start_sample,
                                slice.content_end_sample
                            ),
                        );
                        // Retry only serial, independent speech decodes. In-decoder
                        // speaker IDs and token histories cannot cross retry scopes.
                        let recovered = if speaker_plan != SpeakerPlan::InDecoder
                            && carry_prompt_mode != LongformPromptCarryMode::TokenHistory
                            && let Some(truncation) = &result.decode_truncation
                        {
                            try_recover_degenerate_repeat_slice(
                                &plan_audio,
                                &slice,
                                &result.transcription.text,
                                truncation,
                                &mut retry_budget,
                                |sub| {
                                    if execution_context.control.wait_at_slice_boundary()
                                    == super::super::transcription_control::SliceBoundaryControl::Canceled
                                {
                                    return Err(BackendError::TranscriptionCanceled);
                                }
                                    let (retry, fallback) =
                                        run_dispatch_once_with_progress_and_policy(
                                            dispatch,
                                            execution_services,
                                            verified_pack.as_ref(),
                                            &selected_family,
                                            plan_audio.slice(sub.start_sample..sub.end_sample),
                                            request_options.clone(),
                                            &execution_plan,
                                            auto_gpu_policy,
                                            &execution_context,
                                            &decode_progress,
                                            0, // Parent already paid for these samples.
                                            &format!("index={slice_index}.r{}", sub.index),
                                        )?;
                                    if let Some(fallback) = fallback {
                                        degraded_slice_fallbacks.push((slice_index, fallback));
                                    }
                                    Ok(retry)
                                },
                            )?
                        } else {
                            None
                        };
                        if let Some(RepeatRecovery { parts, gap }) = recovered {
                            if let Some(missing) = gap {
                                // The guarded sub-decode was discarded in full. Never
                                // reuse its local anchor as a parent-relative offset.
                                let truncation = DecodeTruncation {
                                    reason: DecodeTruncationReason::DegenerateRepeatGuard,
                                    transcript_covers_up_to_seconds: None,
                                };
                                truncated_slices.push(format_truncated_slice_provenance(
                                    slice_index,
                                    &truncation,
                                    source_audio_range_for_slice(&missing, &plan.timeline),
                                ));
                                truncated_decodes.push(TruncatedDecode {
                                    slice_index: Some(slice_index),
                                    truncation,
                                });
                            }
                            longform_provenance.push(format!(
                                "core.native.decode.repeat-recovery:slice={slice_index},parts={}",
                                parts.len()
                            ));
                            for part in parts {
                                if carry_prompt_mode == LongformPromptCarryMode::Text {
                                    rolling_prompt = append_context_tail(
                                        &rolling_prompt,
                                        &part.text,
                                        longform_options.max_context_chars,
                                    );
                                }
                                assembler.push_slice_result(part);
                            }
                            ran_any_slice = true;
                            continue;
                        }
                        // Destructure instead of `result.clone().into_transcription()`:
                        // the fields are consumed below and nothing needs `result`
                        // as a whole afterwards, so there is nothing left to clone.
                        let GgmlAsrExecutionResult {
                            transcription,
                            carry_context,
                            decode_truncation,
                        } = result;
                        if let Some(truncation) = decode_truncation {
                            // A slice whose decode gave up partway is a degraded
                            // result, not a normal one: the audio after this point is
                            // absent from the transcript. Carried structurally on the
                            // returned transcript (so every output format can see it)
                            // AND summarized in the same provenance channel as the
                            // other "this run did not behave like the naive default"
                            // facts, rather than left as a log line the caller never
                            // sees.
                            let source_audio_range =
                                source_audio_range_for_slice(&slice, &plan.timeline);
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
                        ran_any_slice = true;
                        match carry_prompt_mode {
                            LongformPromptCarryMode::Disabled => {}
                            LongformPromptCarryMode::Text => {
                                if !transcription.text.trim().is_empty() {
                                    rolling_prompt = append_context_tail(
                                        &rolling_prompt,
                                        &transcription.text,
                                        longform_options.max_context_chars,
                                    );
                                }
                            }
                            LongformPromptCarryMode::TokenHistory => {
                                if let Some(prompt_token_ids) =
                                    carry_context.and_then(|context| context.prompt_token_ids)
                                {
                                    rolling_prompt_token_ids = prompt_token_ids;
                                }
                            }
                        }
                        let transcript = SliceTranscript {
                            slice,
                            text: transcription.text,
                            segments: transcription.segments,
                            time_domain: SegmentTimeDomain::RelativeToSliceInput,
                        };
                        if speaker_plan == SpeakerPlan::InDecoder {
                            let scope = speaker_scope_count;
                            speaker_scope_count += 1;
                            assembler.push_slice_result_with_speaker_scope(transcript, scope);
                        } else {
                            assembler.push_slice_result(transcript);
                        }
                    }
                }
            }
            // Decode stage complete; merge/resegment is short and folds into
            // later project / postprocess stages rather than a fixed ceiling.
            decode_progress.report_stage_fraction(1.0);
            progress.complete_stage();
            if !degraded_slice_fallbacks.is_empty() {
                let fallback_facts: Vec<String> = degraded_slice_fallbacks
                    .iter()
                    .map(|(index, fallback)| {
                        let failed = fallback
                            .failures
                            .iter()
                            .map(|(candidate, failure)| {
                                format!(
                                    "{}:{:?}:{:?}",
                                    candidate.device.route.provider,
                                    candidate.placement,
                                    failure.kind
                                )
                            })
                            .collect::<Vec<_>>()
                            .join("+");
                        format!(
                            "{index}[{failed}->{}:{:?}]",
                            fallback.selected.device.route.provider, fallback.selected.placement
                        )
                    })
                    .collect();
                longform_provenance.push(format!(
                    "core.native.execution.candidate-fallback:slices={}",
                    fallback_facts.join(";")
                ));
            }
            if !truncated_slices.is_empty() {
                longform_provenance.push(format!(
                    "core.native.decode.truncated:slices={}",
                    truncated_slices.join(";")
                ));
            }
            let (assembled, assemble_stats, speaker_scope_by_segment) =
                assembler.into_parts_with_speaker_scopes();
            let mut run_metadata = build_longform_metadata(
                &longform_options,
                plan_stats.chunk_count,
                plan_stats
                    .skipped_silent_chunks
                    .saturating_add(assemble_stats.skipped_silent_chunks),
                plan_stats
                    .duplicate_merge_count
                    .saturating_add(assemble_stats.duplicate_merge_count),
                slice_kind_summary,
                timeline_kind,
                &longform_provenance,
                resolved_runtime_for_request.backend(),
            );
            if !ran_any_slice && suppressed_slice_count > 0 {
                let fallback_options = request_options.clone();
                let (fallback, _) = run_dispatch_once_with_progress_and_policy(
                    dispatch,
                    execution_services,
                    verified_pack.as_ref(),
                    &selected_family,
                    prepared_audio.full_slice(),
                    fallback_options,
                    &execution_plan,
                    auto_gpu_policy,
                    &execution_context,
                    &decode_progress,
                    0,
                    "suppressed-whole-file",
                )?;
                // This whole-file fallback replaces the slice results entirely,
                // so its own truncation is the only one that describes the
                // transcript being returned.
                let fallback_truncated_decodes = fallback.decode_truncation.map(|truncation| {
                    let source_audio_range = DecodeSourceAudioRange {
                        start_seconds: 0.0,
                        end_seconds: audio_duration_seconds,
                    };
                    run_metadata.provenance.push(format!(
                        "core.native.decode.truncated:slices={}",
                        format_truncated_slice_provenance_for_single_pass(
                            &truncation,
                            source_audio_range,
                        )
                    ));
                    TruncatedDecode {
                        slice_index: None,
                        truncation,
                    }
                });
                let transcription = prepare_native_transcription(
                    fallback.into_transcription(),
                    audio_duration_seconds,
                    Some(run_metadata),
                    reported_language.clone(),
                    fallback_truncated_decodes.into_iter().collect(),
                );
                return Ok(NativeTranscriptionOutcome {
                    transcription,
                    prepared_audio,
                    emits_punctuation,
                    word_timestamp_source,
                    speaker_finalization: SpeakerFinalizationContext {
                        attribution: speaker_turns,
                        embedder: voice_id_embedder,
                        plan: speaker_plan,
                        scope_by_segment: Vec::new(),
                        name_enrolled: request.voice_id,
                        speaker_embeddings,
                    },
                    progress_backend: backend_class,
                    progress_segmenter: segmenter_kind,
                });
            }
            let transcription = prepare_native_transcription(
                assembled,
                audio_duration_seconds,
                Some(run_metadata),
                reported_language.clone(),
                truncated_decodes,
            );
            return Ok(NativeTranscriptionOutcome {
                transcription,
                prepared_audio,
                emits_punctuation,
                word_timestamp_source,
                speaker_finalization: SpeakerFinalizationContext {
                    attribution: speaker_turns,
                    embedder: voice_id_embedder,
                    plan: speaker_plan,
                    scope_by_segment: speaker_scope_by_segment,
                    name_enrolled: request.voice_id,
                    speaker_embeddings,
                },
                progress_backend: backend_class,
                progress_segmenter: segmenter_kind,
            });
        }
        longform_metadata = Some(build_longform_metadata(
            &longform_options,
            plan_stats.chunk_count,
            plan_stats.skipped_silent_chunks,
            plan_stats.duplicate_merge_count,
            slice_kind_summary,
            timeline_kind,
            &longform_provenance,
            resolved_runtime_for_request.backend(),
        ));
    }

    // Short audio (no longform) and a longform run that planned down to a
    // single un-resampled slice both land here with the whole file decoded
    // in one `run_dispatch_once` call. Give that call its own one-slice
    // `DecodeProgress` (the slice's own window spans the entire decode-phase
    // fraction) instead of leaving it unreported: this used to be the exact
    // gap that left short-audio transcriptions with no progress signal at
    // all, forcing the UI onto a pure time estimate that had no way to know
    // decode had actually finished (issue: short-audio progress bar).
    let single_pass_total_samples = prepared_audio.len() as u64;
    let single_pass_decode_progress =
        DecodeProgress::begin(progress.clone(), single_pass_total_samples);
    let (transcription, single_pass_fallback) = run_dispatch_once_with_progress_and_policy(
        dispatch,
        execution_services,
        verified_pack.as_ref(),
        &selected_family,
        prepared_audio.full_slice(),
        request_options,
        &execution_plan,
        auto_gpu_policy,
        &execution_context,
        &single_pass_decode_progress,
        single_pass_total_samples,
        "single-pass",
    )?;
    if single_pass_fallback.is_some() {
        let tag = "core.native.execution.candidate-fallback:slices=single-pass";
        // No longform run at all (plain short-audio decode) leaves nowhere to
        // stamp this: the structured log line from
        // `run_dispatch_once_with_progress_and_policy` is this path's
        // only degraded-result diagnostic in that case.
        if let Some(metadata) = longform_metadata.as_mut() {
            metadata.provenance.push(tag.to_string());
        }
    }
    if let Some(truncation) = transcription.decode_truncation {
        // Unlike the GPU-fallback tag above, this one is NOT dependent on
        // long-form metadata existing: it rides on the transcript itself, so a
        // plain short-audio decode that the guard cut short still reports it.
        let source_audio_range = DecodeSourceAudioRange {
            start_seconds: 0.0,
            end_seconds: audio_duration_seconds,
        };
        let provenance = format!(
            "core.native.decode.truncated:slices={}",
            format_truncated_slice_provenance_for_single_pass(&truncation, source_audio_range)
        );
        if let Some(metadata) = longform_metadata.as_mut() {
            metadata.provenance.push(provenance);
        } else {
            // A genuinely short, single-pass decode has no longform plan, but
            // a truncation still needs the same lossless source-window record.
            // Do not create metadata for normal short audio.
            longform_metadata = Some(TranscriptionLongFormMetadata {
                chunk_count: 1,
                skipped_silent_chunks: 0,
                duplicate_merge_count: 0,
                provenance: vec![provenance],
            });
        }
        truncated_decodes.push(TruncatedDecode {
            slice_index: None,
            truncation,
        });
    }
    let transcription = prepare_native_transcription(
        transcription.into_transcription(),
        audio_duration_seconds,
        longform_metadata,
        reported_language,
        truncated_decodes,
    );
    Ok(NativeTranscriptionOutcome {
        transcription,
        prepared_audio,
        emits_punctuation,
        word_timestamp_source,
        speaker_finalization: SpeakerFinalizationContext {
            attribution: speaker_turns,
            embedder: voice_id_embedder,
            plan: speaker_plan,
            scope_by_segment: Vec::new(),
            name_enrolled: request.voice_id,
            speaker_embeddings,
        },
        progress_backend: backend_class,
        progress_segmenter: segmenter_kind,
    })
}
