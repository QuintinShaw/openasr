use super::*;
use openasr_core::NativeAsrModelAdapter;
use openasr_core::TranscriptionTask;
use openasr_core::{BatchOutputDirectory, batch_output_path, render_transcription};

/// One native backend and one package proof owned by a multi-input command.
/// Its proof cache is deliberately command-scoped: it is not a process cache
/// and cannot survive a separate CLI invocation.
struct NativeBatchDispatch {
    backend: NativeBackend,
    batch: openasr_core::NativeBackendBatch,
}

/// Expands transcribe inputs: a directory is scanned for supported audio/video
/// files. Decide output mode in the same pass, including one-file folders.
pub(super) fn expand_transcribe_inputs(inputs: &[PathBuf]) -> Result<(Vec<PathBuf>, usize, bool)> {
    let mut per_file_output = inputs.len() > 1;
    let mut files = Vec::new();
    let mut skipped = 0;
    for input in inputs {
        if input == Path::new("-") && inputs.len() != 1 {
            return Err(consent::CliExit::new(
                consent::ExitCode::InputError,
                "stdin input '-' must be the only input.".to_string(),
            )
            .into());
        }
        if input != Path::new("-") && input.is_dir() {
            per_file_output = true;
            let discovered = discover_batch_inputs(input)?;
            skipped += discovered.skipped_count;
            files.extend(discovered.files.into_iter().map(|item| item.input_path));
        } else {
            files.push(input.clone());
        }
    }
    Ok((files, skipped, per_file_output))
}

/// Check the same flat destinations used by write_rendered_formats before
/// asking to install a model. Distinct inputs may have identical file names.
pub(super) fn check_batch_destinations(
    files: &[PathBuf],
    formats: &[ResponseFormat],
    output: &Path,
) -> Result<Option<BatchOutputDirectory>> {
    let conflict = |name: &Path, a: &Path, b: &Path| {
        consent::CliExit::new(
            consent::ExitCode::InputError,
            format!(
                "Batch output collision: {} and {} would both write {}. Rename one input or use separate output directories.",
                a.display(),
                b.display(),
                output.join(name).display()
            ),
        )
    };
    let mut names = std::collections::HashMap::with_capacity(files.len());
    for (index, input) in files.iter().enumerate() {
        for format in formats {
            let name = batch_output_path("", input, *format);
            let prior = names.entry(name).or_insert(index);
            if *prior != index {
                return Err(conflict(
                    &batch_output_path("", input, *format),
                    &files[*prior],
                    input,
                )
                .into());
            }
        }
    }

    let directory = if output.try_exists()? {
        ensure_batch_output_dir(output)?;
        let directory =
            BatchOutputDirectory::open(output).context("Could not open batch output directory")?;
        check_existing_batch_outputs(files, &directory, names.keys())?;
        Some(directory)
    } else {
        None
    };

    // Before model consent a missing directory stays absent. Probe the
    // nearest existing ancestor and repeat on the created directory later.
    let mut folded = std::collections::HashSet::new();
    if names.len() > 1
        && !names.keys().all(|p| {
            let name = p.as_os_str();
            name.as_encoded_bytes().is_ascii() && folded.insert(name.to_ascii_lowercase())
        })
    {
        let ancestor;
        let probe = if let Some(dir) = &directory {
            dir
        } else {
            let absolute = std::path::absolute(output)?;
            let parent = absolute
                .ancestors()
                .skip(1)
                .find(|p| p.is_dir())
                .context("Could not find the parent of the batch output directory")?;
            ancestor = BatchOutputDirectory::open(parent)?;
            &ancestor
        };
        if let Some(name) = probe
            .name_collision(names.keys())
            .context("Could not check batch output names")?
        {
            return Err(consent::CliExit::new(
                consent::ExitCode::InputError,
                format!(
                    "Batch output collision at {}. Rename one input or use separate output directories.",
                    output.join(name).display()
                ),
            ).into());
        }
    }
    Ok(directory)
}

fn check_existing_batch_outputs<'a>(
    files: &'a [PathBuf],
    directory: &BatchOutputDirectory,
    names: impl Iterator<Item = &'a PathBuf>,
) -> Result<()> {
    let reason = match directory.conflicting_input(files, names) {
        Ok(None) => return Ok(()),
        Ok(Some(file)) => format!("would replace input {}", file.display()),
        Err(error) => format!("could not be checked safely ({error})"),
    };
    Err(consent::CliExit::new(
        consent::ExitCode::InputError,
        format!("Batch output {reason}. Choose a fresh output directory."),
    )
    .into())
}

/// Transcribes multiple inputs into `output_dir`, one transcript file per input,
/// then prints a summary. With `continue_on_error`, per-file failures are
/// collected and reported instead of stopping at the first.
pub(super) fn transcribe_many(
    native_execution_services: &Arc<NativeExecutionServices>,
    prepared_run: &PreparedBackendRun,
    files: &[PathBuf],
    output_dir: &BatchOutputDirectory,
    skipped: usize,
    options: &TranscribeCommandOptions<'_>,
    voice_id_embedder: openasr_core::config::VoiceIdEmbedderPreference,
) -> Result<()> {
    let longform = if prepared_run.backend_kind == BackendKind::Native {
        native_longform_options_override_from_cli(&options.longform)?
    } else {
        None
    };
    let plan = crate::recommend_cli::file_plan(
        native_execution_services,
        prepared_run,
        options,
        files.len(),
        None,
    );
    let context = BatchRunContext {
        punctuate: options.punctuate,
        formats: options.formats,
        model_id: &prepared_run.model_source.model_id,
        model_pack_path: prepared_run.model_source.model_pack_path.clone(),
        backend_kind: prepared_run.backend_kind,
        ffmpeg_bin: prepared_run.ffmpeg_bin.clone(),
        ffmpeg_bin_explicit: prepared_run.ffmpeg_bin_explicit,
        longform,
        diarize: options.diarize,
        voice_id_embedder,
        speakers: options.speakers,
        language: options.language.clone(),
        task: options.task,
    };
    // Each item validates its requested path. NativeBackend lazily verifies
    // the first open generation, then reuses that proof only while its strong
    // identity and canonical path still match this command-scoped cache.
    let mut native_batch_dispatch =
        (prepared_run.backend_kind == BackendKind::Native).then(|| NativeBatchDispatch {
            backend: NativeBackend::new(Arc::clone(native_execution_services)),
            batch: openasr_core::NativeBackendBatch::default(),
        });

    let mut outputs = Vec::new();
    let mut failures = Vec::new();
    let mut publish = |file: &Path, result: Result<openasr_core::Transcription>| -> Result<()> {
        match result.and_then(|transcription| {
            write_batch_item(&transcription, file, context.formats, output_dir)
        }) {
            Ok(output) => outputs.push(output),
            Err(error) if options.continue_on_error => failures.push(BatchFailure {
                input_path: file.to_owned(),
                error: error.to_string(),
            }),
            Err(error) => {
                bail!(
                    "Transcription failed for {}: {}\nCompleted outputs from earlier files were preserved. The failing file output was not written unless a previous final output already existed.",
                    file.display(),
                    error
                );
            }
        }
        Ok(())
    };
    let eligible = native_batch_dispatch.is_some()
        && !context.diarize
        && context.longform.is_none()
        && !context
            .formats
            .iter()
            .any(|f| matches!(f, ResponseFormat::Srt | ResponseFormat::Vtt));
    let mut remaining = files;
    while !remaining.is_empty() {
        let preference = plan.as_ref().and_then(|p| p.for_files(remaining.len()));
        let width = if eligible {
            let calibrated = preference.as_ref().and_then(|hint| hint.automatic_jobs);
            usize::from(options.jobs.or(calibrated).unwrap_or(1))
                .clamp(1, openasr_core::NativeBackendBatch::MAX_FILES)
        } else {
            1
        };
        // Hold the prepared audio and any backing temporary files through
        // the final write. Stop prefetch at a long clip or preparation error.
        let mut ready = Vec::with_capacity(width);
        let mut failure = None;
        for file in remaining.iter().take(width) {
            match prepare_batch_item(file, &context) {
                Ok(input) => {
                    let short = width > 1
                        && input.duration_seconds().is_some_and(|seconds| {
                            seconds > 0.0
                                && seconds <= openasr_core::NativeBackendBatch::MAX_CLIP_SECONDS
                        });
                    ready.push(input);
                    if !short {
                        break;
                    }
                }
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        let (window, tail) = remaining.split_at(ready.len());
        let inputs = window.iter().zip(&ready).map(|(file, prepared)| {
            batch_item_transcription_request(file, &context, prepared)
                .with_file_preference(preference.clone())
        });
        match context.backend_kind {
            BackendKind::Native => {
                let native = native_batch_dispatch
                    .as_mut()
                    .ok_or_else(|| anyhow!("native batch dispatch was not prepared"))?;
                configure_native_cpu_inference_threads();
                let results = native
                    .backend
                    .transcribe_batch_items(&mut native.batch, inputs.collect());
                for (file, result) in window.iter().zip(results) {
                    publish(file, result.map_err(Into::into))?;
                }
            }
            BackendKind::Mock => {
                for (file, request) in window.iter().zip(inputs) {
                    publish(
                        file,
                        transcribe_with_backend(
                            native_execution_services,
                            BackendKind::Mock,
                            request,
                        ),
                    )?;
                }
            }
        }
        remaining = if let Some(error) = failure {
            publish(&tail[0], Err(error))?;
            &tail[1..]
        } else {
            tail
        };
    }

    // Show the directory the user actually gave when it was a single directory;
    // for multiple explicit files fall back to the first file's parent.
    let input_dir = match options.inputs {
        [single] if single.is_dir() => single.clone(),
        _ => files
            .first()
            .and_then(|file| file.parent())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    let summary = BatchSummary {
        input_dir,
        output_dir: output_dir.path().to_path_buf(),
        format: options
            .formats
            .first()
            .copied()
            .unwrap_or(ResponseFormat::Text),
        model: prepared_run.model_source.model_id.clone(),
        backend: prepared_run.backend_kind.to_string(),
        files_found: files.len(),
        files_transcribed: outputs.len(),
        files_skipped: skipped,
        files_failed: failures.len(),
        outputs,
        failures,
    };
    print!("{}", render_batch_summary(&summary));
    if summary.files_failed > 0 {
        bail!(
            "Completed with {} failed file(s). See the summary above.",
            summary.files_failed
        );
    }
    Ok(())
}

fn prepare_batch_item(
    input_path: &Path,
    context: &BatchRunContext<'_>,
) -> Result<openasr_core::PreparedAudioInput> {
    let prepared = openasr_core::prepare_audio_input(
        input_path,
        &audio_preparation_options(
            context.backend_kind,
            context.ffmpeg_bin.clone(),
            context.ffmpeg_bin_explicit,
        ),
    )?;
    print_audio_input_notes(prepared.original());
    print_audio_preparation_notes(&prepared);
    Ok(prepared)
}

fn write_batch_item(
    transcription: &openasr_core::Transcription,
    input_path: &Path,
    formats: &[ResponseFormat],
    output: &BatchOutputDirectory,
) -> Result<BatchOutput> {
    let written = write_rendered_formats(
        transcription,
        formats,
        input_path,
        TranscriptOutput::Batch(output),
    )?;
    Ok(BatchOutput {
        input_path: input_path.to_path_buf(),
        output_path: written
            .into_iter()
            .next()
            .unwrap_or_else(|| output.path().to_path_buf()),
    })
}

/// Builds one batch item's [`TranscriptionRequest`]. Split out from
/// [`transcribe_many`] so the `RequestSource` wiring is unit-testable
/// without a real model pack (`prepared_run.backend_kind`'s decode path is not
/// exercised here).
fn batch_item_transcription_request(
    input_path: &Path,
    context: &BatchRunContext<'_>,
    prepared: &openasr_core::PreparedAudioInput,
) -> TranscriptionRequest {
    TranscriptionRequest::new(prepared.path(), context.model_id)
        // Per-file item of a multi-input `openasr transcribe` run (directory
        // or several explicit files) -- same command/source as the
        // single-input path in `main.rs`, just batched.
        .with_source(openasr_core::RequestSource::CliTranscribe)
        .with_model_pack_path(context.model_pack_path.clone())
        .with_language(context.language.clone())
        .with_task(context.task)
        .with_longform(context.longform.clone())
        .with_punctuation(context.punctuate)
        .with_source_audio_format(
            prepared.original().sample_rate_hz,
            prepared.original().channels,
        )
        .with_source_container(prepared.original().extension.clone())
        .with_display_file_name(
            input_path
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string),
        )
        .with_voice_id(context.diarize)
        .with_voice_id_embedder(context.voice_id_embedder)
        .with_diarize_speakers(context.speakers)
        // Match single-file `transcribe`: SRT/VTT export requests a precise
        // timeline under TimelinePrecisionPolicy::Auto.
        .with_needs_subtitle_export(
            context
                .formats
                .iter()
                .any(|format| matches!(format, ResponseFormat::Srt | ResponseFormat::Vtt)),
        )
        .with_prepared_samples(prepared.shared_samples())
}

pub(super) fn ensure_batch_output_dir(output_dir: &Path) -> Result<()> {
    match fs::metadata(output_dir) {
        Ok(metadata) if metadata.is_dir() => Ok(()),
        Ok(_) => Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            format!("Batch output path is not a directory: {}\nPlease provide a directory path for batch transcript files.", output_dir.display()),
        ).into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(output_dir).map_err(|error| {
                anyhow::anyhow!(
                    "Could not create batch output directory: {}\nPlease choose a writable output directory. Details: {error}",
                    output_dir.display()
                )
            })
        }
        Err(error) => Err(anyhow::anyhow!(
            "Could not read batch output directory: {}\nPlease check the path and directory permissions. Details: {error}",
            output_dir.display()
        )),
    }
}

/// Maps the transcription `--format` onto the benchmark report's own format.
fn benchmark_format_from_response_format(format: ResponseFormat) -> BenchmarkFormat {
    match format {
        ResponseFormat::Json | ResponseFormat::VerboseJson => BenchmarkFormat::Json,
        ResponseFormat::Markdown => BenchmarkFormat::Markdown,
        _ => BenchmarkFormat::Text,
    }
}

/// Runs one transcription and prints timing metadata (elapsed, audio duration,
/// real-time factor) instead of the transcript. Backs `transcribe --benchmark`.
pub(super) fn run_benchmark(
    native_execution_services: &Arc<NativeExecutionServices>,
    prepared_run: &PreparedBackendRun,
    file: &Path,
    format: ResponseFormat,
    output: Option<&Path>,
    longform_cli: &NativeLongFormCliOptions,
) -> Result<()> {
    let prepared = openasr_core::prepare_audio_input(
        file,
        &audio_preparation_options(
            prepared_run.backend_kind,
            prepared_run.ffmpeg_bin.clone(),
            prepared_run.ffmpeg_bin_explicit,
        ),
    )?;
    print_audio_input_notes(prepared.original());
    print_audio_preparation_notes(&prepared);

    let longform = if prepared_run.backend_kind == BackendKind::Native {
        native_longform_options_override_from_cli(longform_cli)?
    } else {
        None
    };
    let request = benchmark_transcription_request(prepared_run, file, longform, &prepared);
    let started = Instant::now();
    let transcription = transcribe_with_backend(
        native_execution_services,
        prepared_run.backend_kind,
        request,
    )?;
    let elapsed = started.elapsed();

    let audio_duration_seconds = prepared.duration_seconds();
    let real_time_factor = audio_duration_seconds
        .filter(|duration| *duration > 0.0)
        .map(|duration| elapsed.as_secs_f64() / duration);
    let longform_metrics = transcription.longform.as_ref();
    let bench_format = benchmark_format_from_response_format(format);
    let result = BenchmarkResult {
        input: file.display().to_string(),
        model: prepared_run.model_source.model_id.clone(),
        backend: prepared_run.backend_kind.to_string(),
        elapsed_ms: elapsed.as_millis(),
        audio_duration_seconds,
        real_time_factor,
        text_length: transcription.text.chars().count(),
        segment_count: transcription.segments.len(),
        chunk_count: longform_metrics.map(|value| value.chunk_count),
        skipped_silent_chunks: longform_metrics.map(|value| value.skipped_silent_chunks),
        duplicate_merge_count: longform_metrics.map(|value| value.duplicate_merge_count),
        provenance: longform_metrics.map(|value| value.provenance.clone()),
        output_format: bench_format.to_string(),
    };

    let rendered =
        render_benchmark(&result, bench_format).context("Could not render benchmark output")?;
    write_rendered_output(&rendered, output)?;
    Ok(())
}

/// Builds `transcribe --benchmark`'s [`TranscriptionRequest`]. Split out from
/// [`run_benchmark`] so the `RequestSource` wiring is unit-testable without a
/// real model pack.
fn benchmark_transcription_request(
    prepared_run: &PreparedBackendRun,
    file: &Path,
    longform: Option<openasr_core::LongFormOptions>,
    prepared: &openasr_core::PreparedAudioInput,
) -> TranscriptionRequest {
    TranscriptionRequest::new(prepared.path(), prepared_run.model_source.model_id.clone())
        // `transcribe --benchmark` is a mode of the interactive `transcribe`
        // command, not the separate `bench-suite` CI/perf gate (which logs
        // `RequestSource::CliBenchSuite` instead) -- see that variant's doc
        // comment for the distinction.
        .with_source(openasr_core::RequestSource::CliTranscribe)
        .with_model_pack_path(prepared_run.model_source.model_pack_path.clone())
        .with_longform(longform)
        .with_display_file_name(
            file.file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string),
        )
        // `--benchmark` measures plain ASR decode timing; punctuation
        // restoration is an optional post-process (like diarization and
        // word-timestamp alignment, neither of which this request enables
        // either) and would silently skew the real-time factor for an
        // unpunctuated model with the FireRedPunc pack installed.
        .with_punctuation(false)
        .with_prepared_samples(prepared.shared_samples())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ResolvedModelSource {
    pub(super) model_id: String,
    pub(super) model_pack_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PreparedBackendRun {
    pub(super) backend_kind: BackendKind,
    pub(super) model_source: ResolvedModelSource,
    pub(super) ffmpeg_bin: Option<PathBuf>,
    /// Whether `ffmpeg_bin` came from an explicit user choice (CLI flag, env
    /// var, or config) rather than PATH auto-discovery -- see
    /// `AudioPreparationOptions::with_ffmpeg_bin_explicit`.
    pub(super) ffmpeg_bin_explicit: bool,
}

pub(super) fn resolve_model_source_for_backend(
    command_label: &str,
    model: Option<&str>,
    backend_kind: BackendKind,
    model_pack: Option<&Path>,
    config: &OpenAsrConfig,
    offline: bool,
) -> Result<ResolvedModelSource> {
    let home = openasr_home()?;
    let catalog = load_cli_model_catalog_for_run(&home, offline)?;

    if backend_kind != BackendKind::Native {
        if model_pack.is_some() {
            bail!(
                "--model-pack is only supported with --backend native.\nUse --backend native, or remove --model-pack."
            );
        }
        let cards = runtime_registry(catalog.as_ref()).context("Could not load model registry")?;
        let model_ref = selected_model_ref(model, &home)?;
        let model_id = find_runtime_model_id(&cards, catalog.as_ref(), &model_ref)?;
        return Ok(ResolvedModelSource {
            model_id,
            model_pack_path: None,
        });
    }

    // Installed binaries may run outside a checkout with no catalog override.
    // Keep signed quant aliases available offline, just as show/language
    // metadata does. This fallback performs no network request.
    let catalog = native_catalog_or_embedded(catalog, &home)?;

    // Native: an explicit --model-pack is the advanced escape hatch; otherwise
    // resolve an installed pack by model id. This path NEVER pulls -- the CLI
    // transcribe/live handlers run the consent-pull before reaching here, while
    // the server stays fail-closed (a missing model is an error, not a download).
    let model_pack_root = match (model_pack, model) {
        (Some(path), _) => validate_local_native_model_pack_path(path)
            .map_err(|error| anyhow!("Native model-pack path rejected: {error}"))?,
        (None, Some(model_ref)) => {
            let selection = resolve_launch_pack_selection(&home, model_ref, Some(&catalog))?
                .ok_or_else(|| native_pack_not_installed(model_ref))?;
            return Ok(ResolvedModelSource {
                model_id: selection.runtime_model_id,
                model_pack_path: Some(selection.pack.path),
            });
        }
        (None, None) => resolve_installed_native_pack(None, config, Some(&catalog))?,
    };
    native_source_at_path(command_label, &home, model_pack_root, model, &catalog)
}

/// Bind the requested identity to this path before the native adapter checks
/// the actual pack. A bare name selects a family, never a recommended quant
/// in place of the installed one. A pinned tag remains a hard constraint.
fn native_source_at_path(
    command_label: &str,
    home: &Path,
    model_pack_root: PathBuf,
    model: Option<&str>,
    catalog: &openasr_core::ModelCatalog,
) -> Result<ResolvedModelSource> {
    let model_id = if let Some(model_ref) = model {
        let normalized = model_ref.trim();
        let requested = parse_model_ref(normalized).map_err(|error| {
            anyhow!(
                "Model '{model_ref}' is not a valid model id for native GGUF local-source {command_label}: {error}"
            )
        })?;
        let cards = runtime_registry(Some(catalog)).context("Could not load model registry")?;
        match resolve_runtime_model_ref(&cards, Some(catalog), normalized) {
            Ok(resolved) if requested.tag.is_none() => {
                match resolve_explicit_installed_pack(
                    home,
                    &model_pack_root,
                    normalized,
                    Some(catalog),
                ) {
                    Some(pack) if pack.model_id == resolved.model_id => format!(
                        "{}:{}",
                        pack.model_id,
                        openasr_core::canonical_quant_tag(&pack.quant),
                    ),
                    // An explicit pack can be independent of installation records.
                    _ => resolved.model_id,
                }
            }
            Ok(resolved) => resolved.runtime_model_id,
            Err(error) if runtime_resolution_unknown_model(&error) => normalized.to_owned(),
            Err(error) => return Err(anyhow!(error)),
        }
    } else {
        NATIVE_RUNTIME_MODEL_ID_AUTO.to_string()
    };
    Ok(ResolvedModelSource {
        model_id,
        model_pack_path: Some(model_pack_root),
    })
}

pub(super) fn native_catalog_or_embedded(
    catalog: Option<openasr_core::ModelCatalog>,
    home: &Path,
) -> Result<openasr_core::ModelCatalog> {
    match catalog {
        Some(catalog) => Ok(catalog),
        None => openasr_core::load_embedded_signed_catalog(home)
            .context("Could not load the embedded signed model catalog"),
    }
}

/// With no explicit reference, resolving the persisted default against installed
/// packs is delegated to `openasr_core::default_selection`, the single authority
/// also used by the server. The V2 record wins over compatibility projections;
/// only a missing V2 file falls back to legacy state. The no-persisted-default-at-
/// all fallback to `DEFAULT_MODEL_ID` stays here, since that bare-invocation
/// convention is CLI-specific, not part of "the default".
fn resolve_installed_native_pack_opt(
    model: Option<&str>,
    // Kept for signature parity with `resolve_installed_native_pack`, whose error
    // message still needs the config-derived runtime settings.
    _config: &OpenAsrConfig,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Result<Option<PathBuf>> {
    let home = openasr_home()?;
    if let Some(model_ref) = model {
        return resolve_launch_pack_path(&home, model_ref, catalog);
    }

    use openasr_core::default_selection::DefaultModelResolution;
    match openasr_core::default_selection::resolve_with_catalog(&home, catalog)? {
        DefaultModelResolution::Installed(pack) => Ok(Some(pack.path)),
        DefaultModelResolution::NotInstalled(_) => Ok(None),
        DefaultModelResolution::Unset => resolve_launch_pack_path(&home, DEFAULT_MODEL_ID, catalog),
    }
}

fn resolve_launch_pack_selection(
    home: &Path,
    model_ref: &str,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Result<Option<openasr_core::LaunchPackSelection>> {
    let packs = openasr_core::list_installed_packs(home)?;
    let request = openasr_core::LaunchPackRequest {
        model_ref,
        preference: &openasr_core::QuantPreference::Auto,
        catalog,
        host_profile: openasr_core::host_quant_recommendation_profile(),
    };
    match openasr_core::resolve_launch_pack(&packs, &request) {
        Ok(selection) => Ok(Some(selection)),
        Err(_) => Ok(None),
    }
}

fn resolve_launch_pack_path(
    home: &Path,
    model_ref: &str,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Result<Option<PathBuf>> {
    Ok(resolve_launch_pack_selection(home, model_ref, catalog)?
        .map(|selection| selection.pack.path))
}

fn resolve_explicit_installed_pack(
    home: &Path,
    validated_path: &Path,
    model_ref: &str,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Option<openasr_core::InstalledPack> {
    let wanted_path = fs::canonicalize(validated_path).ok()?;
    let packs = openasr_core::list_installed_packs(home).ok()?;

    let mut candidates = openasr_core::installed_packs_for_model(&packs, model_ref, catalog)
        .into_iter()
        .filter(|pack| {
            fs::canonicalize(&pack.path)
                .ok()
                .is_some_and(|path| path == wanted_path)
        });

    match (candidates.next(), candidates.next()) {
        (Some(pack), None) => Some(pack),
        _ => None,
    }
}

fn native_pack_not_installed(model_ref: &str) -> anyhow::Error {
    anyhow!(
        "Model '{model_ref}' is not installed.\nRun: openasr pull {model_ref}\n(Or pass --model-pack <local.oasr> to run a specific local pack file.)"
    )
}

/// Resolves the installed `.oasr` pack for a model id (the resolved default when
/// `model` is `None`). Never pulls: a missing model is a fail-closed error here.
/// The CLI transcribe/live handlers ensure the pack is installed (consent-pull)
/// before this runs; the server relies on this staying download-free.
pub(super) fn resolve_installed_native_pack(
    model: Option<&str>,
    config: &OpenAsrConfig,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Result<PathBuf> {
    let home = openasr_home()?;
    let model_ref = selected_model_ref(model, &home)?;
    resolve_installed_native_pack_opt(model, config, catalog)?
        .ok_or_else(|| native_pack_not_installed(&model_ref))
}

pub(super) fn prepare_backend_run(
    command_label: &str,
    model: Option<&str>,
    backend_kind: Option<BackendKind>,
    runtime_paths: &RuntimePathOverrides,
    model_pack: Option<&Path>,
    config: &OpenAsrConfig,
    offline: bool,
) -> Result<PreparedBackendRun> {
    let backend_kind = resolve_backend(backend_kind, config)?;
    let model_source = resolve_model_source_for_backend(
        command_label,
        model,
        backend_kind,
        model_pack,
        config,
        offline,
    )?;
    let ffmpeg_bin_explicit =
        resolve_explicit_ffmpeg_bin(runtime_paths.ffmpeg_bin.clone(), config).is_some();
    let ffmpeg_bin = resolve_ffmpeg_bin(runtime_paths.ffmpeg_bin.clone(), config);

    Ok(PreparedBackendRun {
        backend_kind,
        model_source,
        ffmpeg_bin,
        ffmpeg_bin_explicit,
    })
}

/// Resolves the model source for `serve`. Unlike `resolve_model_source_for_backend`
/// (used by `transcribe`/`live`, which run consent-pull first and so treat a
/// missing pack as fatal), `serve` must come up with zero models installed --
/// that is a normal post-install state, not a startup error. An explicit
/// `--model-pack` escape hatch still fails closed if the path does not
/// validate; only the "nothing installed yet" case degrades to no model bound,
/// which `openasr-server` reports via `/health` and fails closed on a
/// transcription request instead. Explicit `--no-model` skips persisted
/// default resolution entirely so a supervisor can preserve that unbound
/// recovery state even when the rejected pack is still installed on disk.
pub(super) fn resolve_serve_model_source(
    model: Option<&str>,
    backend_kind: BackendKind,
    model_pack: Option<&Path>,
    no_model: bool,
    config: &OpenAsrConfig,
) -> Result<ResolvedModelSource> {
    if no_model {
        if model.is_some() || model_pack.is_some() {
            bail!("--no-model cannot be combined with --model or --model-pack");
        }
        if backend_kind != BackendKind::Native {
            bail!("--no-model is only supported with the native backend");
        }
        return Ok(ResolvedModelSource {
            model_id: NATIVE_RUNTIME_MODEL_ID_AUTO.to_string(),
            model_pack_path: None,
        });
    }
    if backend_kind != BackendKind::Native {
        return resolve_model_source_for_backend(
            "serve",
            model,
            backend_kind,
            model_pack,
            config,
            false,
        );
    }
    let home = openasr_home()?;
    let catalog = native_catalog_or_embedded(load_cli_model_catalog(&home)?, &home)?;
    let path = match model_pack {
        Some(path) => Some(
            validate_local_native_model_pack_path(path)
                .map_err(|error| anyhow!("Native model-pack path rejected: {error}"))?,
        ),
        None => resolve_installed_native_pack_opt(model, config, Some(&catalog))?,
    };
    if let Some(path) = path {
        return native_source_at_path("serve", &home, path, model, &catalog);
    }
    // A server may start unbound. Preserve the request for diagnostics.
    Ok(ResolvedModelSource {
        model_id: model.unwrap_or(NATIVE_RUNTIME_MODEL_ID_AUTO).to_owned(),
        model_pack_path: None,
    })
}

/// Serve `--model-pack` must name the content-addressed object already in
/// `InstalledModelStore`, and a durable V2 selection must already request
/// that same digest. Loose `.oasr` files are not a second runtime authority.
fn require_installed_durable_pack_for_serve(
    home: &Path,
    validated_pack_path: &Path,
) -> Result<PathBuf> {
    let want = fs::canonicalize(validated_pack_path).with_context(|| {
        format!(
            "could not canonicalize native serve pack '{}'",
            validated_pack_path.display()
        )
    })?;
    let packs = openasr_core::list_installed_packs(home)
        .context("Could not list installed packs for native serve")?;
    let Some(pack) = packs.into_iter().find(|pack| {
        fs::canonicalize(&pack.path)
            .ok()
            .is_some_and(|installed| installed == want)
    }) else {
        bail!(
            "Native serve --model-pack must be an already installed content-addressed pack under OPENASR_HOME/models (objects/sha256/<sha>/content).\nLoose .oasr files are not a second runtime. Install with `openasr pull <id> --from <file>` so catalog sha256/size match, persist the V2 default selection, then serve."
        );
    };
    match openasr_core::default_selection::read_active_model_selection_v2(home) {
        Ok(Some(record))
            if record.status
                == openasr_core::default_selection::ActiveModelSelectionStatus::Installed
                && record
                    .expected_pack
                    .as_ref()
                    .is_some_and(|expected| expected.sha256 == pack.sha256) => {}
        Ok(Some(_)) => bail!(
            "Native serve --model-pack requires the durable V2 default-selection to request this installed pack before the listener binds.\nSet the default after pull; serve will not listen with an empty active runtime."
        ),
        Ok(None) => bail!(
            "Native serve --model-pack requires a durable V2 default-selection for this installed pack before the listener binds.\nSet the default after pull; serve will not listen with an empty active runtime."
        ),
        Err(error) => {
            return Err(anyhow!(error).context("Could not read durable V2 default-selection"));
        }
    }
    Ok(pack.path)
}

pub(super) async fn serve(
    native_execution_services: Arc<NativeExecutionServices>,
    addr: SocketAddr,
    model: Option<&str>,
    backend_kind: Option<BackendKind>,
    runtime_paths: RuntimePathOverrides,
    model_pack: Option<&Path>,
    no_model: bool,
    max_native_sessions_per_model: std::num::NonZeroUsize,
    security: ServeSecurityOptions,
    parent_shutdown: Option<parent_watchdog::ParentShutdown>,
) -> Result<()> {
    let home = openasr_home()?;
    // Read the config document once: `config` and `idle_unload` (used below
    // for `idle_unload_after`) both live on it, so reading it a second time
    // further down would be a redundant fs::read + serde_json parse on every
    // serve() startup.
    let config_document = openasr_core::load_config_document(&home)?;
    let config = &config_document.config;
    let backend = resolve_backend(backend_kind, config)?;
    let model_source = resolve_serve_model_source(model, backend, model_pack, no_model, config)?;
    if backend == BackendKind::Native
        && let Some(model_pack_path) = model_source.model_pack_path.as_deref()
    {
        let adapter = openasr_core::native_runtime_model_adapter_for_path(model_pack_path)
            .ok_or_else(|| {
                anyhow!(
                    "could not verify and select a native model adapter from local source '{}'",
                    model_pack_path.display()
                )
            })?;
        let local_model_id = adapter
            .verified_runtime_model_identity(None)
            .map_err(|error| anyhow!("could not resolve native runtime model identity: {error}"))?
            .model_id;
        // Tolerant matching, not string equality: `model_source.model_id` is the
        // catalog-resolved ref (e.g. `whisper-tiny:q8_0`) while the pack's
        // runtime id is bare (`whisper-tiny`), so equality would reject every
        // catalog-installed pack the daemon is about to serve.
        if let Some(model_ref) = model
            && !adapter
                .verified_pack_matches_model_ref(&model_source.model_id)
                .map_err(|error| {
                    anyhow!("could not match model against verified runtime pack: {error}")
                })?
        {
            bail!(
                "Native GGUF local-source serve mode requires --model to match local source id '{}', got '{}' (resolved '{}').\nUse --model {} or omit --model.",
                local_model_id,
                model_ref,
                model_source.model_id,
                local_model_id
            );
        }
        // `--model-pack` is launch intent, not a second runtime. Boot
        // reactivation only attests an InstalledModelStore object that a
        // durable V2 record already names. A loose file would leave
        // `active=None` while the listener reports ready.
        //
        // Desktop always passes `--model-pack` when resolve() finds a pack via
        // legacy `default.json`. Server boot also migrates that two-file state,
        // but this gate currently runs first — a pre-V2 home then exits before
        // bind and the UI stays daemon-offline. Migrate first; the gate still
        // rejects a missing/mismatched V2 and any loose file.
        if model_pack.is_some() {
            if openasr_core::default_selection::read_active_model_selection_v2(&home)
                .context("Could not read durable V2 default-selection")?
                .is_none()
            {
                openasr_core::default_selection::migrate_legacy_to_v2(&home).context(
                    "Could not migrate legacy default-selection before native serve --model-pack",
                )?;
            }
            let _ = require_installed_durable_pack_for_serve(&home, model_pack_path)?;
        }
    } else if backend == BackendKind::Native && no_model {
        eprintln!(
            "openasr-server: --no-model requested; starting with no model bound. Transcription requests will fail closed until the server is restarted with a model."
        );
    } else if backend == BackendKind::Native {
        eprintln!(
            "openasr-server: no installed native model pack found; starting with no model bound. Install one (openasr pull <model-id>) or install via the desktop model market; transcription requests will fail closed until then."
        );
    }
    let ffmpeg_bin_explicit =
        resolve_explicit_ffmpeg_bin(runtime_paths.ffmpeg_bin.clone(), config).is_some();
    let ffmpeg_bin = resolve_ffmpeg_bin(runtime_paths.ffmpeg_bin.clone(), config);
    let api_key_hashes = if supervised_daemon_launch() {
        // The desktop supervisor's managed daemon (marked by the instance-token
        // env it always sets) has its own trust model: the UI talks to its
        // daemon over loopback without bearer headers, and remote access goes
        // through TLS + pairing. Enforcing user-created API keys here would
        // lock the desktop app out of its own daemon, so keys apply only to
        // manually-launched `openasr serve`.
        Vec::new()
    } else {
        load_active_api_key_hashes()?
    };

    let mut launch_options = serve_launch_options(addr, security, api_key_hashes)?;
    // Persist pairing credentials/revocations under OPENASR_HOME so a paired
    // remote server keeps its devices across the restarts the desktop performs on
    // every daemon start (no-op for the local non-pairing UI daemon).
    launch_options.auth = launch_options
        .auth
        .with_pairing_store(home.join("pairing-registry.json"));
    // Persist the self-signed TLS private key + certificate under OPENASR_HOME,
    // alongside pairing-registry.json, so a --tls-self-signed daemon keeps the
    // same certificate fingerprint (and therefore the same pairing safety code
    // and every already-paired client's TOFU pin) across the restarts the
    // desktop performs on every model switch. No-op when TLS is disabled.
    launch_options.tls_identity_store = Some(home.join("tls-identity.json"));
    // `idle_unload` lives on `Preferences`, on the same document already
    // loaded above as `config_document` -- no second read needed.
    launch_options.idle_unload_after = config_document.preferences.idle_unload.idle_threshold();
    tokio::select! {
        result = openasr_server::serve_with_launch_options(
            addr,
            openasr_server::ServerRuntime {
                backend,
                native_execution: openasr_server::NativeExecutionSupervisor::with_execution_services(
                    max_native_sessions_per_model,
                    native_execution_services,
                ),
                ffmpeg_bin,
                ffmpeg_bin_explicit,
                // Launch path is served identity; current() waits for attestation.
                model_pack_path: openasr_server::ActiveRuntimeSlot::requested(
                    model_source.model_pack_path,
                ),
            },
            launch_options,
        ) => result,
        _ = parent_watchdog::wait_for_shutdown(parent_shutdown) => Ok(()),
    }
}

/// True when this `serve` process was launched by the desktop supervisor,
/// which always sets the server instance-token env for its managed daemon
/// (`OPENASR_SERVER_INSTANCE_TOKEN`, consumed by `openasr-server` for
/// same-port restart identity).
fn supervised_daemon_launch() -> bool {
    env::var_os("OPENASR_SERVER_INSTANCE_TOKEN")
        .is_some_and(|value| !value.to_string_lossy().trim().is_empty())
}

/// Reads currently-active API key hashes from the local `apikeys.json` store
/// (see `openasr apikey create/list/revoke`). An unreadable store fails
/// closed (serve refuses to start) rather than silently opening loopback
/// access; a missing store is just "no keys yet" and returns empty.
fn load_active_api_key_hashes() -> Result<Vec<String>> {
    let Some(path) = openasr_core::apikeys::api_key_store_path() else {
        return Ok(Vec::new());
    };
    let store = openasr_core::apikeys::ApiKeyStore::load(&path)
        .with_context(|| format!("Could not load API key store at {}", path.display()))?;
    Ok(store.active_token_hashes())
}

const PAIRING_ADMIN_TOKEN_ENV: &str = "OPENASR_PAIRING_ADMIN_TOKEN";
const PAIRING_ADMIN_TOKEN_RANDOM_BYTES: usize = 32;

#[derive(Debug, Clone, Default)]
pub(super) struct ServeSecurityOptions {
    pub tls_self_signed: bool,
    pub tls_sans: Vec<String>,
    pub pairing_admin_token_env: Option<String>,
    pub pairing_admin_token_file: Option<PathBuf>,
}

fn serve_launch_options(
    addr: SocketAddr,
    security: ServeSecurityOptions,
    api_key_hashes: Vec<String>,
) -> Result<openasr_server::ServerLaunchOptions> {
    let tls = if security.tls_self_signed {
        openasr_server::ServerTlsConfig::self_signed(default_tls_subject_alt_names(
            addr,
            &security.tls_sans,
        ))
    } else {
        openasr_server::ServerTlsConfig::Disabled
    };
    let auth = match resolve_pairing_admin_token(&security)? {
        Some(token) => openasr_server::ServerAuth::pairing(token),
        // Local API keys (`openasr apikey create`) are a loopback-only escape
        // hatch: they let a trusted-but-explicit caller (a coding agent, a
        // script) require a bearer credential even from 127.0.0.1, where the
        // server otherwise trusts every caller by default. They must never
        // relax the non-loopback path, which stays fail-closed on TLS +
        // device pairing regardless of any configured key.
        None if addr.ip().is_loopback() => {
            openasr_server::ServerAuth::from_token_hashes(api_key_hashes)
        }
        None => openasr_server::ServerAuth::disabled(),
    };
    Ok(openasr_server::ServerLaunchOptions {
        auth,
        tls,
        ..Default::default()
    })
}

fn resolve_pairing_admin_token(security: &ServeSecurityOptions) -> Result<Option<String>> {
    if let Some(env_name) = security
        .pairing_admin_token_env
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        match env::var(env_name) {
            Ok(token) => {
                let token = token.trim();
                if token.is_empty() {
                    bail!("Pairing administrator token in ${env_name} must not be empty.");
                }
                return Ok(Some(token.to_string()));
            }
            Err(_) if security.pairing_admin_token_file.is_some() => {}
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("Could not read pairing administrator token from ${env_name}")
                });
            }
        }
    }

    if security.pairing_admin_token_file.is_some()
        && let Ok(token) = env::var(PAIRING_ADMIN_TOKEN_ENV)
    {
        let token = token.trim();
        if token.is_empty() {
            bail!("Pairing administrator token in ${PAIRING_ADMIN_TOKEN_ENV} must not be empty.");
        }
        return Ok(Some(token.to_string()));
    }

    if let Some(path) = security.pairing_admin_token_file.as_deref() {
        let loaded = load_or_create_pairing_admin_token(path)?;
        println!(
            "{}",
            pairing_admin_token_file_announcement(loaded.created, &loaded.token, path)
        );
        return Ok(Some(loaded.token));
    }

    Ok(None)
}

#[derive(Debug)]
struct PairingAdminTokenFile {
    token: String,
    created: bool,
}

fn pairing_admin_token_file_announcement(created: bool, token: &str, path: &Path) -> String {
    if created {
        format!("pairing admin token: {token} (saved at {})", path.display())
    } else {
        format!("using pairing admin token file {}", path.display())
    }
}

fn empty_pairing_admin_token_file_error(path: &Path) -> anyhow::Error {
    anyhow!(
        "Pairing administrator token file {} is empty. Replace it with a non-empty token or delete it so OpenASR can generate one.",
        path.display()
    )
}

fn read_nonempty_pairing_admin_token(path: &Path) -> Result<String> {
    let contents = fs::read_to_string(path).with_context(|| {
        format!(
            "Could not read pairing administrator token from {}",
            path.display()
        )
    })?;
    let token = contents.trim();
    if token.is_empty() {
        return Err(empty_pairing_admin_token_file_error(path));
    }
    Ok(token.to_string())
}

fn load_or_create_pairing_admin_token(path: &Path) -> Result<PairingAdminTokenFile> {
    match fs::read_to_string(path) {
        Ok(contents) => {
            let token = contents.trim();
            if token.is_empty() {
                return Err(empty_pairing_admin_token_file_error(path));
            }
            Ok(PairingAdminTokenFile {
                token: token.to_string(),
                created: false,
            })
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let generated = generate_pairing_admin_token()?;
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "Could not create directory for pairing administrator token {}",
                        parent.display()
                    )
                })?;
            }
            openasr_core::write_owner_only_file_atomically(path, generated.as_bytes())
                .with_context(|| {
                    format!(
                        "Could not write pairing administrator token to {}",
                        path.display()
                    )
                })?;
            // Re-read so a racing writer on a shared volume is what we serve.
            let persisted = read_nonempty_pairing_admin_token(path)?;
            Ok(PairingAdminTokenFile {
                created: persisted == generated,
                token: persisted,
            })
        }
        Err(error) => Err(error).with_context(|| {
            format!(
                "Could not read pairing administrator token from {}",
                path.display()
            )
        }),
    }
}

fn generate_pairing_admin_token() -> Result<String> {
    let mut bytes = [0u8; PAIRING_ADMIN_TOKEN_RANDOM_BYTES];
    getrandom::fill(&mut bytes).context("Could not generate a pairing administrator token")?;
    Ok(pairing_admin_token_hex(&bytes))
}

fn pairing_admin_token_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}

fn default_tls_subject_alt_names(addr: SocketAddr, configured: &[String]) -> Vec<String> {
    let mut names = configured
        .iter()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>();
    let ip = addr.ip().to_string();
    if !addr.ip().is_unspecified() && !names.iter().any(|name| name == &ip) {
        names.push(ip);
    }
    if addr.ip().is_loopback() && !names.iter().any(|name| name == "localhost") {
        names.push("localhost".to_string());
    }
    names
}

pub(crate) fn transcribe_with_backend(
    native_execution_services: &Arc<NativeExecutionServices>,
    backend_kind: BackendKind,
    request: TranscriptionRequest,
) -> Result<openasr_core::Transcription> {
    match backend_kind {
        BackendKind::Mock => transcribe_with_mock_backend(request).map_err(Into::into),
        BackendKind::Native => {
            configure_native_cpu_inference_threads();
            NativeBackend::new(Arc::clone(native_execution_services))
                .transcribe(request)
                .map_err(Into::into)
        }
    }
}

pub(crate) fn configure_native_cpu_inference_threads() {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return;
    }
    let Ok(available) = std::thread::available_parallelism() else {
        return;
    };
    let threads = available.get().min(5);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();
}

pub(super) fn resolve_ffmpeg_bin(
    cli_path: Option<PathBuf>,
    config: &OpenAsrConfig,
) -> Option<PathBuf> {
    resolve_explicit_ffmpeg_bin(cli_path, config).or_else(|| find_in_path("ffmpeg"))
}

/// Resolves ffmpeg only from explicit user choices (`--ffmpeg-bin`,
/// `OPENASR_FFMPEG_BIN`, or the persisted `media.ffmpeg_bin` config) --
/// excludes PATH auto-discovery. A system that merely happens to have ffmpeg
/// on PATH should not disable the in-process symphonia decode path, so this
/// is what decides `AudioPreparationOptions::with_ffmpeg_bin_explicit`.
pub(super) fn resolve_explicit_ffmpeg_bin(
    cli_path: Option<PathBuf>,
    config: &OpenAsrConfig,
) -> Option<PathBuf> {
    cli_path
        .or_else(|| env_path(OPENASR_FFMPEG_BIN))
        .or_else(|| config.media.ffmpeg_bin.as_ref().map(PathBuf::from))
}

pub(super) fn audio_preparation_options(
    backend: BackendKind,
    ffmpeg_bin: Option<PathBuf>,
    ffmpeg_bin_explicit: bool,
) -> AudioPreparationOptions {
    AudioPreparationOptions::new(backend)
        .with_ffmpeg_bin(ffmpeg_bin)
        .with_ffmpeg_bin_explicit(ffmpeg_bin_explicit)
        .with_native_non_wav_conversion(backend == BackendKind::Native)
}

pub(super) fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

pub(super) fn find_model<'a>(
    cards: &'a [ModelCard],
    model: &str,
) -> Result<openasr_core::ResolvedModel<'a>> {
    resolve_registry_model_ref(cards, model).map_err(|error| anyhow::anyhow!(error))
}

fn find_runtime_model_id(
    cards: &[ModelCard],
    catalog: Option<&openasr_core::ModelCatalog>,
    model: &str,
) -> Result<String> {
    if let Some(catalog) = catalog {
        match resolve_runtime_model_ref(cards, Some(catalog), model) {
            Ok(resolved) => return Ok(resolved.model_id),
            Err(error) if runtime_resolution_unknown_model(&error) => {}
            Err(error) => return Err(anyhow::anyhow!(error)),
        }
    }
    Ok(find_model(cards, model)?.card.id.clone())
}

fn runtime_resolution_unknown_model(error: &openasr_core::RuntimeModelResolutionError) -> bool {
    matches!(
        error,
        openasr_core::RuntimeModelResolutionError::Catalog(
            openasr_core::CatalogError::UnknownModel { .. }
        ) | openasr_core::RuntimeModelResolutionError::Registry(
            openasr_core::ModelResolutionError::UnknownModel(_)
        )
    )
}
#[cfg(test)]
pub(super) fn resolve_transcribe_model<'a>(
    cards: &'a [ModelCard],
    model: Option<&str>,
    home: &Path,
) -> Result<&'a ModelCard> {
    Ok(find_model(cards, &selected_model_ref(model, home)?)?.card)
}

pub(super) fn selected_model_ref(model: Option<&str>, home: &Path) -> Result<String> {
    if let Some(model) = model {
        return Ok(model.to_string());
    }

    Ok(
        openasr_core::default_selection::current_default_model(home)?
            .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
    )
}

pub(super) fn resolve_backend(
    backend: Option<BackendKind>,
    config: &OpenAsrConfig,
) -> Result<BackendKind> {
    if let Some(backend) = backend {
        return Ok(backend);
    }

    let configured = config
        .default_backend
        .as_deref()
        .unwrap_or(DEFAULT_BACKEND_ID);
    match configured {
        "mock" => Ok(BackendKind::Mock),
        // `native` is now the default: real transcription resolves an installed
        // pack by model id (and the CLI consent-pulls a missing one), so it no
        // longer needs an explicit `--backend native`.
        "native" => Ok(BackendKind::Native),
        other => {
            if is_retired_backend_id(other) {
                Err(anyhow::anyhow!(
                    "Saved default backend '{other}' is retired and no longer executable.\nRun `openasr config set default_backend mock` to migrate your persisted config, or pass `--backend mock` explicitly.",
                ))
            } else {
                parse_backend_kind(other).map_err(anyhow::Error::msg)
            }
        }
    }
}

pub(super) fn is_retired_backend_id(value: &str) -> bool {
    matches!(
        value,
        "whisper.cpp" | "sensevoice-onnx" | "sensevoice.cpp" | "transcribe-rs" | "sherpa-onnx"
    )
}

pub(super) fn ensure_diarization_supported(
    backend: BackendKind,
    model_pack_path: Option<&Path>,
    diarize: bool,
) -> Result<()> {
    if !diarize {
        return Ok(());
    }

    if diarization_supported(backend, model_pack_path) {
        return Ok(());
    }

    Err(anyhow::anyhow!(
        openasr_core::BackendError::DiarizationNotSupported {
            backend: backend_name(backend)
        }
    ))
}

fn diarization_supported(backend: BackendKind, model_pack_path: Option<&Path>) -> bool {
    match (backend, model_pack_path) {
        (BackendKind::Native, Some(pack_path)) => {
            openasr_core::native_runtime_transcription_capabilities_for_path(pack_path)
                .diarization
                .supported
        }
        // The recording-level external pipeline is model-agnostic, so without
        // a resolved pack path the native answer is exactly "is it installed".
        (BackendKind::Native, None) => openasr_core::diarize::external_diarization_available(),
        _ => {
            openasr_core::api::backend::TranscriptionBackendCapabilities::for_backend_kind(backend)
                .diarization
                .supported
        }
    }
}

pub(super) fn ensure_cli_diarization_packs_installed(
    native_execution_services: &Arc<NativeExecutionServices>,
    backend: BackendKind,
    model_pack_path: Option<&Path>,
    diarize: bool,
    consent: &crate::consent::PullConsent,
) -> Result<()> {
    if !diarize || backend != BackendKind::Native || diarization_supported(backend, model_pack_path)
    {
        return Ok(());
    }

    if consent.offline {
        return Err(crate::consent::CliExit::new(
            crate::consent::ExitCode::ModelNotInstalled,
            "Speaker diarization capability packs are not installed and OpenASR is offline.\nRun: openasr pull redimnet2-b6-cn && openasr pull pyannote-segmentation-3.0",
        )
        .into());
    }

    let home = openasr_home()?;
    let config = load_config(&home)?;
    let catalog = match load_cli_model_catalog(&home)? {
        Some(catalog) => catalog,
        None => openasr_core::load_model_catalog(None, &home)?,
    };
    let installed_packs = openasr_core::list_installed_packs(&home)?;
    let source_chain = openasr_core::resolve_chain(&config.effective_download_source());
    let required_embedder = catalog
        .speaker_diarization_required_embedder_pack()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Public catalog does not contain the ReDimNet2-B6 speaker-diarization embedder pack."
            )
        })?;

    let required_segmenter = catalog
        .speaker_diarization_required_segmenter_pack()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Public catalog does not contain the segmentation-3.0 speaker-diarization segmenter pack."
            )
        })?;

    install_cli_capability_pack_if_missing(
        native_execution_services,
        &installed_packs,
        &catalog,
        required_embedder,
        &home,
        &source_chain,
    )?;
    install_cli_capability_pack_if_missing(
        native_execution_services,
        &installed_packs,
        &catalog,
        required_segmenter,
        &home,
        &source_chain,
    )?;

    Ok(())
}

/// Whether `--word-timestamps=aligned` requires a backend it does not run on.
/// The alignment refinement pass re-decodes the full file and the finished
/// transcript through a second local pack, which only the native backend
/// supports; approximate (or omitted) timestamps are unaffected.
pub(super) fn ensure_word_timestamps_alignment_supported(
    backend: BackendKind,
    word_timestamps_mode: Option<WordTimestampsMode>,
) -> Result<()> {
    if !matches!(word_timestamps_mode, Some(WordTimestampsMode::Aligned)) {
        return Ok(());
    }
    if backend != BackendKind::Native {
        bail!("--word-timestamps=aligned requires the native backend.");
    }
    Ok(())
}

/// Passing `--word-timestamps=aligned` is itself the consent to install the
/// Qwen3-ForcedAligner-0.6B capability pack, mirroring `--diarize`'s ReDimNet2-B6
/// auto-install above -- `approximate` (or an omitted flag) never touches the
/// network.
pub(super) fn ensure_cli_word_timestamps_pack_installed(
    native_execution_services: &Arc<NativeExecutionServices>,
    backend: BackendKind,
    model_pack_path: Option<&Path>,
    diarize: bool,
    word_timestamps_mode: Option<WordTimestampsMode>,
    needs_subtitle_export: bool,
    consent: &crate::consent::PullConsent,
) -> Result<()> {
    let explicit_alignment = matches!(word_timestamps_mode, Some(WordTimestampsMode::Aligned));
    let voice_id_alignment = diarize
        && model_pack_path
            .and_then(openasr_core::native_runtime_model_adapter_for_path)
            .is_some_and(|adapter| adapter.requires_forced_aligner_for_voice_id());
    // Auto + SRT/VTT may need the aligner when native anchors fail runtime
    // validation. Preflight the pack so a missing capability is a clear error
    // (or a consent install) rather than a mid-run surprise.
    if (!explicit_alignment && !voice_id_alignment && !needs_subtitle_export)
        || backend != BackendKind::Native
    {
        return Ok(());
    }
    if openasr_core::word_timestamp_forced_aligner_available() {
        return Ok(());
    }

    if let Some(path) =
        std::env::var_os("OPENASR_FORCED_ALIGNER_PACK").filter(|value| !value.is_empty())
    {
        bail!(
            "OPENASR_FORCED_ALIGNER_PACK points to a missing or incompatible forced-alignment pack: {}\nReplace it with a current qwen3-forced-aligner-0.6b pack, or unset OPENASR_FORCED_ALIGNER_PACK and run: openasr pull qwen3-forced-aligner-0.6b",
            Path::new(&path).display()
        );
    }

    if consent.offline {
        return Err(crate::consent::CliExit::new(
            crate::consent::ExitCode::ModelNotInstalled,
            "The Qwen3 forced-alignment capability pack is missing or incompatible with the current precision contract, and OpenASR is offline.\nRun: openasr pull qwen3-forced-aligner-0.6b",
        )
        .into());
    }

    let home = openasr_home()?;
    let config = load_config(&home)?;
    let catalog = match load_cli_model_catalog(&home)? {
        Some(catalog) => catalog,
        None => openasr_core::load_model_catalog(None, &home)?,
    };
    let installed_packs = openasr_core::list_installed_packs(&home)?;
    let source_chain = openasr_core::resolve_chain(&config.effective_download_source());
    let required_pack = catalog.word_timestamps_forced_aligner_pack().ok_or_else(|| {
        anyhow::anyhow!(
            "Public catalog does not contain a word-timestamps forced-alignment capability pack."
        )
    })?;

    install_cli_capability_pack_if_missing(
        native_execution_services,
        &installed_packs,
        &catalog,
        required_pack,
        &home,
        &source_chain,
    )
}

fn install_cli_capability_pack_if_missing(
    native_execution_services: &Arc<NativeExecutionServices>,
    installed_packs: &[openasr_core::InstalledPack],
    catalog: &openasr_core::ModelCatalog,
    model: &openasr_core::CatalogModel,
    home: &Path,
    source_chain: &[openasr_core::DownloadSource],
) -> Result<()> {
    if openasr_core::resolve_installed_pack_reference_with_catalog(
        installed_packs,
        catalog,
        &model.pull_recommended,
    )?
    .is_some()
    {
        return Ok(());
    }
    let resolved = openasr_core::resolve_catalog_pull(
        catalog,
        &openasr_core::CatalogPullRequest {
            reference: model.pull_recommended.clone(),
            quant: None,
            size: None,
        },
    )?;
    if let Some(message) = crate::pull_cli::automatic_pull_license_refusal(&resolved) {
        bail!(message);
    }
    install_cli_capability_pack(native_execution_services, &resolved, home, source_chain)
}

fn install_cli_capability_pack(
    native_execution_services: &Arc<NativeExecutionServices>,
    resolved: &openasr_core::ResolvedCatalogPull,
    home: &Path,
    source_chain: &[openasr_core::DownloadSource],
) -> Result<()> {
    // Reuse the same progress UX as the main `pull` command (indicatif bar on a
    // TTY, plain periodic lines otherwise) instead of a second, weaker
    // hand-rolled renderer that never showed a progress bar for
    // diarization/word-timestamps/punc capability-pack downloads.
    let mut reporter = crate::progress::PullReporter::new(&resolved.pull);
    let progress = |event| reporter.on(event);
    openasr_core::PullModelPackRequest::new(resolved, home)
        .execution_services(native_execution_services.as_ref())
        .sources(source_chain)
        .execute(progress)?;
    Ok(())
}

pub(super) fn phrase_bias_options_from_cli(
    cli: &PhraseBiasCliOptions,
) -> Result<Option<openasr_core::PhraseBiasConfig>> {
    if cli.hotwords.is_empty() {
        if cli.hotword_boost.is_some() {
            bail!("--hotword-boost requires at least one --hotword.");
        }
        return Ok(None);
    }

    openasr_core::PhraseBiasConfig::from_phrases_with_default_boost(
        cli.hotwords.iter().cloned(),
        cli.hotword_boost,
    )
    .map(Some)
    .map_err(|error| anyhow::anyhow!("Invalid phrase bias CLI options: {error}"))
}

pub(super) fn ensure_phrase_bias_supported(
    backend: BackendKind,
    model_pack_path: Option<&Path>,
    phrase_bias: Option<&openasr_core::PhraseBiasConfig>,
) -> Result<()> {
    if phrase_bias.is_none_or(openasr_core::PhraseBiasConfig::is_empty) {
        return Ok(());
    }

    let capabilities = match (backend, model_pack_path) {
        (BackendKind::Native, Some(pack_path)) => {
            openasr_core::native_runtime_transcription_capabilities_for_path(pack_path)
        }
        _ => {
            openasr_core::api::backend::TranscriptionBackendCapabilities::for_backend_kind(backend)
        }
    };
    if capabilities.phrase_bias.supported {
        return Ok(());
    }

    if backend == BackendKind::Native
        && let Some(pack_path) = model_pack_path
        && let Some(adapter) = openasr_core::native_runtime_model_adapter_for_path(pack_path)
    {
        bail!(
            "--hotword is not supported by native model family '{}' ({}). Omit --hotword/--hotword-boost; the request was rejected instead of silently ignoring phrase_bias.",
            adapter.model_family(),
            adapter.adapter_id()
        );
    }

    Err(anyhow::anyhow!(
        openasr_core::BackendError::PhraseBiasNotSupported {
            backend: backend_name(backend)
        }
    ))
}

fn native_longform_options_from_cli(
    cli: &NativeLongFormCliOptions,
) -> Result<openasr_core::LongFormOptions> {
    let mut options = openasr_core::LongFormOptions::default();
    if let Some(segment_mode) = cli.segment_mode {
        options.mode = match segment_mode {
            NativeSegmentMode::Off => openasr_core::LongFormMode::Off,
            NativeSegmentMode::Auto => openasr_core::LongFormMode::Auto,
            NativeSegmentMode::Fixed => openasr_core::LongFormMode::Fixed,
            NativeSegmentMode::Energy => openasr_core::LongFormMode::Energy,
            NativeSegmentMode::Vad => openasr_core::LongFormMode::Vad,
        };
    }
    if let Some(chunk_seconds) = cli.chunk_seconds {
        options.chunk_seconds = chunk_seconds as f32;
    }
    if let Some(value) = cli.segment_overlap_seconds {
        options.overlap_seconds = value as f32;
    }
    if let Some(value) = cli.min_segment_seconds {
        options.min_chunk_seconds = value as f32;
    }
    if let Some(value) = cli.vad_padding_ms {
        options.padding_seconds = value as f32 / 1_000.0;
    }
    if let Some(value) = cli.vad_threshold_db {
        options.energy_silence_threshold_db = value;
    }
    if let Some(value) = cli.vad_min_silence_ms {
        options.vad.min_silence_duration_ms = u32::try_from(value).map_err(|_| {
            anyhow::anyhow!(
                "--vad-min-silence-ms value {value} is too large for native longform options"
            )
        })?;
    }
    options.suppress_silent_slices = cli.suppress_silent_slices;
    options.validate().map_err(|error| {
        anyhow::anyhow!("native longform options are invalid after CLI mapping: {error}")
    })?;
    Ok(options)
}

pub(super) fn native_longform_options_override_from_cli(
    cli: &NativeLongFormCliOptions,
) -> Result<Option<openasr_core::LongFormOptions>> {
    if *cli == NativeLongFormCliOptions::default() {
        return Ok(None);
    }
    native_longform_options_from_cli(cli).map(Some)
}

pub(super) fn backend_name(backend: BackendKind) -> &'static str {
    match backend {
        BackendKind::Mock => "mock",
        BackendKind::Native => "native",
    }
}

pub(super) fn print_audio_input_notes(info: &AudioInputInfo) {
    for issue in &info.issues {
        match issue {
            AudioInputIssue::UnknownExtension(extension) => eprintln!(
                "Note: unrecognized audio extension \".{extension}\"; OpenASR will pass the file to the selected backend."
            ),
        }
    }
}

pub(super) fn print_audio_preparation_notes(prepared: &PreparedAudioInput) {
    if prepared.samples().is_some() {
        eprintln!(
            "Note: decoded {} to 16 kHz mono in memory for the selected backend.",
            prepared.original().path.display()
        );
    } else if prepared.is_converted() {
        eprintln!(
            "Note: prepared {} as temporary 16 kHz mono PCM WAV for the selected backend.",
            prepared.original().path.display()
        );
    }
}

pub(super) enum TranscriptOutput<'a> {
    Single(Option<&'a Path>),
    Batch(&'a BatchOutputDirectory),
}

/// Renders `transcription` in every requested format and writes the output(s),
/// returning the paths written (empty when printed to stdout):
/// - one format, no `--output`, single input -> stdout;
/// - one format, `--output <file>`, single input -> that file;
/// - otherwise (several formats, or per-file batch mode) -> one
///   `<input_name>.<ext>` per format in `--output` (or next to the input).
pub(super) fn write_rendered_formats(
    transcription: &openasr_core::Transcription,
    formats: &[ResponseFormat],
    input: &Path,
    output: TranscriptOutput<'_>,
) -> Result<Vec<PathBuf>> {
    warn_about_truncated_decodes(transcription);
    warn_about_degraded_timeline(transcription);
    if let TranscriptOutput::Single(output) = output
        && formats.len() <= 1
    {
        let format = formats.first().copied().unwrap_or(ResponseFormat::Text);
        let rendered = render_transcription(transcription, format)
            .context("Could not render transcription output")?;
        return match output {
            Some(path) => {
                write_rendered_output_atomic(&rendered, path)?;
                Ok(vec![path.to_path_buf()])
            }
            None => {
                print!("{rendered}");
                Ok(Vec::new())
            }
        };
    }

    let dir = match output {
        TranscriptOutput::Batch(dir) => dir.path(),
        TranscriptOutput::Single(Some(dir)) => {
            ensure_batch_output_dir(dir)?;
            dir
        }
        TranscriptOutput::Single(None) => input.parent().unwrap_or_else(|| Path::new(".")),
    };
    let mut written = Vec::with_capacity(formats.len());
    for format in formats {
        let rendered = render_transcription(transcription, *format)
            .context("Could not render transcription output")?;
        let path = batch_output_path(dir, input, *format);
        if let TranscriptOutput::Batch(dir) = output {
            dir.atomic_write_text(&path, &rendered)
                .map_err(rendered_output_error)?;
        } else {
            write_rendered_output_atomic(&rendered, &path)?;
        }
        written.push(path);
    }
    Ok(written)
}

/// Tell the user, on stderr, when the transcript they are about to receive
/// does not cover all of the audio.
///
/// `json` / `verbose_json` carry this structurally, but `text`, `srt`, `vtt`
/// and `markdown` have nowhere to put it -- and those are the formats a person
/// reads directly. Without this line a decode the guard cut short is
/// indistinguishable from a short recording: same exit code, same shape, just
/// less text. Stderr keeps stdout byte-identical for anything piping the
/// transcript onward.
fn warn_about_degraded_timeline(transcription: &openasr_core::Transcription) {
    if let Some(reason) = &transcription.timeline_degraded_reason {
        eprintln!("warning: precise timeline is unavailable: {reason}");
    }
}

fn warn_about_truncated_decodes(transcription: &openasr_core::Transcription) {
    if transcription.truncated_decodes.is_empty() {
        return;
    }
    let source_ranges = transcription.truncated_source_audio_ranges();
    for truncated in &transcription.truncated_decodes {
        let where_ = match truncated.slice_index {
            Some(index) => format!("slice {index}"),
            None => "this recording".to_string(),
        };
        let covered = match truncated.truncation.transcript_covers_up_to_seconds {
            Some(seconds) => format!(" The transcript covers it only up to {seconds:.2}s."),
            None => String::new(),
        };
        let input_range =
            source_ranges
                .get(&truncated.slice_index)
                .map_or_else(String::new, |range| {
                    format!(
                        " Affected input in the original recording: [{:.2}s, {:.2}s).",
                        range.start_seconds, range.end_seconds
                    )
                });
        let cause = match truncated.truncation.reason {
            openasr_core::DecodeTruncationReason::DegenerateRepeatGuard => {
                "the model started repeating itself and decoding was stopped"
            }
            openasr_core::DecodeTruncationReason::BudgetExhausted => {
                "the decode ran out of its token budget before the model finished"
            }
        };
        eprintln!(
            "warning: the transcript is incomplete for {where_}: {cause}.{covered}{input_range}"
        );
    }
}

pub(super) fn write_rendered_output(rendered: &str, output: Option<&Path>) -> Result<()> {
    let Some(output) = output else {
        print!("{rendered}");
        return Ok(());
    };

    write_rendered_output_atomic(rendered, output)?;

    Ok(())
}

pub(super) fn write_rendered_output_atomic(rendered: &str, output: &Path) -> Result<()> {
    atomic_write_text(output, rendered).map_err(rendered_output_error)
}

fn rendered_output_error(error: openasr_core::OutputWriteError) -> anyhow::Error {
    if let Some(warning) = error.cleanup_warning() {
        eprintln!("{warning}");
    }
    anyhow::anyhow!("{error}")
}

pub(super) fn align_plain_transcript_command(
    native_execution_services: &Arc<NativeExecutionServices>,
    options: AlignCommandOptions<'_>,
) -> Result<()> {
    let dash = Path::new("-");
    if options.audio == dash && options.transcript == dash {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "audio and --transcript cannot both be '-' (stdin)".to_string(),
        )
        .into());
    }

    let home = openasr_home()?;
    let config = load_config(&home)?;
    let backend = resolve_backend(options.backend_kind, &config)?;
    if backend != BackendKind::Native {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "openasr align requires the native backend.".to_string(),
        )
        .into());
    }

    let needs_subtitle_export = options
        .formats
        .iter()
        .any(|format| matches!(format, ResponseFormat::Srt | ResponseFormat::Vtt));
    ensure_cli_word_timestamps_pack_installed(
        native_execution_services,
        backend,
        None,
        false,
        Some(WordTimestampsMode::Aligned),
        needs_subtitle_export,
        &options.consent,
    )?;

    let execution_target = parse_align_execution_target(options.execution_target)?;
    let audio_pathbuf = options.audio.to_path_buf();
    let stdin_audio = crate::maybe_read_stdin_to_temp(&audio_pathbuf)?;
    let audio_path = match &stdin_audio {
        Some(temp) => temp.path().to_path_buf(),
        None => audio_pathbuf,
    };
    let transcript_text = read_align_transcript(options.transcript)?;

    let ffmpeg_bin = resolve_ffmpeg_bin(options.runtime_paths.ffmpeg_bin.clone(), &config);
    let ffmpeg_bin_explicit =
        resolve_explicit_ffmpeg_bin(options.runtime_paths.ffmpeg_bin.clone(), &config).is_some();
    let prepared = openasr_core::prepare_audio_input(
        &audio_path,
        &audio_preparation_options(backend, ffmpeg_bin, ffmpeg_bin_explicit),
    )
    .map_err(|error| consent::CliExit::new(consent::ExitCode::InputError, error.to_string()))?;
    print_audio_input_notes(prepared.original());
    print_audio_preparation_notes(&prepared);

    let samples = if let Some(shared) = prepared.shared_samples() {
        shared
    } else {
        Arc::new(
            openasr_core::load_native_wav_16khz_mono_f32_v0(
                prepared.path(),
                "openasr align",
                "openasr align audio",
            )
            .map_err(|error| {
                consent::CliExit::new(consent::ExitCode::InputError, error.to_string())
            })?,
        )
    };
    if samples.is_empty() {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "Audio decoded to zero samples; cannot align transcript.".to_string(),
        )
        .into());
    }

    configure_native_cpu_inference_threads();
    let transcription = openasr_core::align_plain_transcript_to_audio(
        transcript_text,
        samples.as_slice(),
        native_execution_services,
        execution_target,
        options.language.as_deref(),
        options.keep_word_timestamps,
        &openasr_core::RequestExecutionContext::uncancellable(
            "standalone alignment CLI has no external request controller",
        ),
    )
    .map_err(|error| consent::CliExit::new(consent::ExitCode::RuntimeFailed, error.to_string()))?;
    write_rendered_formats(
        &transcription,
        options.formats,
        &audio_path,
        TranscriptOutput::Single(options.output),
    )?;
    Ok(())
}

fn read_align_transcript(path: &Path) -> Result<String> {
    if path == Path::new("-") {
        use std::io::Read;
        let mut buf = String::new();
        std::io::stdin()
            .lock()
            .read_to_string(&mut buf)
            .map_err(|error| {
                consent::CliExit::new(
                    consent::ExitCode::InputError,
                    format!("Could not read transcript from stdin: {error}"),
                )
            })?;
        return Ok(buf);
    }
    std::fs::read_to_string(path).map_err(|error| {
        consent::CliExit::new(
            consent::ExitCode::InputError,
            format!("Could not read transcript {}: {error}", path.display()),
        )
        .into()
    })
}

fn parse_align_execution_target(raw: Option<&str>) -> Result<openasr_core::ExecutionTarget> {
    let Some(raw) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(openasr_core::ExecutionTarget::Auto);
    };
    openasr_core::ExecutionTarget::parse(raw)
        .map_err(|error| consent::CliExit::new(consent::ExitCode::InputError, error).into())
}

pub(super) fn parse_response_format(value: &str) -> Result<ResponseFormat, String> {
    ResponseFormat::from_str(value)
}

pub(super) fn parse_benchmark_format(value: &str) -> Result<BenchmarkFormat, String> {
    BenchmarkFormat::from_str(value)
}

pub(super) fn parse_backend_kind(value: &str) -> Result<BackendKind, String> {
    BackendKind::from_str(value)
}

pub(super) fn parse_transcription_task(value: &str) -> Result<TranscriptionTask, String> {
    TranscriptionTask::from_str(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode, header},
    };
    use openasr_core::testing::TinyGgufFixtureSpec;
    use std::ffi::{OsStr, OsString};
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use tower::ServiceExt;

    #[cfg(unix)]
    #[test]
    fn batch_preflight_does_not_inspect_a_swapped_directory() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let held = root.path().join("held");
        let other = root.path().join("other");
        let out = root.path().join("out");
        fs::create_dir(&held).unwrap();
        fs::create_dir(&other).unwrap();
        let name = PathBuf::from("clip.wav.txt");
        let audio = held.join(&name);
        fs::write(&audio, b"recording").unwrap();
        let input = root.path().join("second.wav");
        symlink(&audio, &input).unwrap();
        symlink(&held, &out).unwrap();
        let directory = BatchOutputDirectory::open(&out).unwrap();
        fs::remove_file(&out).unwrap();
        symlink(&other, &out).unwrap();
        let result = check_existing_batch_outputs(&[input], &directory, [&name].into_iter());
        fs::remove_file(&out).unwrap();
        symlink(&held, &out).unwrap();
        assert!(result.is_err());
        assert_eq!(fs::read(&audio).unwrap(), b"recording");
    }

    #[cfg(unix)]
    #[test]
    fn batch_write_rejects_a_link_inserted_after_preflight() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("clip.wav");
        fs::write(&input, b"keep audio").unwrap();
        let formats = [ResponseFormat::Text];
        let batch = check_batch_destinations(std::slice::from_ref(&input), &formats, dir.path())
            .unwrap()
            .unwrap();
        let target = batch_output_path(dir.path(), &input, formats[0]);
        std::os::unix::fs::symlink(&input, &target).unwrap();
        let result =
            transcribe_with_mock_backend(TranscriptionRequest::new(input.clone(), "whisper-tiny"))
                .unwrap();
        assert!(
            write_rendered_formats(&result, &formats, &input, TranscriptOutput::Batch(&batch))
                .is_err()
        );
        assert_eq!(fs::read(input).unwrap(), b"keep audio");
        assert!(target.is_symlink());
    }

    #[test]
    fn installed_binary_resolves_quant_aliases_without_a_checkout_catalog() {
        let home = tempfile::tempdir().unwrap();
        let catalog = native_catalog_or_embedded(None, home.path()).unwrap();
        let cards = runtime_registry(Some(&catalog)).unwrap();
        for reference in ["xasr-zh-en:q8", "xasr-zh-en:q8_0"] {
            let resolved = resolve_runtime_model_ref(&cards, Some(&catalog), reference).unwrap();
            assert_eq!(resolved.runtime_model_id, "xasr-zh-en:q8_0");
        }
    }

    fn test_native_execution_services() -> Arc<NativeExecutionServices> {
        Arc::new(
            NativeExecutionServices::for_local_process()
                .expect("test execution services must construct"),
        )
    }

    fn sample_wav_fixture_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/jfk.wav")
            .canonicalize()
            .expect("sample wav fixture path must exist")
    }

    fn sample_prepared_audio() -> openasr_core::PreparedAudioInput {
        openasr_core::prepare_audio_input(
            sample_wav_fixture_path(),
            &audio_preparation_options(BackendKind::Native, None, false),
        )
        .expect("fixture wav must prepare")
    }

    // Regression guard for the batch (`transcribe --output <dir>` on a
    // directory/multiple files) entry point: it must log the same
    // `RequestSource::CliTranscribe` as the single-input path in `main.rs`,
    // since both are the same `transcribe` command.
    #[test]
    fn batch_item_transcription_request_labels_source_as_cli_transcribe() {
        let prepared = sample_prepared_audio();
        let context = BatchRunContext {
            punctuate: false,
            formats: &[ResponseFormat::Text],
            model_id: "whisper-small",
            model_pack_path: None,
            backend_kind: BackendKind::Native,
            ffmpeg_bin: None,
            ffmpeg_bin_explicit: false,
            longform: None,
            diarize: false,
            voice_id_embedder: openasr_core::config::VoiceIdEmbedderPreference::ReDimNet2,
            speakers: None,
            language: None,
            task: None,
        };
        let request =
            batch_item_transcription_request(&sample_wav_fixture_path(), &context, &prepared);
        assert_eq!(request.source, openasr_core::RequestSource::CliTranscribe);
        assert!(!request.punctuate, "batch must honor --no-punctuate");
        assert!(
            !request.needs_subtitle_export,
            "text-only batch must not force subtitle-precision timeline"
        );
    }

    #[test]
    fn batch_item_transcription_request_sets_subtitle_export_for_srt_vtt() {
        let prepared = sample_prepared_audio();
        for format in [ResponseFormat::Srt, ResponseFormat::Vtt] {
            let context = BatchRunContext {
                punctuate: true,
                formats: &[format],
                model_id: "whisper-small",
                model_pack_path: None,
                backend_kind: BackendKind::Native,
                ffmpeg_bin: None,
                ffmpeg_bin_explicit: false,
                longform: None,
                diarize: false,
                voice_id_embedder: openasr_core::config::VoiceIdEmbedderPreference::ReDimNet2,
                speakers: None,
                language: None,
                task: None,
            };
            let request =
                batch_item_transcription_request(&sample_wav_fixture_path(), &context, &prepared);
            assert!(request.punctuate);
            assert!(
                request.needs_subtitle_export,
                "{format:?} batch must match single-file needs_subtitle_export"
            );
        }
    }

    // Regression guard for `transcribe --benchmark`: it must log
    // `RequestSource::CliTranscribe`, not the separate `bench-suite` gate's
    // `CliBenchSuite` -- the two must stay distinguishable in `daemon.log`.
    #[test]
    fn benchmark_transcription_request_labels_source_as_cli_transcribe() {
        let prepared = sample_prepared_audio();
        let prepared_run = PreparedBackendRun {
            backend_kind: BackendKind::Native,
            model_source: ResolvedModelSource {
                model_id: "whisper-small".to_string(),
                model_pack_path: None,
            },
            ffmpeg_bin: None,
            ffmpeg_bin_explicit: false,
        };
        let request = benchmark_transcription_request(
            &prepared_run,
            &sample_wav_fixture_path(),
            None,
            &prepared,
        );
        assert_eq!(request.source, openasr_core::RequestSource::CliTranscribe);
    }

    struct EnvVarRestore {
        name: &'static str,
        previous: Option<OsString>,
    }

    impl EnvVarRestore {
        fn set(name: &'static str, value: &str) -> Self {
            Self::set_os(name, value)
        }

        fn set_os(name: &'static str, value: impl AsRef<OsStr>) -> Self {
            let previous = env::var_os(name);
            unsafe { env::set_var(name, value) };
            Self { name, previous }
        }

        fn remove(name: &'static str) -> Self {
            let previous = env::var_os(name);
            unsafe { env::remove_var(name) };
            Self { name, previous }
        }
    }

    impl Drop for EnvVarRestore {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => unsafe { env::set_var(self.name, value) },
                None => unsafe { env::remove_var(self.name) },
            }
        }
    }

    fn env_lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .expect("env test lock poisoned")
    }

    fn with_env_lock<T>(run: impl FnOnce() -> T) -> T {
        let _guard = env_lock();
        run()
    }

    fn install_fp16_quant_label_fixture(home: &Path) -> openasr_core::InstalledPack {
        use sha2::Digest as _;

        const MODEL_ID: &str = "moonshine-tiny";

        // This fixture tests install-record labels, not physical precision.
        let source = home.join("quant-label-fixture.oasr");
        let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer(MODEL_ID);

        openasr_core::testing::write_tiny_gguf_runtime_source(&source, &spec).unwrap();

        let bytes = fs::read(&source).unwrap();
        fs::remove_file(&source).unwrap();

        let sha256 = format!("{:x}", sha2::Sha256::digest(&bytes));
        let object = home
            .join("models/objects/sha256")
            .join(&sha256)
            .join("content");

        fs::create_dir_all(object.parent().unwrap()).unwrap();
        fs::write(&object, &bytes).unwrap();

        let pack = openasr_core::InstalledPack {
            model_id: MODEL_ID.to_string(),
            display_name: "Moonshine Tiny".to_string(),
            quant: "fp16".to_string(),
            suffix: "fp16".to_string(),
            pull: format!("{MODEL_ID}:fp16"),
            filename: format!("{MODEL_ID}-fp16.oasr"),
            path: object,
            url: format!("https://example.invalid/{MODEL_ID}-fp16.oasr"),
            hf_revision: "test".to_string(),
            sha256,
            size_bytes: bytes.len() as u64,
            installed_at_unix_seconds: 1,
            source: None,
        };

        let reference = home.join("models/refs/moonshine-tiny/fp16.json");
        fs::create_dir_all(reference.parent().unwrap()).unwrap();
        fs::write(reference, serde_json::to_vec(&pack).unwrap()).unwrap();

        pack
    }

    fn assert_native_installed_quant_resolution(
        model_ref: &str,
        explicit_pack: bool,
        expected_model_id: &str,
    ) {
        with_env_lock(|| {
            let temp = tempfile::tempdir().unwrap();
            let home = temp.path();

            let _home = EnvVarRestore::set_os("OPENASR_HOME", home);
            let _models_dir = EnvVarRestore::remove("OPENASR_MODELS_DIR");
            let _catalog_file = EnvVarRestore::remove("OPENASR_CATALOG_FILE");
            let _catalog_identity = EnvVarRestore::remove("OPENASR_CATALOG_IDENTITY");
            let _catalog_url = EnvVarRestore::remove("OPENASR_CATALOG_URL");

            let catalog = load_cli_model_catalog(home)
                .expect("repository catalog must load")
                .expect("repository catalog must be available");

            let recommended = openasr_core::resolve_catalog_pull(
                &catalog,
                &openasr_core::CatalogPullRequest {
                    reference: "moonshine-tiny".to_string(),
                    quant: None,
                    size: None,
                },
            )
            .unwrap();

            assert_ne!(
                openasr_core::canonical_quant_tag(&recommended.quant),
                "fp16",
                "catalog recommendation changed; review the test premise",
            );

            let pack = install_fp16_quant_label_fixture(home);
            let model_pack = explicit_pack.then_some(pack.path.as_path());

            let source = resolve_model_source_for_backend(
                "transcription",
                Some(model_ref),
                BackendKind::Native,
                model_pack,
                &OpenAsrConfig::default(),
                true,
            )
            .expect("installed native model source must resolve");

            assert_eq!(source.model_id, expected_model_id);

            let served = resolve_serve_model_source(
                Some(model_ref),
                BackendKind::Native,
                model_pack,
                false,
                &OpenAsrConfig::default(),
            )
            .expect("serve and transcription must agree on the installed quant");
            assert_eq!(served.model_id, source.model_id);
            assert_eq!(served.model_pack_path, source.model_pack_path);
            assert_eq!(source.model_pack_path, Some(pack.path));
        });
    }

    #[test]
    fn native_bare_model_keeps_automatically_selected_installed_quant() {
        assert_native_installed_quant_resolution("moonshine-tiny", false, "moonshine-tiny:fp16");
    }

    #[test]
    fn native_bare_model_keeps_explicit_installed_pack_quant() {
        assert_native_installed_quant_resolution("moonshine-tiny", true, "moonshine-tiny:fp16");
    }

    #[test]
    fn native_bare_model_does_not_invent_quant_for_an_unregistered_explicit_pack() {
        with_env_lock(|| {
            let temp = tempfile::tempdir().unwrap();
            let home = temp.path();
            let _home = EnvVarRestore::set_os("OPENASR_HOME", home);
            let _models_dir = EnvVarRestore::remove("OPENASR_MODELS_DIR");
            let _catalog_file = EnvVarRestore::remove("OPENASR_CATALOG_FILE");
            let _catalog_identity = EnvVarRestore::remove("OPENASR_CATALOG_IDENTITY");
            let _catalog_url = EnvVarRestore::remove("OPENASR_CATALOG_URL");
            let pack = install_fp16_quant_label_fixture(home);
            fs::remove_file(home.join("models/refs/moonshine-tiny/fp16.json")).unwrap();

            let source = resolve_model_source_for_backend(
                "transcription",
                Some("moonshine-tiny"),
                BackendKind::Native,
                Some(&pack.path),
                &OpenAsrConfig::default(),
                true,
            )
            .expect("explicit packs must work independently of installation records");

            assert_eq!(source.model_id, "moonshine-tiny");
            assert_eq!(source.model_pack_path, Some(pack.path));
        });
    }

    #[test]
    fn native_explicit_quant_alias_preserves_requested_quant() {
        assert_native_installed_quant_resolution("moonshine-tiny:q8", true, "moonshine-tiny:q8_0");
    }

    #[test]
    fn serve_without_checkout_preserves_non_default_quant_aliases() {
        let home = tempfile::tempdir().unwrap();
        let catalog = native_catalog_or_embedded(None, home.path()).unwrap();
        let path = home.path().join("installed-pack");
        for model in [
            "cohere-transcribe-2.0-nano:q4",
            "cohere-transcribe-2.0-nano:q4_k",
        ] {
            let source =
                native_source_at_path("serve", home.path(), path.clone(), Some(model), &catalog)
                    .unwrap();
            assert_eq!(source.model_id, "cohere-transcribe-2.0-nano:q4_k");
            assert_eq!(source.model_pack_path.as_ref(), Some(&path));
        }
    }

    #[test]
    fn serve_missing_explicit_quant_does_not_bind_another_installed_quant() {
        with_env_lock(|| {
            let temp = tempfile::tempdir().unwrap();
            let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());
            let _models_dir = EnvVarRestore::remove("OPENASR_MODELS_DIR");
            let _catalog_file = EnvVarRestore::remove("OPENASR_CATALOG_FILE");
            let _catalog_identity = EnvVarRestore::remove("OPENASR_CATALOG_IDENTITY");
            let _catalog_url = EnvVarRestore::remove("OPENASR_CATALOG_URL");
            install_fp16_quant_label_fixture(temp.path());
            let source = resolve_serve_model_source(
                Some("moonshine-tiny:q8"),
                BackendKind::Native,
                None,
                false,
                &OpenAsrConfig::default(),
            )
            .unwrap();
            assert_eq!(source.model_id, "moonshine-tiny:q8");
            assert!(source.model_pack_path.is_none());
        });
    }

    #[test]
    fn serve_auto_binds_default_from_content_addressed_ref_unless_no_model_is_explicit() {
        use sha2::Digest as _;

        with_env_lock(|| {
            let temp = tempfile::tempdir().unwrap();
            let home = temp.path();
            let _home = EnvVarRestore::set_os("OPENASR_HOME", home);
            let config = OpenAsrConfig {
                default_model: Some("moonshine-tiny".to_string()),
                ..Default::default()
            };
            openasr_core::save_config(home, &config).unwrap();

            let source = home.join("fixture-source.oasr");
            let spec =
                openasr_core::testing::TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer(
                    "moonshine-tiny",
                );
            openasr_core::testing::write_tiny_gguf_runtime_source(&source, &spec).unwrap();
            let bytes = std::fs::read(&source).unwrap();
            std::fs::remove_file(&source).unwrap();
            let sha256 = format!("{:x}", sha2::Sha256::digest(&bytes));
            let object = home
                .join("models/objects/sha256")
                .join(&sha256)
                .join("content");
            std::fs::create_dir_all(object.parent().unwrap()).unwrap();
            std::fs::write(&object, &bytes).unwrap();
            let reference = home.join("models/refs/moonshine-tiny/q8_0.json");
            std::fs::create_dir_all(reference.parent().unwrap()).unwrap();
            let pack = openasr_core::InstalledPack {
                model_id: "moonshine-tiny".to_string(),
                display_name: "Moonshine Tiny".to_string(),
                quant: "q8_0".to_string(),
                suffix: "q8".to_string(),
                pull: "moonshine-tiny:q8".to_string(),
                filename: "moonshine-tiny-q8_0.oasr".to_string(),
                path: object.clone(),
                url: "https://example.invalid/moonshine-tiny-q8_0.oasr".to_string(),
                hf_revision: "test".to_string(),
                sha256,
                size_bytes: bytes.len() as u64,
                installed_at_unix_seconds: 1,
                source: None,
            };
            std::fs::write(reference, serde_json::to_vec(&pack).unwrap()).unwrap();

            let resolved =
                resolve_serve_model_source(None, BackendKind::Native, None, false, &config)
                    .unwrap();
            assert_eq!(resolved.model_pack_path, Some(object));

            let explicitly_unbound =
                resolve_serve_model_source(None, BackendKind::Native, None, true, &config).unwrap();
            assert_eq!(explicitly_unbound.model_pack_path, None);
            assert_eq!(explicitly_unbound.model_id, NATIVE_RUNTIME_MODEL_ID_AUTO);
        });
    }

    #[test]
    fn selected_model_ref_explicit_wins_over_persisted_default() {
        let home = tempfile::tempdir().unwrap();
        assert_eq!(
            selected_model_ref(Some("whisper-large-v3-turbo"), home.path()).unwrap(),
            "whisper-large-v3-turbo"
        );
    }

    #[test]
    fn selected_model_ref_reads_v2_before_stale_legacy_projection() {
        let home = tempfile::tempdir().unwrap();
        openasr_core::save_config(
            home.path(),
            &OpenAsrConfig {
                default_model: Some("stale-model".to_string()),
                ..OpenAsrConfig::default()
            },
        )
        .unwrap();
        openasr_core::default_selection::persist_v2_record(
            home.path(),
            openasr_core::default_selection::ActiveModelSelectionV2 {
                schema_version:
                    openasr_core::default_selection::ACTIVE_MODEL_SELECTION_V2_SCHEMA_VERSION,
                selection_generation: 0,
                status: openasr_core::default_selection::ActiveModelSelectionStatus::Unset,
                pull: None,
                model_id: None,
                quant: None,
                architecture_id: None,
                expected_pack: None,
                quant_preference: openasr_core::QuantPreference::Auto,
                execution_intent: "auto".to_string(),
                checksum: String::new(),
            },
        )
        .unwrap();

        assert_eq!(
            selected_model_ref(None, home.path()).unwrap(),
            DEFAULT_MODEL_ID
        );
    }

    #[test]
    fn selected_model_ref_falls_back_to_default_model_id_when_unset() {
        let home = tempfile::tempdir().unwrap();
        assert_eq!(
            selected_model_ref(None, home.path()).unwrap(),
            DEFAULT_MODEL_ID
        );
    }

    #[test]
    fn native_longform_options_maps_energy_mode() {
        let options = native_longform_options_from_cli(&NativeLongFormCliOptions {
            segment_mode: Some(NativeSegmentMode::Energy),
            chunk_seconds: Some(42.0),
            segment_overlap_seconds: Some(0.75),
            vad_threshold_db: Some(-32.0),
            vad_min_silence_ms: Some(300),
            vad_padding_ms: Some(200),
            min_segment_seconds: Some(1.5),
            suppress_silent_slices: true,
        })
        .expect("options");
        assert_eq!(options.mode, openasr_core::LongFormMode::Energy);
        assert_eq!(options.chunk_seconds, 42.0);
        assert_eq!(options.overlap_seconds, 0.75);
        assert_eq!(options.min_chunk_seconds, 1.5);
        assert_eq!(options.padding_seconds, 0.2);
        assert_eq!(options.energy_silence_threshold_db, -32.0);
        assert!(options.suppress_silent_slices);
        assert_eq!(options.vad.min_silence_duration_ms, 300);
    }

    #[test]
    fn native_longform_options_fails_closed_on_invalid_overlap() {
        let error = native_longform_options_from_cli(&NativeLongFormCliOptions {
            segment_mode: Some(NativeSegmentMode::Fixed),
            chunk_seconds: Some(2.0),
            segment_overlap_seconds: Some(2.0),
            ..Default::default()
        })
        .expect_err("must fail");
        assert!(
            error
                .to_string()
                .contains("native longform options are invalid")
        );
    }

    #[test]
    fn native_longform_options_override_omits_default_cli_values() {
        let options =
            native_longform_options_override_from_cli(&NativeLongFormCliOptions::default())
                .expect("options");
        assert!(options.is_none());
    }

    #[test]
    fn native_longform_cli_defaults_match_core_defaults() {
        let cli = NativeLongFormCliOptions {
            segment_overlap_seconds: Some(0.5),
            ..Default::default()
        };
        let mapped = native_longform_options_override_from_cli(&cli)
            .expect("valid overlap")
            .expect("explicit default is an override");
        assert_eq!(mapped, openasr_core::LongFormOptions::default());
    }

    #[test]
    fn native_longform_options_override_keeps_explicit_non_default_values() {
        let options = native_longform_options_override_from_cli(&NativeLongFormCliOptions {
            segment_mode: Some(NativeSegmentMode::Energy),
            suppress_silent_slices: true,
            ..NativeLongFormCliOptions::default()
        })
        .expect("options");
        let options = options.expect("override");
        assert_eq!(options.mode, openasr_core::LongFormMode::Energy);
        assert!(options.suppress_silent_slices);
    }

    #[test]
    fn native_longform_options_override_keeps_explicit_auto_mode() {
        let options = native_longform_options_override_from_cli(&NativeLongFormCliOptions {
            segment_mode: Some(NativeSegmentMode::Auto),
            ..NativeLongFormCliOptions::default()
        })
        .expect("options");
        let options = options.expect("override");
        assert_eq!(options.mode, openasr_core::LongFormMode::Auto);
    }

    #[test]
    fn phrase_bias_cli_options_map_repeated_hotwords_to_core_config() {
        let config = phrase_bias_options_from_cli(&PhraseBiasCliOptions {
            hotwords: vec![" OpenASR  Core ".to_string(), "Qwen".to_string()],
            hotword_boost: Some(3.5),
        })
        .expect("phrase bias options")
        .expect("phrase bias config");

        assert_eq!(config.entries().len(), 2);
        assert_eq!(config.entries()[0].phrase(), "OpenASR Core");
        assert_eq!(config.entries()[0].boost(), 3.5);
        assert_eq!(config.entries()[1].phrase(), "Qwen");
    }

    #[test]
    fn phrase_bias_cli_options_use_default_boost_for_hotword() {
        let config = phrase_bias_options_from_cli(&PhraseBiasCliOptions {
            hotwords: vec!["OpenASR".to_string()],
            hotword_boost: None,
        })
        .expect("phrase bias options")
        .expect("phrase bias config");

        assert_eq!(
            config.entries()[0].boost(),
            openasr_core::DEFAULT_PHRASE_BIAS_BOOST
        );
    }

    #[test]
    fn phrase_bias_cli_options_reject_boost_without_hotword() {
        let error = phrase_bias_options_from_cli(&PhraseBiasCliOptions {
            hotwords: Vec::new(),
            hotword_boost: Some(2.0),
        })
        .expect_err("boost without hotword must fail")
        .to_string();

        assert!(error.contains("--hotword-boost requires at least one --hotword"));
    }

    #[test]
    fn phrase_bias_cli_options_do_not_echo_invalid_phrase() {
        let error = phrase_bias_options_from_cli(&PhraseBiasCliOptions {
            hotwords: vec![" \t\n ".to_string()],
            hotword_boost: Some(2.0),
        })
        .expect_err("empty hotword must fail")
        .to_string();

        assert!(error.contains("Invalid phrase bias CLI options"));
        assert!(!error.contains(" \t\n "));
    }

    #[test]
    fn phrase_bias_cli_uses_backend_capabilities() {
        let config = openasr_core::PhraseBiasConfig::from_phrases([("OpenASR", 2.0)])
            .expect("phrase bias fixture");

        ensure_phrase_bias_supported(BackendKind::Native, None, Some(&config))
            .expect("native backend advertises phrase-bias support");

        let error = ensure_phrase_bias_supported(BackendKind::Mock, None, Some(&config))
            .expect_err("mock phrase bias should fail closed")
            .to_string();
        assert!(error.contains("Phrase bias / hotword boosting is not supported"));
        assert!(error.contains(backend_name(BackendKind::Mock)));
        assert!(error.contains("silently ignoring phrase_bias"));
    }

    #[test]
    fn phrase_bias_cli_rejects_xasr_model_pack_early() {
        let temp = tempfile::tempdir().unwrap();
        let pack_path = temp.path().join("xasr-cli.oasr");
        let spec = TinyGgufFixtureSpec::xasr_zipformer_oasr_v1_runtime_ready("xasr-cli");
        openasr_core::testing::write_tiny_gguf_runtime_source(&pack_path, &spec).unwrap();
        let config = openasr_core::PhraseBiasConfig::from_phrases([("OpenASR", 2.0)])
            .expect("phrase bias fixture");

        let error =
            ensure_phrase_bias_supported(BackendKind::Native, Some(&pack_path), Some(&config))
                .expect_err("xasr phrase bias should fail early")
                .to_string();

        assert!(error.contains("--hotword is not supported"), "{error}");
        assert!(error.contains("xasr-zipformer"));
        assert!(error.contains("silently ignoring phrase_bias"));
    }

    #[test]
    fn diarization_cli_uses_backend_capabilities() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        // Isolate the model-agnostic external-pipeline probe from the host
        // machine's installed packs so the fail-closed expectations are hermetic.
        let _redimnet_pack = EnvVarRestore::remove("OPENASR_REDIMNET_PACK");
        let _segmenter_pack = EnvVarRestore::remove("OPENASR_PYANNOTE_PACK");
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());

        let error = ensure_diarization_supported(BackendKind::Mock, None, true)
            .expect_err("mock diarization should fail closed")
            .to_string();
        assert!(error.contains("speaker-embedder pack"));
        assert!(error.contains("redimnet2-b6-cn"));
        assert!(error.contains(backend_name(BackendKind::Mock)));

        let base_runtime_path = temp.path().join("whisper-base.oasr");
        let base_spec =
            openasr_core::testing::TinyGgufFixtureSpec::whisper_oasr_v1_non_streaming_cpu(
                "whisper-base",
            );
        openasr_core::testing::write_tiny_gguf_runtime_source(&base_runtime_path, &base_spec)
            .unwrap();

        let error =
            ensure_diarization_supported(BackendKind::Native, Some(&base_runtime_path), true)
                .expect_err("a family with no speaker source of its own must fail closed")
                .to_string();
        assert!(error.contains("speaker-embedder pack"));
        assert!(error.contains("redimnet2-b6-cn"));
        assert!(error.contains(backend_name(BackendKind::Native)));

        // Both recording-level support packs are required for an external
        // family. In-decoder families remain independent of this gate.
        let redimnet_pack = temp.path().join("redimnet.oasr");
        let segmenter_pack = temp.path().join("segmenter.oasr");
        std::fs::write(&redimnet_pack, b"GGUF\x00\x00\x00\x00").unwrap();
        std::fs::write(&segmenter_pack, b"GGUF\x00\x00\x00\x00").unwrap();
        let _installed_redimnet_pack =
            EnvVarRestore::set_os("OPENASR_REDIMNET_PACK", &redimnet_pack);
        let _installed_segmenter_pack =
            EnvVarRestore::set_os("OPENASR_PYANNOTE_PACK", &segmenter_pack);
        ensure_diarization_supported(BackendKind::Native, Some(&base_runtime_path), true)
            .expect("both external packs should pass the CLI gate for any native pack");
        ensure_diarization_supported(BackendKind::Native, None, true)
            .expect("both external packs should pass the CLI gate without a pack path");
    }

    #[test]
    fn word_timestamps_alignment_supported_only_when_aligned_requested() {
        // Absent / approximate never gates on backend -- only `aligned` does.
        ensure_word_timestamps_alignment_supported(BackendKind::Mock, None)
            .expect("no word-timestamps request is always fine");
        ensure_word_timestamps_alignment_supported(
            BackendKind::Mock,
            Some(WordTimestampsMode::Approximate),
        )
        .expect("approximate word timestamps do not require the native backend");
    }

    #[test]
    fn word_timestamps_alignment_requires_native_backend() {
        let error = ensure_word_timestamps_alignment_supported(
            BackendKind::Mock,
            Some(WordTimestampsMode::Aligned),
        )
        .expect_err("aligned refinement should reject the mock backend")
        .to_string();
        assert!(error.contains("--word-timestamps=aligned"));
        assert!(error.contains("native"));

        ensure_word_timestamps_alignment_supported(
            BackendKind::Native,
            Some(WordTimestampsMode::Aligned),
        )
        .expect("aligned refinement is allowed on the native backend");
    }

    #[test]
    fn word_timestamps_pack_install_is_a_no_op_without_aligned_mode() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());

        // Neither absent nor approximate ever touches the catalog/network.
        let execution_services = test_native_execution_services();
        ensure_cli_word_timestamps_pack_installed(
            &execution_services,
            BackendKind::Native,
            None,
            false,
            None,
            false,
            &crate::consent::PullConsent::default(),
        )
        .expect("no word-timestamps request never installs a pack");
        ensure_cli_word_timestamps_pack_installed(
            &execution_services,
            BackendKind::Native,
            None,
            false,
            Some(WordTimestampsMode::Approximate),
            false,
            &crate::consent::PullConsent::default(),
        )
        .expect("approximate word timestamps never install the forced-aligner pack");
        ensure_cli_word_timestamps_pack_installed(
            &execution_services,
            BackendKind::Mock,
            None,
            false,
            Some(WordTimestampsMode::Aligned),
            false,
            &crate::consent::PullConsent::default(),
        )
        .expect("the mock backend never needs the native-only forced-aligner pack");
    }

    #[test]
    fn offline_diarization_never_attempts_capability_pack_install() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());
        let _models_dir = EnvVarRestore::remove("OPENASR_MODELS_DIR");
        let _redimnet_pack = EnvVarRestore::remove("OPENASR_REDIMNET_PACK");
        let _pyannote_pack = EnvVarRestore::remove("OPENASR_PYANNOTE_PACK");
        let _diarizen_pack = EnvVarRestore::remove("OPENASR_DIARIZEN_PACK");
        let consent = crate::consent::PullConsent {
            offline: true,
            ..Default::default()
        };

        let error = ensure_cli_diarization_packs_installed(
            &test_native_execution_services(),
            BackendKind::Native,
            None,
            true,
            &consent,
        )
        .expect_err("offline diarization must fail before constructing a downloader");

        let exit = error
            .downcast_ref::<crate::consent::CliExit>()
            .expect("offline capability failure must preserve the stable CLI exit contract");
        assert_eq!(exit.code, crate::consent::ExitCode::ModelNotInstalled);
        assert!(exit.message.contains("OpenASR is offline"));
        assert!(exit.message.contains("openasr pull redimnet2-b6-cn"));
        assert!(exit.message.contains("pyannote-segmentation-3.0"));
    }

    #[test]
    fn offline_aligned_timestamps_never_attempt_capability_pack_install() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());
        let _models_dir = EnvVarRestore::remove("OPENASR_MODELS_DIR");
        let _aligner_pack = EnvVarRestore::set_os("OPENASR_FORCED_ALIGNER_PACK", "");
        let consent = crate::consent::PullConsent {
            offline: true,
            ..Default::default()
        };

        let error = ensure_cli_word_timestamps_pack_installed(
            &test_native_execution_services(),
            BackendKind::Native,
            None,
            false,
            Some(WordTimestampsMode::Aligned),
            false,
            &consent,
        )
        .expect_err(
            "an empty pack override is unset and offline alignment fails before constructing a downloader",
        );

        let exit = error
            .downcast_ref::<crate::consent::CliExit>()
            .expect("offline capability failure must preserve the stable CLI exit contract");
        assert_eq!(exit.code, crate::consent::ExitCode::ModelNotInstalled);
        assert!(exit.message.contains("OpenASR is offline"));
        assert!(exit.message.contains("qwen3-forced-aligner-0.6b"));
        assert!(!exit.message.contains(":q8_0"));
    }

    #[test]
    fn invalid_forced_aligner_override_points_to_the_catalog_default() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());
        let invalid_pack = temp.path().join("legacy-q4.oasr");
        let _aligner_pack = EnvVarRestore::set_os("OPENASR_FORCED_ALIGNER_PACK", &invalid_pack);

        let error = ensure_cli_word_timestamps_pack_installed(
            &test_native_execution_services(),
            BackendKind::Native,
            None,
            false,
            Some(WordTimestampsMode::Aligned),
            false,
            &crate::consent::PullConsent::default(),
        )
        .expect_err("an invalid explicit override must fail before catalog pull")
        .to_string();

        assert!(error.contains("OPENASR_FORCED_ALIGNER_PACK"), "{error}");
        assert!(
            error.contains(&invalid_pack.display().to_string()),
            "{error}"
        );
        assert!(
            error.contains("unset OPENASR_FORCED_ALIGNER_PACK"),
            "{error}"
        );
        assert!(
            error.contains("openasr pull qwen3-forced-aligner-0.6b"),
            "{error}"
        );
        assert!(!error.contains(":q8_0"), "{error}");
    }

    #[test]
    fn remote_serve_tls_sans_include_bound_ip_and_localhost() {
        let names = default_tls_subject_alt_names(
            "127.0.0.1:8443".parse().unwrap(),
            &["OpenASR.local".to_string(), " ".to_string()],
        );

        assert_eq!(
            names,
            vec![
                "OpenASR.local".to_string(),
                "127.0.0.1".to_string(),
                "localhost".to_string()
            ]
        );
    }

    #[test]
    fn remote_serve_tls_sans_do_not_add_unspecified_address() {
        let names = default_tls_subject_alt_names("0.0.0.0:8443".parse().unwrap(), &[]);

        assert!(names.is_empty());
    }

    #[test]
    fn remote_serve_pairing_token_env_must_exist_and_be_nonempty() {
        with_env_lock(|| {
            unsafe { env::remove_var("OPENASR_TEST_PAIRING_TOKEN") };
            let error = serve_launch_options(
                "127.0.0.1:8443".parse().unwrap(),
                ServeSecurityOptions {
                    pairing_admin_token_env: Some("OPENASR_TEST_PAIRING_TOKEN".to_string()),
                    ..Default::default()
                },
                Vec::new(),
            )
            .expect_err("missing env must fail")
            .to_string();
            assert!(error.contains("OPENASR_TEST_PAIRING_TOKEN"));

            unsafe { env::set_var("OPENASR_TEST_PAIRING_TOKEN", "  ") };
            let error = serve_launch_options(
                "127.0.0.1:8443".parse().unwrap(),
                ServeSecurityOptions {
                    pairing_admin_token_env: Some("OPENASR_TEST_PAIRING_TOKEN".to_string()),
                    ..Default::default()
                },
                Vec::new(),
            )
            .expect_err("empty env must fail")
            .to_string();
            assert!(error.contains("must not be empty"));
            unsafe { env::remove_var("OPENASR_TEST_PAIRING_TOKEN") };
        });
    }

    #[tokio::test]
    async fn remote_serve_pairing_token_env_configures_real_pairing_auth() {
        let launch_options = {
            let _guard = env_lock();
            let _restore = EnvVarRestore::set("OPENASR_TEST_PAIRING_TOKEN_OK", "pair-admin-secret");
            serve_launch_options(
                "127.0.0.1:8443".parse().unwrap(),
                ServeSecurityOptions {
                    tls_self_signed: true,
                    pairing_admin_token_env: Some("OPENASR_TEST_PAIRING_TOKEN_OK".to_string()),
                    ..Default::default()
                },
                Vec::new(),
            )
            .expect("serve launch options")
        };

        match &launch_options.tls {
            openasr_server::ServerTlsConfig::SelfSigned { subject_alt_names } => {
                assert!(subject_alt_names.iter().any(|name| name == "127.0.0.1"));
                assert!(subject_alt_names.iter().any(|name| name == "localhost"));
            }
            openasr_server::ServerTlsConfig::Disabled => panic!("expected self-signed TLS"),
        }

        let app = openasr_server::app_with_runtime_and_distribution_and_launch_options(
            openasr_server::ServerRuntime::default(),
            openasr_server::DistributionRuntime::default(),
            launch_options,
        );
        let create = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/pairing/requests")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"device_name":"CLI Remote"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create.status(), StatusCode::ACCEPTED);
        let create_body = to_bytes(create.into_body(), 1024 * 64).await.unwrap();
        let create_json: serde_json::Value = serde_json::from_slice(&create_body).unwrap();
        let request_id = create_json["request_id"].as_str().unwrap();

        let unauthorized = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/pairing/requests/{request_id}/approve"))
                    .header(header::AUTHORIZATION, "Bearer wrong-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        let approved = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/pairing/requests/{request_id}/approve"))
                    .header(header::AUTHORIZATION, "Bearer pair-admin-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(approved.status(), StatusCode::OK);
    }

    #[test]
    fn supervised_daemon_launch_detects_instance_token_env() {
        with_env_lock(|| {
            let _removed = EnvVarRestore::remove("OPENASR_SERVER_INSTANCE_TOKEN");
            assert!(!supervised_daemon_launch());
            let _blank = EnvVarRestore::set("OPENASR_SERVER_INSTANCE_TOKEN", "  ");
            assert!(!supervised_daemon_launch());
            let _set = EnvVarRestore::set("OPENASR_SERVER_INSTANCE_TOKEN", "desktop-token");
            assert!(supervised_daemon_launch());
        });
    }

    async fn models_status(app: axum::Router, bearer: Option<&str>) -> StatusCode {
        let mut request = Request::builder().method("GET").uri("/v1/models");
        if let Some(bearer) = bearer {
            request = request.header(header::AUTHORIZATION, format!("Bearer {bearer}"));
        }
        app.oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[tokio::test]
    async fn serve_loopback_without_configured_keys_leaves_auth_disabled() {
        let launch_options = serve_launch_options(
            "127.0.0.1:8080".parse().unwrap(),
            ServeSecurityOptions::default(),
            Vec::new(),
        )
        .expect("serve launch options");
        let app = openasr_server::app_with_runtime_and_distribution_and_launch_options(
            openasr_server::ServerRuntime::default(),
            openasr_server::DistributionRuntime::default(),
            launch_options,
        );

        assert_eq!(models_status(app, None).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn serve_loopback_with_configured_key_requires_matching_bearer() {
        let key_hash = openasr_core::apikeys::hash_api_key_token("oasr_sk_test-agent-key");
        let launch_options = serve_launch_options(
            "127.0.0.1:8080".parse().unwrap(),
            ServeSecurityOptions::default(),
            vec![key_hash],
        )
        .expect("serve launch options");
        let build_app = || {
            openasr_server::app_with_runtime_and_distribution_and_launch_options(
                openasr_server::ServerRuntime::default(),
                openasr_server::DistributionRuntime::default(),
                launch_options.clone(),
            )
        };

        assert_eq!(
            models_status(build_app(), None).await,
            StatusCode::UNAUTHORIZED,
            "loopback must require the key once one is configured"
        );
        assert_eq!(
            models_status(build_app(), Some("wrong-key")).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            models_status(build_app(), Some("oasr_sk_test-agent-key")).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn serve_non_loopback_ignores_configured_keys_without_pairing() {
        let key_hash = openasr_core::apikeys::hash_api_key_token("oasr_sk_test-agent-key");
        let launch_options = serve_launch_options(
            "0.0.0.0:8080".parse().unwrap(),
            ServeSecurityOptions::default(),
            vec![key_hash],
        )
        .expect("serve launch options");
        let app = openasr_server::app_with_runtime_and_distribution_and_launch_options(
            openasr_server::ServerRuntime::default(),
            openasr_server::DistributionRuntime::default(),
            launch_options,
        );

        // A locally-created API key must never substitute for device pairing
        // on a non-loopback bind: `validate_listen_security` is what actually
        // fail-closes this bind (no TLS/auth), but at the auth-construction
        // level the key must not have been wired in either.
        assert_eq!(
            models_status(app, Some("oasr_sk_test-agent-key")).await,
            StatusCode::OK,
            "non-loopback must not honor a loopback-only API key"
        );
    }

    #[test]
    fn pairing_admin_token_file_generates_owner_only_nonempty_token() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("pairing-admin-token");
        let loaded = load_or_create_pairing_admin_token(&path).expect("generate token");
        assert!(loaded.created, "missing file must count as a create");
        assert!(
            !loaded.token.is_empty(),
            "generated token must be non-empty"
        );
        assert_eq!(
            fs::read_to_string(&path).unwrap().trim(),
            loaded.token,
            "generated token must be persisted as written"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "generated token file must be owner-only");
        }
    }

    #[test]
    fn pairing_admin_token_file_reuses_existing_contents() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("pairing-admin-token");
        fs::write(&path, "already-set-token\n").unwrap();
        let first = load_or_create_pairing_admin_token(&path).expect("load token");
        assert!(!first.created, "existing file must not count as a create");
        assert_eq!(first.token, "already-set-token");
        let second = load_or_create_pairing_admin_token(&path).expect("reuse token");
        assert!(!second.created);
        assert_eq!(second.token, first.token);
        assert_eq!(
            fs::read(&path).unwrap(),
            b"already-set-token\n",
            "an existing token file must not be rewritten"
        );
    }

    #[test]
    fn pairing_admin_token_file_rejects_empty_contents() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("pairing-admin-token");
        fs::write(&path, "  \n").unwrap();
        let error = load_or_create_pairing_admin_token(&path)
            .expect_err("empty token file must fail")
            .to_string();
        assert!(error.contains("is empty"), "{error}");
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "  \n",
            "a rejected empty token file must be left untouched"
        );
    }

    #[test]
    fn pairing_admin_token_file_announcement_omits_secret_on_reuse() {
        let path = Path::new("/data/pairing-admin-token");
        let created = pairing_admin_token_file_announcement(true, "secret-token", path);
        assert!(created.contains("secret-token"), "{created}");
        assert!(
            created.contains("saved at /data/pairing-admin-token"),
            "{created}"
        );
        let reused = pairing_admin_token_file_announcement(false, "secret-token", path);
        assert!(
            !reused.contains("secret-token"),
            "reuse must not reprint the token: {reused}"
        );
        assert!(reused.contains("/data/pairing-admin-token"), "{reused}");
    }

    #[tokio::test]
    async fn non_loopback_pairing_token_file_and_tls_enable_pairing_auth() {
        let launch_options = with_env_lock(|| {
            let _escape = EnvVarRestore::remove("OPENASR_ALLOW_INSECURE_NON_LOOPBACK");
            let _supplied = EnvVarRestore::remove(PAIRING_ADMIN_TOKEN_ENV);
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("pairing-admin-token");
            serve_launch_options(
                "0.0.0.0:8080".parse().unwrap(),
                ServeSecurityOptions {
                    tls_self_signed: true,
                    pairing_admin_token_file: Some(path),
                    ..Default::default()
                },
                Vec::new(),
            )
            .expect("serve launch options")
        });
        match &launch_options.tls {
            openasr_server::ServerTlsConfig::SelfSigned { .. } => {}
            openasr_server::ServerTlsConfig::Disabled => panic!("expected self-signed TLS"),
        }
        let app = openasr_server::app_with_runtime_and_distribution_and_launch_options(
            openasr_server::ServerRuntime::default(),
            openasr_server::DistributionRuntime::default(),
            launch_options,
        );
        assert_eq!(
            models_status(app, None).await,
            StatusCode::UNAUTHORIZED,
            "generated pairing token must gate non-loopback API access"
        );
    }

    #[tokio::test]
    async fn non_loopback_without_pairing_token_leaves_auth_disabled() {
        let launch_options = serve_launch_options(
            "0.0.0.0:8080".parse().unwrap(),
            ServeSecurityOptions {
                tls_self_signed: true,
                ..Default::default()
            },
            Vec::new(),
        )
        .expect("serve launch options");
        match &launch_options.tls {
            openasr_server::ServerTlsConfig::SelfSigned { .. } => {}
            openasr_server::ServerTlsConfig::Disabled => panic!("expected self-signed TLS"),
        }
        let app = openasr_server::app_with_runtime_and_distribution_and_launch_options(
            openasr_server::ServerRuntime::default(),
            openasr_server::DistributionRuntime::default(),
            launch_options,
        );
        assert_eq!(
            models_status(app, None).await,
            StatusCode::OK,
            "without a pairing token, launch options must not enable auth"
        );
    }

    #[tokio::test]
    async fn pairing_admin_token_env_overrides_token_file() {
        let launch_options = with_env_lock(|| {
            let _escape = EnvVarRestore::remove("OPENASR_ALLOW_INSECURE_NON_LOOPBACK");
            let _supplied = EnvVarRestore::set(PAIRING_ADMIN_TOKEN_ENV, "operator-supplied-token");
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("pairing-admin-token");
            let launch_options = serve_launch_options(
                "0.0.0.0:8080".parse().unwrap(),
                ServeSecurityOptions {
                    tls_self_signed: true,
                    pairing_admin_token_file: Some(path.clone()),
                    ..Default::default()
                },
                Vec::new(),
            )
            .expect("serve launch options");
            assert!(
                !path.exists(),
                "a supplied OPENASR_PAIRING_ADMIN_TOKEN must not create the token file"
            );
            launch_options
        });
        let app = openasr_server::app_with_runtime_and_distribution_and_launch_options(
            openasr_server::ServerRuntime::default(),
            openasr_server::DistributionRuntime::default(),
            launch_options,
        );
        assert_eq!(
            models_status(app.clone(), None).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            models_status(app, Some("operator-supplied-token")).await,
            StatusCode::OK
        );
    }

    fn align_options<'a>(
        audio: &'a Path,
        transcript: &'a Path,
        language: Option<String>,
    ) -> AlignCommandOptions<'a> {
        AlignCommandOptions {
            audio,
            transcript,
            formats: &[ResponseFormat::Text],
            language,
            output: None,
            backend_kind: Some(BackendKind::Native),
            runtime_paths: RuntimePathOverrides::default(),
            execution_target: Some("cpu"),
            keep_word_timestamps: true,
            consent: crate::consent::PullConsent {
                assume_yes: false,
                offline: true,
            },
        }
    }

    #[test]
    fn align_command_fails_closed_without_forced_aligner_pack() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());
        let _pack = EnvVarRestore::remove("OPENASR_FORCED_ALIGNER_PACK");
        let audio = sample_wav_fixture_path();
        let transcript = temp.path().join("transcript.txt");
        std::fs::write(&transcript, "hello world").unwrap();
        let error = align_plain_transcript_command(
            &test_native_execution_services(),
            align_options(&audio, &transcript, Some("en".into())),
        )
        .expect_err("align without the forced-aligner pack must fail closed")
        .to_string();
        assert!(
            error.to_ascii_lowercase().contains("align")
                || error.to_ascii_lowercase().contains("pack")
                || error.to_ascii_lowercase().contains("install"),
            "missing pack error must mention the aligner pack, got {error}"
        );
    }

    #[test]
    fn align_command_fails_closed_on_empty_transcript() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());
        let _pack = EnvVarRestore::remove("OPENASR_FORCED_ALIGNER_PACK");
        let audio = sample_wav_fixture_path();
        let transcript = temp.path().join("empty.txt");
        std::fs::write(&transcript, "   \n").unwrap();
        let error = align_plain_transcript_command(
            &test_native_execution_services(),
            align_options(&audio, &transcript, Some("en".into())),
        )
        .expect_err("empty manuscript must fail closed")
        .to_string();
        assert!(
            !error.is_empty(),
            "empty transcript must produce a fail-closed error"
        );
    }

    #[test]
    fn align_command_fails_closed_for_japanese_language_tag() {
        let _guard = env_lock();
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set_os("OPENASR_HOME", temp.path());
        let _pack = EnvVarRestore::remove("OPENASR_FORCED_ALIGNER_PACK");
        let audio = sample_wav_fixture_path();
        let transcript = temp.path().join("ja.txt");
        std::fs::write(&transcript, "日本語の原稿です").unwrap();
        let error = align_plain_transcript_command(
            &test_native_execution_services(),
            align_options(&audio, &transcript, Some("ja".into())),
        )
        .expect_err("ja-tagged manuscript must fail closed")
        .to_string();
        let lower = error.to_ascii_lowercase();
        assert!(
            lower.contains("japan")
                || lower.contains("ja")
                || lower.contains("align")
                || lower.contains("pack")
                || lower.contains("language"),
            "ja fail-closed error must be observable, got {error}"
        );
    }
}
