use std::{
    env, fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use openasr_core::api::backend::transcribe_with_mock_backend;
use openasr_core::{
    AudioInputInfo, AudioInputIssue, AudioPreparationOptions, BackendKind, BatchFailure,
    BatchOutput, BatchSummary, BenchmarkFormat, BenchmarkResult, CATALOG_SIGNATURE_KEY_ID,
    CohereLocalSourceImportRequest, ConfigKey, DEFAULT_BACKEND_ID, DEFAULT_MODEL_ID, ModelCard,
    MossTdImportRequest, NATIVE_RUNTIME_MODEL_ID_AUTO, NativeBackend, NativeExecutionServices,
    OpenAsrConfig, PreparedAudioInput, Qwen3AsrLocalSourceImportRequest,
    Qwen3ForcedAlignerLocalSourceImportRequest, ResponseFormat, TranscriptionBackend,
    TranscriptionRequest, WhisperLocalSourceImportRequest, atomic_write_text, config_path,
    convert_local_cohere_source_to_runtime_pack,
    convert_local_moss_transcribe_diarize_source_to_runtime_pack,
    convert_local_qwen_forced_aligner_source_to_runtime_pack,
    convert_local_qwen_source_to_runtime_pack, convert_local_whisper_hf_source_to_runtime_pack,
    derive_catalog_public_key_hex, discover_batch_inputs, embedded_catalog_fingerprint,
    load_config, models_dir, openasr_home, parse_model_catalog, parse_model_ref,
    render_batch_summary, render_benchmark, render_catalog_signature_manifest,
    render_validated_qualification_manifest_signature, resolve_registry_model_ref,
    resolve_runtime_model_ref, runtime_registry, save_config,
    validate_local_native_model_pack_path, verify_and_parse_qualification_manifest,
    verify_catalog_signature_manifest, verify_local_catalog_signature_manifest,
};

mod archive_cli;
mod backend_plugin_cli;
mod bench_receipt_cli;
mod bench_suite_cli;
mod catalog_cli;
mod cli_args;
mod consent;
mod doctor_cli;
mod live;
mod memory_pressure_helper;
mod model_pack_cli;
mod native_segment_cli;
mod ownership_evidence_cli;
mod panic_hook;
mod parent_watchdog;
mod progress;
mod pull_cli;
mod qualification_cli;
mod real_family_cli;
mod recommend_cli;
#[cfg(windows)]
mod windows_job;

use catalog_cli::*;
use cli_args::*;
use doctor_cli::*;
use model_pack_cli::*;
use native_segment_cli::*;

const OPENASR_FFMPEG_BIN: &str = "OPENASR_FFMPEG_BIN";
const OPENASR_CATALOG_SIGNING_KEY_SEED_HEX: &str = "OPENASR_CATALOG_SIGNING_KEY_SEED_HEX";
const UNSET_VALUE: &str = "<unset>";

// Only report conditions proven by a typed cause. A failed signature, for
// example, must not be presented as an unavailable device.
fn recovery_record(error: &anyhow::Error) -> Option<serde_json::Value> {
    use openasr_core::{BackendError, PullError};
    use serde_json::json;
    for cause in error.chain() {
        if let Some(PullError::InsufficientSpace {
            needed_bytes,
            available_bytes,
            ..
        }) = cause.downcast_ref::<PullError>()
        {
            return Some(json!({"status":"disk_full", "needed_bytes":needed_bytes,
                               "available_bytes":available_bytes}));
        }
        if let Some(io) = cause.downcast_ref::<std::io::Error>()
            && io.kind() == std::io::ErrorKind::StorageFull
        {
            return Some(json!({"status":"disk_full"}));
        }
        if cause
            .downcast_ref::<BackendError>()
            .is_some_and(BackendError::is_device_unavailable)
        {
            return Some(json!({"status":"backend_unavailable"}));
        }
    }
    None
}

/// Prints the error and exits with its [`consent::ExitCode`] when one is
/// attached (a scriptable failure-class contract), or the generic `1` otherwise.
/// clap keeps its own `2` for usage/argument errors.
fn exit_with_error(error: &anyhow::Error) -> ! {
    if let Some(record) = recovery_record(error) {
        eprintln!("{record}");
    }
    eprintln!("Error: {error}");
    for cause in error.chain().skip(1) {
        eprintln!("Caused by: {cause}");
    }
    let code = error
        .downcast_ref::<consent::CliExit>()
        .map(|exit| exit.code as i32)
        .unwrap_or(1);
    std::process::exit(code);
}

#[cfg(windows)]
fn main() {
    let handle = std::thread::Builder::new()
        .name("openasr-cli-main".to_owned())
        .stack_size(8 * 1024 * 1024)
        .spawn(windows_main_with_expanded_stack)
        .expect("failed to spawn OpenASR CLI main thread");

    if let Err(panic) = handle.join() {
        std::panic::resume_unwind(panic);
    }
}

#[cfg(windows)]
fn windows_main_with_expanded_stack() {
    // Make the console UTF-8 before any output so non-ASCII (Chinese model
    // names, transcripts, paths) renders instead of mojibake.
    set_console_utf8();

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("Error: failed to initialize async runtime: {error}");
            std::process::exit(1);
        }
    };

    if let Err(error) = runtime.block_on(run()) {
        exit_with_error(&error);
    }
}

/// Switch the Windows console to UTF-8 so non-ASCII output (Chinese model
/// names, transcripts, paths) renders correctly instead of mojibake. Without
/// it the console uses the legacy OEM/ANSI code page (e.g. 936/GBK on zh-CN
/// Windows), which garbles the UTF-8 bytes emitted by the C engine's stdio and
/// any redirected output. Equivalent to `chcp 65001`; this persists for the
/// console session, as `chcp` does. Best-effort: harmlessly returns 0 when
/// stdout is not a console (redirected to a file/pipe).
#[cfg(windows)]
fn set_console_utf8() {
    const CP_UTF8: u32 = 65001;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleOutputCP(code_page_id: u32) -> i32;
        fn SetConsoleCP(code_page_id: u32) -> i32;
    }
    // SAFETY: each takes a code-page id and returns BOOL; no pointers and no
    // resource we must release.
    unsafe {
        let _ = SetConsoleOutputCP(CP_UTF8);
        let _ = SetConsoleCP(CP_UTF8);
    }
}

#[cfg(not(windows))]
#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        exit_with_error(&error);
    }
}

/// Whether this command resolves, lists, or writes installed model packs.
///
/// Only these need the store converted first. Keeping the list explicit avoids
/// paying a directory scan (and, on a first upgrade, a full verification pass)
/// in commands like `config` or the manifest-signing helpers that never look at
/// installed models. `serve` prepares its store via `ServerStartup` before
/// resolving its launch pack, just once for the CLI and server combined.
fn command_needs_cli_store_migration(command: &Command) -> bool {
    matches!(
        command,
        Command::List { .. }
            | Command::Recommend(_)
            | Command::Pull { .. }
            | Command::Rm { .. }
            | Command::Doctor
            | Command::Show { .. }
            | Command::ModelPack { .. }
            | Command::Transcribe { .. }
            | Command::Align(_)
            | Command::BenchSuite { .. }
            | Command::BenchReceipt { .. }
            | Command::Live { .. }
    )
}

/// Convert a pre-content-store model directory once, before any command reads
/// it.
///
/// The store has exactly one readable layout, so this is what makes an upgrading
/// user's packs visible at all. It is idempotent and costs a directory scan once
/// converted, so running it ahead of every command is cheaper than teaching each
/// command that touches models to remember.
///
/// Never fatal. A record that cannot be converted keeps its bytes on disk
/// untouched; the only consequence is that it is not listed, and staying silent
/// about that is what would make it look like data loss.
fn migrate_model_store_once() {
    let Ok(home) = openasr_home() else {
        return;
    };
    let report = match openasr_core::migrate_model_store_at_startup(&home) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("warning: could not convert the model store: {error}");
            return;
        }
    };
    if !report.migrated.is_empty() {
        eprintln!(
            "Converted {} model pack(s) to content-addressed storage.",
            report.migrated.len()
        );
    }
    if report.reclaimed_bytes > 0 {
        eprintln!(
            "Reclaimed {} bytes of superseded model copies.",
            report.reclaimed_bytes
        );
    }
    for failure in &report.failures {
        eprintln!(
            "warning: model store migration deferred for '{}': {}",
            failure.path.display(),
            failure.reason
        );
    }
}

async fn run() -> Result<()> {
    if let Some(result) = openasr_core::backend_distribution::maybe_run_local_check_child(
        native_segment_cli::configure_native_cpu_inference_threads,
    ) {
        return result.map_err(anyhow::Error::from_boxed);
    }
    let command = match Cli::parse().command {
        Command::Archive(options) => {
            return tokio::task::spawn_blocking(move || archive_cli::run(options))
                .await
                .context("archive worker task failed")?;
        }
        Command::Skill { topic } => {
            let guide = match topic {
                None => include_str!("../../../skills/openasr/references/first-transcription.md"),
                Some(SkillTopic::Memory) => include_str!("../../../skills/openasr-memory/SKILL.md"),
                Some(SkillTopic::MemoryExample) => concat!(
                    include_str!("../../../skills/openasr-memory/examples/README.md"),
                    "\n\n",
                    include_str!("../../../skills/openasr-memory/examples/markdown/2024-01-01.md")
                ),
                Some(SkillTopic::Workflows) => {
                    include_str!("../../../skills/openasr/references/workflows.md")
                }
                Some(SkillTopic::Devices) => {
                    include_str!("../../../skills/openasr/references/devices.md")
                }
                Some(SkillTopic::Http) => {
                    include_str!("../../../skills/openasr/references/http-api.md")
                }
            };
            let version = env!("CARGO_PKG_VERSION");
            println!(
                "[openasr:skill] CLI {version}\n\n{}\n[openasr:skill] end {version}",
                guide.trim_end()
            );
            return Ok(());
        }
        Command::MemoryPressureHelper {
            parent_pid,
            candidate_required_bytes,
            absolute_floor_bytes,
            proportional_floor_basis_points,
            timeout_seconds,
        } => {
            return memory_pressure_helper::run(memory_pressure_helper::PressureHelperOptions {
                parent_pid,
                candidate_required_bytes,
                absolute_floor_bytes,
                proportional_floor_basis_points,
                timeout_seconds,
            });
        }
        Command::ValidateOwnershipEvidence {
            artifact_dir,
            envelopes,
        } => {
            return ownership_evidence_cli::validate_bundle(&artifact_dir, &envelopes);
        }
        Command::SignQualificationManifest {
            manifest,
            out,
            manifest_url,
            key_id,
            print_public_key,
        } => {
            return sign_qualification_manifest_command(
                &manifest,
                &out,
                &manifest_url,
                &key_id,
                print_public_key,
            );
        }
        Command::VerifyQualificationManifest {
            manifest,
            signature,
            manifest_url,
        } => {
            return verify_qualification_manifest_command(&manifest, &signature, &manifest_url);
        }
        Command::QualifyBackend {
            manifest,
            signature,
            manifest_url,
            qualification_home,
        } => {
            return tokio::task::spawn_blocking(move || {
                qualification_cli::run_parent(
                    &manifest,
                    &signature,
                    &manifest_url,
                    &qualification_home,
                )
            })
            .await
            .context("qualification parent worker task failed")?;
        }
        Command::QualificationChild {
            manifest,
            signature,
            manifest_url,
            qualification_home,
            expected_manifest_sha256,
        } => {
            return tokio::task::spawn_blocking(move || {
                qualification_cli::run_child(
                    &manifest,
                    &signature,
                    &manifest_url,
                    &qualification_home,
                    &expected_manifest_sha256,
                )
            })
            .await
            .context("qualification child worker task failed")?;
        }
        Command::Backend {
            command,
            json,
            offline,
        } => {
            return tokio::task::spawn_blocking(move || {
                backend_plugin_cli::provider_command(command, json, offline)
            })
            .await
            .context("GPU backend worker task failed")?;
        }
        Command::BackendPlugin { command } => {
            if matches!(
                command,
                cli_args::BackendPluginCommand::DescribeProvider { .. }
                    | cli_args::BackendPluginCommand::PrepareProvider { .. }
            ) {
                migrate_model_store_once();
            }
            // Backend-pack installation uses the blocking catalog/download
            // client by design: the same implementation is shared with the
            // synchronous Desktop machine protocol and owns its short-lived
            // reqwest runtime. Dropping that client while this function is
            // inside Tokio's async worker panics (`Cannot drop a runtime in a
            // context where blocking is not allowed`) after a real install.
            // Keep the whole trust transaction on a blocking worker, just as
            // `pull` and native transcription do below. This also keeps live
            // plugin probing off Tokio's cooperative executor.
            return tokio::task::spawn_blocking(move || {
                backend_plugin_cli::backend_plugin_command(command)
            })
            .await
            .context("backend plugin worker task failed")?;
        }
        command => command,
    };
    let native_execution_services = Arc::new(
        NativeExecutionServices::for_local_process()
            .context("Could not initialize native execution services")?,
    );
    // Installed here, before anything else `openasr serve` does, so no
    // startup panic (config/catalog loading, backend resolution, model-pack
    // binding, a background task spawned during boot) escapes without a
    // `daemon.log` line. Scoped to `Serve` only: this hook's payoff is
    // specifically for the long-running server process operators diagnose
    // from `daemon.log`, not one-shot CLI commands that already print their
    // own error to the terminal that invoked them.
    if matches!(command, Command::Serve { .. }) {
        panic_hook::install();
    }
    if command_needs_cli_store_migration(&command) {
        migrate_model_store_once();
    }
    match command {
        Command::Archive(_) | Command::Skill { .. } => {
            unreachable!("handled before runtime initialization")
        }
        Command::List { json } => pull_cli::list_installed(json, &native_execution_services),
        Command::Recommend(options) => tokio::task::spawn_blocking(move || {
            recommend_cli::run(&native_execution_services, options)
        })
        .await
        .context("local recommendation worker task failed")?,
        Command::Search { query } => {
            tokio::task::spawn_blocking(move || search_models(query.as_deref()))
                .await
                .context("openasr search worker task failed")?
        }
        Command::Pull {
            reference,
            quant,
            size,
            catalog_url,
            source,
            accept_license,
            from,
        } => tokio::task::spawn_blocking(move || {
            pull_cli::pull(
                &native_execution_services,
                PullCommandOptions {
                    reference: &reference,
                    quant: quant.as_deref(),
                    size: size.as_deref(),
                    catalog_url: catalog_url.as_deref(),
                    source: source.as_deref(),
                    accept_license,
                    from: from.as_deref(),
                },
            )
        })
        .await
        .context("openasr pull worker task failed")?,
        Command::Rm { id } => pull_cli::remove_installed(&native_execution_services, &id),
        Command::Config { command } => config_command(command),
        Command::Doctor => doctor(),
        Command::Verify { path } => model_pack_cli::validate_model_pack_path_command(&path),
        Command::Show { target, json } => {
            tokio::task::spawn_blocking(move || show_model(&target, json))
                .await
                .context("openasr show worker task failed")?
        }
        Command::ModelPack { command } => model_pack_command(command),
        Command::Backend { .. } | Command::BackendPlugin { .. } => {
            unreachable!("handled before runtime initialization")
        }
        Command::MemoryPressureHelper { .. } => {
            unreachable!("handled before runtime initialization")
        }
        Command::ValidateOwnershipEvidence { .. } => {
            unreachable!("handled before runtime initialization")
        }
        Command::GgufCParserProbe { path } => {
            let output = openasr_core::render_gguf_c_parser_sandbox_child_output(&path)?;
            println!("{output}");
            Ok(())
        }
        Command::SignCatalogManifest {
            catalog,
            out,
            epoch,
            catalog_url,
            key_id,
            print_public_key,
        } => sign_catalog_manifest_command(
            &catalog,
            &out,
            epoch,
            catalog_url.as_deref(),
            &key_id,
            print_public_key,
        ),
        Command::CatalogFingerprint => catalog_fingerprint_command(),
        Command::SignQualificationManifest { .. }
        | Command::VerifyQualificationManifest { .. }
        | Command::QualifyBackend { .. }
        | Command::QualificationChild { .. } => {
            unreachable!("handled before runtime initialization")
        }
        Command::Transcribe {
            inputs,
            formats,
            model,
            backend,
            ffmpeg_bin,
            diarize,
            anonymous_diarize,
            speaker_segmenter,
            speakers,
            no_punctuate,
            word_timestamps,
            model_pack,
            adapter,
            output,
            continue_on_error,
            jobs,
            benchmark,
            yes,
            offline,
            longform,
            phrase_bias,
            language_task,
        } => tokio::task::spawn_blocking(move || {
            transcribe(
                &native_execution_services,
                TranscribeCommandOptions {
                    inputs: &inputs,
                    formats: &formats,
                    model: model.as_deref(),
                    backend_kind: backend,
                    runtime_paths: RuntimePathOverrides { ffmpeg_bin },
                    diarize,
                    anonymous_diarize,
                    speaker_segmenter,
                    speakers,
                    punctuate: !no_punctuate,
                    word_timestamps_mode: word_timestamps,
                    model_pack: model_pack.as_deref(),
                    adapter: adapter.as_deref(),
                    output: output.as_deref(),
                    continue_on_error,
                    jobs,
                    benchmark,
                    longform,
                    phrase_bias,
                    rumble: openasr_core::RumbleOptions {
                        digits: language_task.digits,
                        filler: language_task.filler,
                        verbatim: language_task.verbatim,
                    },
                    language: normalize_language_hint(language_task.language),
                    task: language_task.task,
                    consent: consent::PullConsent::resolve(yes, offline),
                },
            )
        })
        .await
        .context("openasr transcribe worker task failed")?,
        Command::Align(args) => tokio::task::spawn_blocking(move || {
            align_plain_transcript_command(
                &native_execution_services,
                AlignCommandOptions {
                    audio: &args.audio,
                    transcript: &args.transcript,
                    formats: &args.formats,
                    language: normalize_language_hint(args.language),
                    output: args.output.as_deref(),
                    backend_kind: args.backend,
                    runtime_paths: RuntimePathOverrides {
                        ffmpeg_bin: args.ffmpeg_bin,
                    },
                    execution_target: args.execution_target.as_deref(),
                    keep_word_timestamps: !args.no_word_timestamps,
                    consent: consent::PullConsent::resolve(args.yes, args.offline),
                },
            )
        })
        .await
        .context("openasr align worker task failed")?,
        Command::Apikey { command } => apikey_command(command),
        Command::BenchSuite {
            config,
            baseline,
            write_baseline,
            format,
            family,
            runs,
            ffmpeg_bin,
            run_single_entry,
        } => bench_suite_cli::bench_suite(
            &native_execution_services,
            BenchSuiteCommandOptions {
                config: &config,
                baseline: baseline.as_deref(),
                write_baseline: write_baseline.as_deref(),
                format,
                family: family.as_deref(),
                runs,
                run_single_entry: run_single_entry.as_deref(),
                runtime_paths: RuntimePathOverrides { ffmpeg_bin },
            },
        ),
        Command::BenchReceipt { command } => match command {
            BenchReceiptCommand::ShortAudio {
                model,
                audio,
                backend,
                device,
                model_pack,
                out,
                runs,
                warmup_runs,
                core_commit,
                scope,
                ffmpeg_bin,
                trace_out,
                logits_out,
            } => {
                let git_cwd = env::current_dir().ok();
                bench_receipt_cli::bench_receipt_short_audio(
                    &native_execution_services,
                    bench_receipt_cli::ShortAudioReceiptOptions {
                        model: model.as_deref(),
                        audio: &audio,
                        backend_kind: backend,
                        device: &device,
                        model_pack: model_pack.as_deref(),
                        out: &out,
                        runs,
                        warmup_runs,
                        core_commit: core_commit.as_deref(),
                        scope: &scope,
                        ffmpeg_bin,
                        git_cwd: git_cwd.as_deref(),
                        trace_out: trace_out.as_deref(),
                        logits_out: logits_out.as_deref(),
                        write_outputs: true,
                    },
                )
                .map(|_| ())
            }
            BenchReceiptCommand::ValidateQualification { receipt } => {
                bench_receipt_cli::validate_qualification_receipts(&receipt)
            }
            BenchReceiptCommand::QualifyFamily { args } => real_family_cli::run(
                &native_execution_services,
                args.model.as_deref(),
                &args.audio,
                &args.device,
                args.model_pack.as_deref(),
                &args.binding,
                &args.out_dir,
                args.core_commit.as_deref(),
                args.ffmpeg_bin,
            ),
        },
        Command::Live {
            source,
            list_devices,
            device,
            input_file,
            model,
            backend,
            model_pack,
            format,
            max_seconds,
            max_utterances,
            frame_duration_ms,
            speech_start_ms,
            speech_stop_ms,
            pre_roll_ms,
            max_utterance_ms,
            no_speech_timeout_ms,
            energy_threshold,
            partial_interval_ms,
            partial_window_ms,
            save,
            save_join_segments,
            save_suggest_title,
            obs_text_file,
            obs_max_lines,
            obs_clear_on_start,
            obs_clear_on_stop,
            markdown_note,
            markdown_append,
            markdown_title,
            markdown_suggest_title,
            ffmpeg_bin,
            yes,
            offline,
        } => {
            live::run_live(
                Arc::clone(&native_execution_services),
                live::LiveCommandOptions {
                    source,
                    list_devices,
                    device,
                    input_file,
                    model: model.as_deref(),
                    backend,
                    model_pack: model_pack.as_deref(),
                    output_format: format,
                    max_seconds,
                    max_utterances,
                    frame_duration_ms,
                    speech_start_ms,
                    speech_stop_ms,
                    pre_roll_ms,
                    max_utterance_ms,
                    no_speech_timeout_ms,
                    energy_threshold,
                    partial_interval_ms,
                    partial_window_ms,
                    save_path: save,
                    save_join_segments,
                    save_suggest_title,
                    obs_text_file,
                    obs_max_lines,
                    obs_clear_on_start,
                    obs_clear_on_stop,
                    markdown_note_path: markdown_note,
                    markdown_append,
                    markdown_title,
                    markdown_suggest_title,
                    runtime_paths: RuntimePathOverrides { ffmpeg_bin },
                    consent: consent::PullConsent::resolve(yes, offline),
                },
            )
            .await
        }
        Command::Serve {
            addr,
            tls_self_signed,
            tls_sans,
            pairing_admin_token_env,
            pairing_admin_token_file,
            model,
            backend,
            ffmpeg_bin,
            model_pack,
            no_model,
            max_native_sessions_per_model,
            parent_pid,
        } => {
            let parent_shutdown = parent_pid.and_then(parent_watchdog::spawn);
            serve(
                native_execution_services,
                addr,
                model.as_deref(),
                backend,
                RuntimePathOverrides { ffmpeg_bin },
                model_pack.as_deref(),
                no_model,
                max_native_sessions_per_model,
                ServeSecurityOptions {
                    tls_self_signed,
                    tls_sans,
                    pairing_admin_token_env,
                    pairing_admin_token_file,
                },
                parent_shutdown,
            )
            .await
        }
    }
}

fn search_models(query: Option<&str>) -> Result<()> {
    // The default listing uses a verified local/embedded catalog. Only an
    // explicit remote catalog override outside offline mode can fetch metadata.
    //
    // A catalog load failure degrades to the builtin registry rather than
    // failing the command (this is a read-only listing command, not `serve`,
    // which stays fail-closed) -- but the degrade must be VISIBLE. Silently
    // swallowing the error here is exactly what let a broken
    // `OPENASR_CATALOG_URL`/local-catalog signature (e.g. the desktop
    // bundled-catalog identity mismatch) hide behind a quietly-shrunk model
    // list instead of surfacing the real cause.
    let catalog = match openasr_home() {
        Ok(home) => match load_cli_model_catalog(&home) {
            Ok(catalog) => catalog,
            Err(error) => {
                eprintln!(
                    "warning: could not load model catalog, falling back to the builtin model registry: {error:#}"
                );
                None
            }
        },
        Err(error) => {
            eprintln!(
                "warning: could not resolve OPENASR_HOME, falling back to the builtin model registry: {error:#}"
            );
            None
        }
    };
    let cards = runtime_registry(catalog.as_ref()).context("Could not load model registry")?;
    let needle = query.map(|q| q.to_ascii_lowercase());
    print_model_table(cards.iter().filter(|card| {
        needle.as_deref().is_none_or(|needle| {
            format!("{} {} {}", card.id, card.family_name(), card.display_name)
                .to_ascii_lowercase()
                .contains(needle)
        })
    }));
    Ok(())
}

fn print_model_table<'a>(cards: impl IntoIterator<Item = &'a ModelCard>) {
    println!(
        "{:<30} {:<24} {:<10} {:<7} {:<14} {:<10} {:<10} {:<14} {:<28} DISPLAY NAME",
        "ID", "FAMILY", "TAG", "DEFAULT", "BACKEND", "FORMAT", "QUANT", "SIZE", "QUALITY"
    );
    for card in cards {
        let family = card.family_name();
        let tag = card.variant_tag().unwrap_or("-");
        let default = if card.is_default_variant() {
            "yes"
        } else {
            "-"
        };
        let format = card.variant_format().unwrap_or("-");
        let quant = card.variant_quantization().unwrap_or("-");
        println!(
            "{:<30} {:<24} {:<10} {:<7} {:<14} {:<10} {:<10} {:<14} {:<28} {}",
            card.id,
            family,
            tag,
            default,
            card.backend,
            format,
            quant,
            card.size,
            card.quality_profile,
            card.display_name
        );
    }
}

/// Shows details for a model id (its catalog card) or a local `.oasr` pack file.
/// A path ending in `.oasr` is probed via ggml; anything else is treated as a
/// model id and matched against the catalog.
fn show_model(target: &str, json: bool) -> Result<()> {
    let path = Path::new(target);
    if path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("oasr") {
        if json {
            bail!("--json expects a catalog model ID. To inspect a local pack, omit --json.");
        }
        return model_pack_cli::inspect_model_pack_path_command(path);
    }

    let home = openasr_home()?;
    let catalog = match load_cli_model_catalog(&home)? {
        Some(catalog) => catalog,
        None => openasr_core::load_embedded_signed_catalog(&home)?,
    };
    let cards = runtime_registry(Some(&catalog)).context("Could not load model registry")?;
    let card = cards
        .iter()
        .find(|card| card.id == target)
        .with_context(|| {
            format!("Unknown model ID '{target}'. Use `openasr search` to find a catalog ID.")
        })?;
    let model = catalog
        .models
        .iter()
        .find(|model| model.public && model.id == card.id);
    if json {
        let update_required_to = model.and_then(|model| match model.availability() {
            openasr_core::ModelAvailability::Available => None,
            openasr_core::ModelAvailability::RequiresUpdate {
                min_cli_version, ..
            } => Some(min_cli_version),
        });
        let requires_license_acceptance = model.map(|model| {
            openasr_core::model_install_license_decision(&model.license_class, false)
                == openasr_core::ModelInstallLicenseDecision::ExplicitAcceptanceRequired
        });
        let details = serde_json::json!({
            "id": card.id,
            "display_name": card.display_name,
            "languages": card.languages,
            "license": card.license,
            "license_url": model.map(|m| m.license_url.as_str()),
            "requires_license_acceptance": requires_license_acceptance,
            "update_required_to": update_required_to,
            "kind": model.map(|m| m.kind),
            "language_mode": model.and_then(|m| m.language_mode),
            "language_default": model.and_then(|m| m.language_default.as_deref()),
            "word_timestamp_source": model.and_then(|m| m.word_timestamp_source),
            "quants": model.map(|m| m.quants.iter().map(|q| serde_json::json!({
                "pull": q.pull, "size_bytes": q.size_bytes, "recommended": q.recommended,
            })).collect::<Vec<_>>()),
        });
        println!("{}", serde_json::to_string(&details)?);
    } else {
        print_model_table([card]);
        if let Some(model) = model {
            print_model_language_details(model);
        }
    }
    Ok(())
}

fn config_command(command: ConfigCommand) -> Result<()> {
    let home = openasr_home()?;
    if matches!(&command, ConfigCommand::RecoverDefault) {
        let outcome = openasr_core::default_selection::recover_corrupt_v2_detailed(&home)
            .context("Could not recover the corrupt V2 default selection")?;
        match outcome {
            openasr_core::default_selection::DefaultSelectionRecoveryOutcome::Committed {
                record,
                ..
            } => println!(
                "Recovered default selection to {:?} (generation {}).",
                record.status, record.selection_generation
            ),
            openasr_core::default_selection::DefaultSelectionRecoveryOutcome::ProjectionFailed {
                record,
                reason,
                ..
            } => {
                eprintln!(
                    "Warning: V2 default selection was recovered to {:?} (generation {}), but compatibility projection repair is pending: {reason}",
                    record.status, record.selection_generation
                );
                println!(
                    "Recovered default selection to {:?} (generation {}).",
                    record.status, record.selection_generation
                );
            }
        }
        return Ok(());
    }
    let mut config = load_config(&home)?;

    match command {
        ConfigCommand::List => print_config(&home, &config)?,
        ConfigCommand::Get { key } => {
            let key = ConfigKey::from_str(&key)?;
            let value = if key == ConfigKey::DefaultModel {
                openasr_core::default_selection::current_default_model(&home)?
            } else {
                config.get(key)
            };
            println!("{}", value.unwrap_or_else(|| UNSET_VALUE.to_string()));
        }
        ConfigCommand::Set { key, value } => {
            let key = ConfigKey::from_str(&key)?;
            reject_legacy_default_model_mutation(key)?;
            set_config_value(&mut config, key, value)?;
            save_config(&home, &config)?;
            println!("Set {}.", key.as_str());
        }
        ConfigCommand::Unset { key } => {
            let key = ConfigKey::from_str(&key)?;
            reject_legacy_default_model_mutation(key)?;
            config.unset(key);
            save_config(&home, &config)?;
            println!("Unset {}.", key.as_str());
        }
        ConfigCommand::RecoverDefault => unreachable!("handled before loading config"),
    }

    Ok(())
}

fn reject_legacy_default_model_mutation(key: ConfigKey) -> Result<()> {
    if key == ConfigKey::DefaultModel {
        bail!(
            "default_model is managed by the default-selection authority; use the daemon's /v1/models/default endpoint or the desktop default-model activation surface instead."
        );
    }
    Ok(())
}

fn set_config_value(config: &mut OpenAsrConfig, key: ConfigKey, value: String) -> Result<()> {
    if key == ConfigKey::DefaultModel {
        let home = openasr_home()?;
        let catalog = load_cli_model_catalog(&home)?;
        let cards = runtime_registry(catalog.as_ref()).context("Could not load model registry")?;
        config.set_with_catalog(key, value, &cards, catalog.as_ref())?;
    } else {
        config.set(key, value, &[])?;
    }
    Ok(())
}

fn sign_catalog_manifest_command(
    catalog: &Path,
    out: &Path,
    epoch: u64,
    catalog_url: Option<&str>,
    key_id: &str,
    print_public_key: bool,
) -> Result<()> {
    let signing_key_seed_hex =
        env::var(OPENASR_CATALOG_SIGNING_KEY_SEED_HEX).with_context(|| {
            format!(
                "{OPENASR_CATALOG_SIGNING_KEY_SEED_HEX} must be set to a 32-byte hex Ed25519 seed"
            )
        })?;

    if print_public_key {
        let public_key = derive_catalog_public_key_hex(&signing_key_seed_hex)
            .context("Could not derive catalog signature public key")?;
        println!("{public_key}");
        return Ok(());
    }

    let catalog_contents = fs::read_to_string(catalog)
        .with_context(|| format!("Could not read catalog JSON '{}'", catalog.display()))?;
    let source_label = catalog.display().to_string();
    let resolved_catalog_url = match catalog_url {
        Some(value) => value.to_string(),
        None => {
            parse_model_catalog(&catalog_contents, &source_label)
                .context("Could not parse catalog JSON before signing")?
                .catalog_url
        }
    };

    let manifest = render_catalog_signature_manifest(
        &catalog_contents,
        &resolved_catalog_url,
        epoch,
        key_id,
        &signing_key_seed_hex,
    )
    .context("Could not render catalog signature manifest")?;
    // The production trust root (`openasr-catalog-v1`) self-verifies against
    // only the production public key; any other key id -- e.g. the public
    // `openasr-catalog-local-dev-v1` dev key used to sign a local/preview
    // catalog for `--catalog-url file://...` -- self-verifies against the
    // wider local trust-root set instead, so this command stays usable for
    // both the real release signing flow and local dev catalog previews.
    let self_verify = if key_id == CATALOG_SIGNATURE_KEY_ID {
        verify_catalog_signature_manifest(&catalog_contents, &manifest, &resolved_catalog_url)
    } else {
        verify_local_catalog_signature_manifest(&catalog_contents, &manifest, &resolved_catalog_url)
    };
    self_verify.context(
        "Rendered catalog signature manifest did not verify against a known trust root for this key id",
    )?;

    if let Some(parent) = out.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("Could not create output directory '{}'", parent.display()))?;
    }
    atomic_write_text(out, &manifest).with_context(|| {
        format!(
            "Could not write catalog signature manifest '{}'",
            out.display()
        )
    })?;
    println!("Wrote catalog signature manifest: {}", out.display());
    Ok(())
}

fn sign_qualification_manifest_command(
    manifest: &Path,
    out: &Path,
    manifest_url: &str,
    key_id: &str,
    print_public_key: bool,
) -> Result<()> {
    let signing_key_seed_hex =
        env::var(OPENASR_CATALOG_SIGNING_KEY_SEED_HEX).with_context(|| {
            format!(
                "{OPENASR_CATALOG_SIGNING_KEY_SEED_HEX} must be set to a 32-byte hex Ed25519 seed"
            )
        })?;
    if print_public_key {
        let public_key = derive_catalog_public_key_hex(&signing_key_seed_hex)
            .context("Could not derive qualification-manifest signature public key")?;
        println!("{public_key}");
        return Ok(());
    }

    let manifest_contents = fs::read_to_string(manifest).with_context(|| {
        format!(
            "Could not read qualification-manifest JSON '{}'",
            manifest.display()
        )
    })?;
    let signature = render_validated_qualification_manifest_signature(
        &manifest_contents,
        manifest_url,
        key_id,
        &signing_key_seed_hex,
    )
    .context("Could not render qualification-manifest signature")?;

    if let Some(parent) = out.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("Could not create output directory '{}'", parent.display()))?;
    }
    atomic_write_text(out, &signature).with_context(|| {
        format!(
            "Could not write qualification-manifest signature '{}'",
            out.display()
        )
    })?;
    println!("Wrote qualification-manifest signature: {}", out.display());
    Ok(())
}

fn verify_qualification_manifest_command(
    manifest: &Path,
    signature: &Path,
    manifest_url: &str,
) -> Result<()> {
    let manifest_contents = fs::read(manifest).with_context(|| {
        format!(
            "Could not read qualification-manifest JSON '{}'",
            manifest.display()
        )
    })?;
    let signature_contents = fs::read(signature).with_context(|| {
        format!(
            "Could not read qualification-manifest signature '{}'",
            signature.display()
        )
    })?;
    let verified = verify_and_parse_qualification_manifest(
        &manifest_contents,
        &signature_contents,
        manifest_url,
    )
    .context("qualification manifest did not verify against the production trust root")?;
    let body = verified.manifest();
    println!(
        "{}",
        serde_json::json!({
            "verified": true,
            "manifest_url": manifest_url,
            "manifest_sha256": verified.manifest_sha256(),
            "key_id": verified.signature_key_id(),
            "release_subject": body.release_subject,
            "provider": body.provider_target.provider.as_str(),
            "artifact_target": body.provider_target.target,
            "host_abi_fingerprint": body.host_abi.fingerprint,
            "binary_sha256": body.artifacts.binary.sha256,
            "binary_bundle_sha256": body.artifacts.binary.bundle.sha256,
            "plugin_sha256": body.artifacts.plugin.as_ref().map(|artifact| artifact.sha256.as_str()),
            "vendor_sha256": body.artifacts.vendor.iter().map(|artifact| artifact.sha256.as_str()).collect::<Vec<_>>(),
            "attestation_sha256": body.attestation.bundle.sha256,
            "source_digest": body.attestation.source_digest,
        })
    );
    Ok(())
}

/// Prints the embedded bundled catalog's signature-verified fingerprint as a
/// single machine-readable JSON line: `{"catalog_epoch":"...","catalog_sha256":"..."}`.
/// No network access, no filesystem writes -- packaging tooling shells out to
/// this to confirm a prebuilt sidecar binary's embedded catalog matches the
/// catalog resource copied alongside it before a bundle ships.
fn catalog_fingerprint_command() -> Result<()> {
    let (catalog_sha256, catalog_epoch) =
        embedded_catalog_fingerprint().context("Could not verify embedded bundled catalog")?;
    println!(
        "{}",
        serde_json::json!({
            "catalog_epoch": catalog_epoch.to_string(),
            "catalog_sha256": catalog_sha256,
        })
    );
    Ok(())
}

fn print_config(home: &Path, config: &OpenAsrConfig) -> Result<()> {
    let current_default = openasr_core::default_selection::current_default_model(home)?;
    for key in [
        ConfigKey::DefaultModel,
        ConfigKey::DefaultBackend,
        ConfigKey::MediaFfmpegBin,
        ConfigKey::DownloadSource,
    ] {
        let value = if key == ConfigKey::DefaultModel {
            current_default.clone()
        } else {
            config.get(key)
        };
        println!(
            "{}={}",
            key.as_str(),
            value.unwrap_or_else(|| UNSET_VALUE.to_string())
        );
    }
    Ok(())
}

fn doctor() -> Result<()> {
    let home = openasr_home()?;
    let config_file = config_path(&home);
    let config = load_config(&home)?;
    let catalog = load_cli_model_catalog(&home)?;
    let cards = runtime_registry(catalog.as_ref()).context("Could not load model registry")?;
    let current_default = openasr_core::default_selection::current_default_model(&home)?;
    let default_model = current_default.as_deref().unwrap_or(DEFAULT_MODEL_ID);
    let default_backend = config
        .default_backend
        .as_deref()
        .unwrap_or(DEFAULT_BACKEND_ID);

    println!("OpenASR doctor");
    println!();
    println!("OpenASR home: {}", home.display());
    println!("Config file: {}", config_file.display());
    println!("Models directory: {}", models_dir(&home, &config).display());
    match openasr_core::read_catalog_degraded_status(&home) {
        Some(status) => println!(
            "Model registry: degraded, serving the {} catalog ({} models) -- {}",
            status.tier,
            cards.len(),
            status.reason
        ),
        None => println!("Model registry: ok ({} models)", cards.len()),
    }
    println!(
        "Default model: {} ({})",
        default_model,
        if resolve_runtime_model_ref(&cards, catalog.as_ref(), default_model).is_ok() {
            "ok"
        } else {
            "unknown"
        }
    );
    print_quant_preference_doctor(&home, default_model, catalog.as_ref());
    println!(
        "Default backend: {} ({})",
        default_backend,
        if default_backend.parse::<BackendKind>().is_ok() {
            "ok"
        } else if is_retired_backend_id(default_backend) {
            "legacy"
        } else {
            "unknown"
        }
    );
    println!();
    println!("Backends:");
    println!("- mock: ok");
    print_native_doctor();
    println!();
    println!("Runtimes:");
    print_runtime_doctor();
    println!();
    println!("Audio tools:");
    print_ffmpeg_doctor(&config);
    print_optional_audio_tool("ffprobe");
    Ok(())
}
/// Reports the persisted quant preference and the pack the launch resolver
/// would pick for it — the same ladder the desktop launcher and the server's
/// GET /default use, so doctor output matches what actually runs.
fn print_quant_preference_doctor(
    home: &std::path::Path,
    default_model: &str,
    catalog: Option<&openasr_core::ModelCatalog>,
) {
    let Ok(document) = openasr_core::load_config_document(home) else {
        return;
    };
    let preference = &document.preferences.quant_preference;
    let preference_label = match preference {
        openasr_core::QuantPreference::Auto => "auto".to_string(),
        openasr_core::QuantPreference::Pinned { quant } => format!("pinned ({quant})"),
    };
    let packs = openasr_core::list_installed_packs(home).unwrap_or_default();
    let effective = openasr_core::resolve_launch_pack(
        &packs,
        &openasr_core::LaunchPackRequest {
            model_ref: default_model,
            preference,
            catalog,
            host_profile: openasr_core::host_quant_recommendation_profile(),
        },
    );
    match effective {
        Ok(selection) => println!(
            "Quant preference: {preference_label} (effective: {})",
            selection.runtime_model_id
        ),
        Err(_) => println!("Quant preference: {preference_label} (no installed pack)"),
    }
}

fn apikey_command(command: ApiKeyCommand) -> Result<()> {
    match command {
        ApiKeyCommand::Create { name } => apikey_create(name),
        ApiKeyCommand::List => apikey_list(),
        ApiKeyCommand::Revoke { id } => apikey_revoke(&id),
    }
}

fn api_key_store_path() -> Result<PathBuf> {
    openasr_core::apikeys::api_key_store_path()
        .context("Could not determine the OpenASR home directory for the API key store.")
}

fn apikey_create(name: Option<String>) -> Result<()> {
    let path = api_key_store_path()?;
    let mut store = openasr_core::apikeys::ApiKeyStore::load(&path)
        .map_err(|reason| anyhow!("Could not read API key store: {reason}."))?;
    let (token, record) = store
        .create(name)
        .map_err(|reason| anyhow!("Could not create API key: {reason}."))?;
    store
        .save(&path)
        .map_err(|reason| anyhow!("Could not save API key store: {reason}."))?;
    println!(
        "Created API key {} ({}).\nThis is the ONLY time the full key is shown -- store it now:\n\n  {token}\n\nOnce any key exists, `openasr serve` requires it (Authorization: Bearer <key>) even on 127.0.0.1. Run `openasr apikey revoke {}` to remove it.",
        record.id,
        record.name.as_deref().unwrap_or("unnamed"),
        record.id
    );
    Ok(())
}

fn apikey_list() -> Result<()> {
    let path = api_key_store_path()?;
    let store = openasr_core::apikeys::ApiKeyStore::load(&path)
        .map_err(|reason| anyhow!("Could not read API key store: {reason}."))?;
    if store.keys.is_empty() {
        println!(
            "No API keys configured; `openasr serve` trusts every loopback (127.0.0.1) caller. Run `openasr apikey create` to require one."
        );
        return Ok(());
    }
    println!("{:<22} {:<20} {:<26} PREVIEW", "ID", "NAME", "CREATED AT");
    for key in &store.keys {
        println!(
            "{:<22} {:<20} {:<26} {}",
            key.id,
            key.name.as_deref().unwrap_or("-"),
            key.created_at,
            key.token_preview
        );
    }
    Ok(())
}

fn apikey_revoke(id: &str) -> Result<()> {
    let path = api_key_store_path()?;
    let mut store = openasr_core::apikeys::ApiKeyStore::load(&path)
        .map_err(|reason| anyhow!("Could not read API key store: {reason}."))?;
    if !store.revoke(id) {
        bail!("No API key with id '{id}'. Run `openasr apikey list` to see current keys.");
    }
    store
        .save(&path)
        .map_err(|reason| anyhow!("Could not save API key store: {reason}."))?;
    if store.keys.is_empty() {
        println!(
            "Revoked API key {id}. No keys remain; `openasr serve` now trusts every loopback caller again."
        );
    } else {
        println!("Revoked API key {id}.");
    }
    Ok(())
}

/// Treats `--language auto` (or an empty value) as "no hint" so the model
/// auto-detects, matching the documented omit-for-default behavior.
fn normalize_language_hint(language: Option<String>) -> Option<String> {
    language.filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
}

/// A catalog for the CLI's advertised-language surfaces (`openasr show` and the
/// `transcribe --language` pre-check), resolved WITHOUT any network fetch: an
/// explicit `OPENASR_CATALOG_URL` / local `model-registry/catalog.json` override
/// if present (so a dev tree sees staged models too), else the signed catalog
/// snapshot embedded in the binary. Returns `None` only when even the embedded
/// snapshot can't be read/verified, in which case callers fall back to core's
/// fail-closed executor seam. Language validation must never add a download.
fn offline_language_catalog(home: &Path) -> Option<openasr_core::ModelCatalog> {
    if let Ok(Some(catalog)) = load_cli_model_catalog_for_run(home, true) {
        return Some(catalog);
    }
    openasr_core::load_embedded_signed_catalog(home).ok()
}

/// Check known language policies before asking to download a model.
fn validate_requested_language(
    catalog: &openasr_core::ModelCatalog,
    model_ref: &str,
    language: &str,
) -> Result<()> {
    let Some(model) = catalog.resolve_public_model(model_ref) else {
        return Ok(());
    };
    if model.accepts_language_hint(language) != Some(false) {
        return Ok(());
    }
    if matches!(
        model.language_mode,
        Some(
            openasr_core::CatalogLanguageMode::DetectImplicit
                | openasr_core::CatalogLanguageMode::FixedMultilingual
        )
    ) {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            format!("Model '{}' selects the language automatically. Omit --language or choose a model that accepts a language hint.", model.id),
        ).into());
    }
    Err(consent::CliExit::new(
        consent::ExitCode::InputError,
        format!(
            "Model '{}' does not support --language '{}'.\nSupported languages: {}",
            model.id,
            language,
            model.languages.join(", ")
        ),
    )
    .into())
}

/// Human-readable gloss for a catalog `language_mode`, for `openasr show`.
fn language_mode_label(mode: Option<openasr_core::CatalogLanguageMode>) -> &'static str {
    use openasr_core::CatalogLanguageMode::{
        DetectAndSpecify, DetectImplicit, FixedMonolingual, FixedMultilingual, SpecifyOnly,
    };
    match mode {
        Some(DetectAndSpecify) => "detect_and_specify (auto-detect, or set --language)",
        Some(DetectImplicit) => "detect_implicit (self-detects; --language is rejected)",
        Some(SpecifyOnly) => "specify_only (set --language; the default is used when unset)",
        Some(FixedMonolingual) => "fixed_monolingual (one fixed language)",
        Some(FixedMultilingual) => "fixed_multilingual (built-in set; --language is rejected)",
        // A future language_mode value this build does not recognize:
        // descriptive-only, so degrade to the same label as "unspecified"
        // rather than erroring.
        Some(openasr_core::CatalogLanguageMode::Unknown) | None => "unspecified",
    }
}

fn print_model_language_details(model: &openasr_core::CatalogModel) {
    println!();
    println!("Languages for {}:", model.id);
    println!("- codes: {}", model.languages.join(", "));
    println!("- mode: {}", language_mode_label(model.language_mode));
    println!(
        "- default: {}",
        model.language_default.as_deref().unwrap_or("(none)")
    );
}

/// `transcribe -` reads a WAV stream from stdin into a temp file used as the sole
/// input (audio prep is extension-based, so stdin is treated as WAV). Returns the
/// temp file to keep alive for the run; `-` must be the only input.
pub(crate) fn maybe_read_stdin_to_temp(input: &Path) -> Result<Option<tempfile::NamedTempFile>> {
    if input != Path::new("-") {
        return Ok(None);
    }
    let mut temp = tempfile::Builder::new()
        .prefix("openasr-stdin-")
        .suffix(".wav")
        .tempfile()
        .context("Could not create a temporary file for stdin audio")?;
    std::io::copy(&mut std::io::stdin().lock(), temp.as_file_mut()).context(
        consent::CliExit::new(
            consent::ExitCode::InputError,
            "Could not spool audio from stdin",
        ),
    )?;
    Ok(Some(temp))
}

fn recording_requirements(
    diarize: bool,
    mode: Option<WordTimestampsMode>,
    subtitles: bool,
    preferences: &openasr_core::config::Preferences,
) -> openasr_core::RecordingRequirements {
    openasr_core::RecordingRequirements {
        diarize,
        embedder: preferences.voice_id_embedder,
        segmenter: preferences.voice_id_segmenter,
        alignment: subtitles || matches!(mode, Some(WordTimestampsMode::Aligned)),
    }
}

fn transcribe(
    native_execution_services: &Arc<NativeExecutionServices>,
    options: TranscribeCommandOptions<'_>,
) -> Result<()> {
    let home = openasr_home()?;
    let mut document = openasr_core::load_config_document(&home)?;
    let separate = options.diarize || options.anonymous_diarize;
    if let Some(preference) = options.speaker_segmenter {
        if !separate {
            return Err(consent::CliExit::new(
                consent::ExitCode::InputError,
                "--speaker-segmenter requires --diarize or --anonymous-diarize".to_owned(),
            )
            .into());
        }
        document.preferences.voice_id_segmenter = preference;
    }
    if options.speakers.is_some()
        && document.preferences.voice_id_segmenter
            == openasr_core::config::VoiceIdSegmenterPreference::Nemotron
    {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "Nemotron detects up to eight speakers automatically. Remove --speakers.".to_owned(),
        )
        .into());
    }
    let config = document.config;
    // `--benchmark` measures plain transcription timing; run_benchmark does not
    // thread the request-shaping flags, so reject them rather than silently
    // ignoring them (fail-closed). Checked before any pack install or network.
    if options.benchmark
        && (separate
            || options.word_timestamps_mode.is_some()
            || options.adapter.is_some()
            || options.rumble != openasr_core::RumbleOptions::default()
            || options.language.is_some()
            || options.task.is_some()
            || !options.phrase_bias.hotwords.is_empty())
    {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "--benchmark measures plain transcription timing; remove --diarize, --anonymous-diarize, --word-timestamps, --adapter, --hotword, --digits, --filler, --verbatim, --language, and --task.".to_string(),
        )
        .into());
    }
    let backend = resolve_backend(options.backend_kind, &config)?;
    // An explicit default is a user choice, even if its pack was removed.
    // Auto selection is local to this invocation and never changes config.
    let mut local_source = None;
    let automatic = if backend == BackendKind::Native
        && options.model.is_none()
        && options.model_pack.is_none()
        && options.adapter.is_none()
        && options.task != Some(openasr_core::TranscriptionTask::Translate)
        && options.phrase_bias.hotwords.is_empty()
        && openasr_core::default_selection::current_default_model(&home)?.is_none()
    {
        let installed = openasr_core::list_installed_packs(&home)?;
        if installed.is_empty() && options.language.is_none() {
            None
        } else {
            let catalog =
                native_catalog_or_embedded(load_cli_model_catalog_for_run(&home, true)?, &home)?;
            let selected = catalog.automatic_transcription_reference(
                &installed,
                options.language.as_deref(),
                openasr_core::host_quant_recommendation_profile(),
            );
            if let (None, Some(language)) = (selected, options.language.as_deref()) {
                return Err(consent::CliExit::new(consent::ExitCode::InputError,
                    format!("No compatible model accepts --language '{language}'. Check the language code or omit --language.")).into());
            }
            local_source = automatic_installed_source(&catalog, &installed, selected)?;
            selected.map(str::to_owned)
        }
    } else {
        None
    };
    let model = options.model.or(automatic.as_deref());
    // Automatic selection already checked this policy on the same snapshot.
    if let Some(language) = options.language.as_deref()
        && automatic.is_none()
        && options.model_pack.is_none()
        && let Some(catalog) = offline_language_catalog(&home)
    {
        let model_ref = selected_model_ref(model, &home)?;
        validate_requested_language(&catalog, &model_ref, language)?;
    }

    let (mut files, skipped, per_file_output) = expand_transcribe_inputs(options.inputs)?;
    if files.is_empty() {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "No audio inputs found.".to_string(),
        )
        .into());
    }

    if options.jobs.is_some() && !per_file_output {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "--jobs requires multiple inputs or an input directory.".to_string(),
        )
        .into());
    }
    if options.benchmark && per_file_output {
        return Err(consent::CliExit::new(
            consent::ExitCode::InputError,
            "--benchmark takes exactly one input file.".to_string(),
        )
        .into());
    }
    let phrase_bias = phrase_bias_options_from_cli(&options.phrase_bias)?;
    let batch_output = if per_file_output {
        if options.word_timestamps_mode.is_some()
            || options.adapter.is_some()
            || phrase_bias.is_some()
        {
            return Err(consent::CliExit::new(
                consent::ExitCode::InputError,
                "--word-timestamps, --adapter, and --hotword apply to a single input only."
                    .to_string(),
            )
            .into());
        }
        let output_dir = options.output.ok_or_else(|| {
            consent::CliExit::new(
                consent::ExitCode::InputError,
                "Multiple inputs (or a directory) require --output <dir>.".to_string(),
            )
        })?;
        Some((
            output_dir,
            check_batch_destinations(&files, options.formats, output_dir)?,
        ))
    } else {
        None
    };

    let needs_subtitle_export = !options.benchmark
        && options
            .formats
            .iter()
            .any(|format| matches!(format, ResponseFormat::Srt | ResponseFormat::Vtt));
    let json = options
        .formats
        .iter()
        .any(|format| matches!(format, ResponseFormat::Json | ResponseFormat::VerboseJson));
    let requirements = recording_requirements(
        separate,
        options.word_timestamps_mode,
        needs_subtitle_export,
        &document.preferences,
    );
    // CLI-only consent-pull: native (the default) without an explicit
    // --model-pack ensures the resolved model is installed, pulling it with a
    // visible confirmation when it is missing. The server never does this.
    let prepared_run = if let Some(source) = local_source {
        backend_run_with_source(backend, source, &options.runtime_paths, &config)
    } else {
        if backend == BackendKind::Native && options.model_pack.is_none() {
            pull_cli::ensure_asr_model_installed(
                native_execution_services,
                model,
                &config,
                &options.consent,
                requirements,
                options.anonymous_diarize,
                json,
            )?;
        }
        prepare_backend_run(
            if options.benchmark {
                "benchmark"
            } else {
                "transcription"
            },
            model,
            options.backend_kind,
            &options.runtime_paths,
            options.model_pack,
            &config,
            options.consent.offline,
        )?
    };
    pull_cli::ensure_recording_packs(
        native_execution_services,
        prepared_run.backend_kind,
        prepared_run.model_source.model_pack_path.as_deref(),
        requirements,
        options.anonymous_diarize,
        &options.consent,
        json,
    )?;
    ensure_word_timestamps_alignment_supported(
        prepared_run.backend_kind,
        options.word_timestamps_mode,
    )?;

    // stdin: `transcribe -` reads a WAV stream from stdin into a temp file used
    // as the single input. Kept alive until the end of the run.
    let stdin_temp = maybe_read_stdin_to_temp(&files[0])?;
    if let Some(temp) = &stdin_temp {
        files[0] = temp.path().to_path_buf();
    }
    if options.benchmark {
        return run_benchmark(
            native_execution_services,
            &prepared_run,
            &files[0],
            options
                .formats
                .first()
                .copied()
                .unwrap_or(ResponseFormat::Text),
            options.output,
            &options.longform,
        );
    }

    ensure_phrase_bias_supported(
        prepared_run.backend_kind,
        prepared_run.model_source.model_pack_path.as_deref(),
        phrase_bias.as_ref(),
    )?;

    if let Some((path, checked)) = batch_output {
        let output_dir = match checked {
            Some(directory) => directory,
            None => {
                ensure_batch_output_dir(path)?;
                check_batch_destinations(&files, options.formats, path)?
                    .context("Batch output directory disappeared")?
            }
        };
        return transcribe_many(
            native_execution_services,
            &prepared_run,
            &files,
            &output_dir,
            skipped,
            &options,
            &document.preferences,
        );
    }

    // Single input: print to stdout or write one --output file.
    let file = files[0].as_path();
    let prepared = openasr_core::prepare_audio_input(
        file,
        &audio_preparation_options(
            prepared_run.backend_kind,
            prepared_run.ffmpeg_bin.clone(),
            prepared_run.ffmpeg_bin_explicit,
        ),
    )
    .map_err(|error| consent::CliExit::new(consent::ExitCode::InputError, error.to_string()))?;
    print_audio_input_notes(prepared.original());
    print_audio_preparation_notes(&prepared);

    let preference = recommend_cli::file_plan(
        native_execution_services,
        &prepared_run,
        &options,
        1,
        prepared.duration_seconds(),
    )
    .and_then(|plan| plan.for_files(1));
    let request = TranscriptionRequest::new(prepared.path(), prepared_run.model_source.model_id)
        .with_file_preference(preference)
        .with_source(openasr_core::RequestSource::CliTranscribe)
        .with_source_audio_format(
            prepared.original().sample_rate_hz,
            prepared.original().channels,
        )
        .with_source_container(prepared.original().extension.clone())
        .with_model_pack_path(prepared_run.model_source.model_pack_path)
        // OADP Phase 0: the adapter rides the request options into the native
        // executor (the OPENASR_ADAPTER env var stays a server-side surface;
        // mutating the process env here would race the tokio workers). The
        // mock backend rejects adapters instead of silently ignoring them.
        .with_adapter_path(options.adapter.map(Path::to_path_buf))
        .with_rumble(options.rumble)
        .with_language(options.language.clone())
        .with_task(options.task)
        .with_display_file_name(
            file.file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string),
        )
        .with_longform(if prepared_run.backend_kind == BackendKind::Native {
            native_longform_options_override_from_cli(&options.longform)?
        } else {
            None
        })
        .with_phrase_bias(phrase_bias)
        .with_voice_id(options.diarize)
        .with_anonymous_diarize(options.anonymous_diarize)
        .with_voice_id_embedder(document.preferences.voice_id_embedder)
        .with_voice_id_segmenter(document.preferences.voice_id_segmenter)
        .with_diarize_speakers(options.speakers)
        .with_punctuation(options.punctuate)
        .with_word_timestamps(options.word_timestamps_mode.is_some())
        .with_word_timestamps_refine(matches!(
            options.word_timestamps_mode,
            Some(WordTimestampsMode::Aligned)
        ))
        .with_needs_subtitle_export(
            options
                .formats
                .iter()
                .any(|format| matches!(format, ResponseFormat::Srt | ResponseFormat::Vtt)),
        )
        .with_prepared_samples(prepared.shared_samples());
    let activity = if options.diarize && prepared_run.backend_kind == BackendKind::Native {
        progress::speaker_activity()
    } else {
        None
    };
    let transcription = transcribe_with_backend(
        native_execution_services,
        prepared_run.backend_kind,
        request,
    );
    if let Some(activity) = activity {
        activity.finish_and_clear();
    }
    let transcription = transcription.context(consent::CliExit::new(
        consent::ExitCode::RuntimeFailed,
        "Transcription failed",
    ))?;
    write_rendered_formats(
        &transcription,
        options.formats,
        file,
        TranscriptOutput::Single(options.output),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_records_keep_exit_codes_and_ignore_message_text() {
        let full = anyhow::Error::new(openasr_core::PullError::InsufficientSpace {
            path: "private".into(),
            needed_bytes: 15,
            available_bytes: 7,
        })
        .context(consent::CliExit::new(
            consent::ExitCode::DownloadFailed,
            "download failed",
        ));
        assert_eq!(
            full.downcast_ref::<consent::CliExit>().unwrap().code as i32,
            5
        );
        assert_eq!(
            recovery_record(&full),
            Some(serde_json::json!({
                "status":"disk_full","needed_bytes":15,"available_bytes":7
            }))
        );
        let device = anyhow::Error::new(openasr_core::BackendError::ExecutionDeviceInitFailed {
            detail: "failed".into(),
        })
        .context("transcription");
        assert_eq!(
            recovery_record(&device).unwrap()["status"],
            "backend_unavailable"
        );
        let accelerated = openasr_core::BackendError::from_execution_route_error(
            openasr_core::ExecutionRouteError::AcceleratedUnavailable,
        );
        assert!(accelerated.is_device_unavailable());
        let refused = openasr_core::BackendError::NativeFailClosed {
            reason: "invalid signature".into(),
        };
        assert!(recovery_record(&refused.into()).is_none());
        let io = anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::StorageFull)).context(
            consent::CliExit::new(consent::ExitCode::InputError, "stdin"),
        );
        assert_eq!(recovery_record(&io).unwrap()["status"], "disk_full");
        assert!(recovery_record(&anyhow!("disk_full: invalid signature")).is_none());
    }

    /// Clap's debug `Command::debug_assert` walks the full subcommand tree on
    /// the calling thread. After WeSpeaker landed in `openasr-core`, several
    /// Linux CI parse tests overflowed the default stack (`SIGABRT`). Parse on
    /// a dedicated 16 MiB stack so the command tree stays testable.
    fn parse_cli<I, T>(args: I) -> Result<Cli, clap::error::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let args: Vec<std::ffi::OsString> = args.into_iter().map(Into::into).collect();
        std::thread::Builder::new()
            .name("openasr-cli-parse".into())
            .stack_size(16 * 1024 * 1024)
            .spawn(move || Cli::try_parse_from(args))
            .expect("spawn cli parse thread")
            .join()
            .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
    }

    #[test]
    fn nemotron_selection_is_explicit_and_anonymous_mode_excludes_voice_id() {
        let args = [
            "openasr",
            "transcribe",
            "input.wav",
            "--anonymous-diarize",
            "--speaker-segmenter",
            "nemotron-3-diarization",
        ];
        assert!(matches!(
            parse_cli(args).unwrap().command,
            Command::Transcribe {
                diarize: false,
                anonymous_diarize: true,
                speaker_segmenter: Some(openasr_core::config::VoiceIdSegmenterPreference::Nemotron),
                ..
            }
        ));
        assert!(parse_cli(args.into_iter().chain(["--diarize"])).is_err());
    }

    #[test]
    fn provider_preparation_accepts_an_exact_plan_without_breaking_existing_clients() {
        for plan in [None, Some("c".repeat(64))] {
            let mut args = vec![
                "openasr",
                "__openasr-backend-plugin",
                "prepare-provider",
                "cuda",
            ];
            if let Some(id) = &plan {
                args.extend(["--plan-id", id.as_str()]);
            }
            let Command::BackendPlugin {
                command:
                    BackendPluginCommand::PrepareProvider {
                        provider, plan_id, ..
                    },
            } = parse_cli(args).unwrap().command
            else {
                panic!("expected prepare-provider");
            };
            assert_eq!(provider, "cuda");
            assert_eq!(plan_id, plan);
        }
    }

    #[test]
    fn host_startup_does_not_request_driver_discovery() {
        for recommend in [false, true] {
            let mut args = vec!["openasr", "__openasr-backend-plugin", "status"];
            if recommend {
                args.push("--recommend");
            }
            let cli = parse_cli(args).unwrap();
            assert!(matches!(cli.command, Command::BackendPlugin {
                    command: BackendPluginCommand::Status { recommend: value }
                } if value == recommend));
        }
    }

    #[test]
    fn local_provider_import_accepts_every_optional_gpu_provider() {
        for requested in ["cuda", "hip", "vulkan"] {
            let cli = parse_cli([
                "openasr",
                "__openasr-backend-plugin",
                "import",
                requested,
                "candidate.zip",
            ])
            .expect("provider must reach the core import policy");
            assert!(matches!(cli.command, Command::BackendPlugin {
                command: BackendPluginCommand::Import { provider, .. }
            } if provider == requested));
        }
        assert!(
            parse_cli([
                "openasr",
                "__openasr-backend-plugin",
                "import",
                "cpu",
                "candidate.zip"
            ])
            .is_err()
        );
    }

    fn test_card(id: &str) -> ModelCard {
        ModelCard {
            id: id.to_string(),
            family: None,
            default_variant: None,
            variant: None,
            display_name: id.to_string(),
            backend: "mock".to_string(),
            task: "transcription".to_string(),
            languages: vec!["en".to_string()],
            size: "tiny".to_string(),
            recommended_hardware: "CPU".to_string(),
            license: "MIT".to_string(),
            features: vec!["transcription".to_string()],
            quality_profile: "fastest".to_string(),
            source: "OpenAI Whisper".to_string(),
        }
    }

    #[test]
    fn parses_supported_backend_values() {
        assert_eq!(parse_backend_kind("mock"), Ok(BackendKind::Mock));
        assert_eq!(parse_backend_kind("native"), Ok(BackendKind::Native));
        assert!(parse_backend_kind("sensevoice-onnx").is_err());
        assert!(parse_backend_kind("whisper.cpp").is_err());
    }

    #[test]
    fn parses_bench_receipt_warmup_and_trace_options() {
        let cli = parse_cli([
            "openasr",
            "bench-receipt",
            "short-audio",
            "--audio",
            "fixture.wav",
            "--backend",
            "native",
            "--out",
            "receipt.json",
            "--trace-out",
            "trace.jsonl",
            "--warmup-runs",
            "1",
            "--runs",
            "1",
        ])
        .expect("bench receipt options parse");
        let Command::BenchReceipt {
            command:
                BenchReceiptCommand::ShortAudio {
                    runs,
                    warmup_runs,
                    trace_out,
                    logits_out,
                    ..
                },
        } = cli.command
        else {
            panic!("expected bench receipt short-audio command");
        };
        assert_eq!(warmup_runs, 1);
        assert_eq!(runs, 1);
        assert_eq!(
            trace_out.as_deref(),
            Some(std::path::Path::new("trace.jsonl"))
        );
        assert!(logits_out.is_none());
    }

    #[test]
    fn parses_bench_receipt_qualification_validator_inputs() {
        let cli = parse_cli([
            "openasr",
            "bench-receipt",
            "validate-qualification",
            "--receipt",
            "cold.json",
            "--receipt",
            "reuse.json",
        ])
        .expect("qualification receipt options parse");
        let Command::BenchReceipt {
            command: BenchReceiptCommand::ValidateQualification { receipt },
        } = cli.command
        else {
            panic!("expected bench receipt qualification validator command");
        };
        assert_eq!(
            receipt,
            vec![
                std::path::PathBuf::from("cold.json"),
                std::path::PathBuf::from("reuse.json")
            ]
        );
    }

    #[test]
    fn rejects_unknown_backend_value() {
        let error = parse_backend_kind("not-a-backend").unwrap_err();
        assert!(error.contains("Unsupported backend 'not-a-backend'"));
    }

    #[test]
    fn resolves_default_transcribe_model_from_config() {
        let cards = vec![
            test_card("whisper-small"),
            test_card("whisper-large-v3-turbo"),
        ];
        let config = OpenAsrConfig {
            default_model: Some("whisper-small".to_string()),
            ..OpenAsrConfig::default()
        };

        let home = tempfile::tempdir().unwrap();
        save_config(home.path(), &config).unwrap();
        let card = resolve_transcribe_model(&cards, None, home.path()).unwrap();

        assert_eq!(card.id, "whisper-small");
    }

    #[test]
    fn one_shot_settings_leave_saved_choices_untouched() {
        // Use fresh processes so clap reads a controlled environment without
        // mutating any variables shared by the rest of the test suite.
        let Ok(mode) = std::env::var("OPENASR_TEST_CLI_PRECEDENCE") else {
            for mode in ["saved", "env"] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child
                    .args([
                        "--exact",
                        "tests::one_shot_settings_leave_saved_choices_untouched",
                    ])
                    .env("OPENASR_TEST_CLI_PRECEDENCE", mode)
                    .env(
                        "OPENASR_GGML_BACKEND",
                        if mode == "env" { "cpu" } else { "auto" },
                    )
                    .env_remove("OPENASR_MODEL")
                    .env_remove("OPENASR_DOWNLOAD_SOURCE")
                    .env_remove("OPENASR_MAX_NATIVE_SESSIONS_PER_MODEL");
                if mode == "env" {
                    child
                        .env("OPENASR_MODEL", "whisper-large-v3-turbo")
                        .env("OPENASR_DOWNLOAD_SOURCE", "china")
                        .env("OPENASR_MAX_NATIVE_SESSIONS_PER_MODEL", "3");
                }
                let output = child.output().unwrap();
                assert!(
                    output.status.success()
                        && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                    "{output:?}"
                );
            }
            return;
        };
        let from_env = mode == "env";
        assert_eq!(recommend_cli::backend_override(), from_env);
        let home = tempfile::tempdir().unwrap();
        let home = home.path();
        let cards = vec![
            test_card("whisper-small"),
            test_card("whisper-tiny"),
            test_card("whisper-large-v3-turbo"),
        ];
        let source = |s| openasr_core::DownloadSourcePref::parse_env_value(s).unwrap();
        for saved in [false, true] {
            let config = OpenAsrConfig {
                default_model: saved.then(|| "whisper-tiny".to_string()),
                download_source: source(if saved { "hf" } else { "auto" }),
                ..OpenAsrConfig::default()
            };
            save_config(home, &config).unwrap();
            let snapshot = || {
                ["config.json", "default.json", "default-selection.json"]
                    .map(|name| std::fs::read(home.join(name)).map_err(|err| err.kind()))
            };
            let before = snapshot();
            assert!(before[0].is_ok());
            for explicit in [false, true] {
                let mut args = vec!["openasr", "serve"];
                if explicit {
                    args.extend([
                        "--model",
                        "whisper-small",
                        "--max-native-sessions-per-model",
                        "2",
                    ]);
                }
                let Command::Serve {
                    model,
                    max_native_sessions_per_model,
                    ..
                } = parse_cli(args).unwrap().command
                else {
                    panic!("serve")
                };
                assert_eq!(
                    max_native_sessions_per_model.get(),
                    if explicit {
                        2
                    } else if from_env {
                        3
                    } else {
                        1
                    }
                );
                let mut args = vec!["openasr", "transcribe", "sample.wav"];
                if explicit {
                    args.extend(["-m", "whisper-small", "--jobs", "1"]);
                }
                let Command::Transcribe {
                    model: file_model,
                    jobs,
                    ..
                } = parse_cli(args).unwrap().command
                else {
                    panic!("transcribe")
                };
                assert_eq!(jobs, explicit.then_some(1));
                assert_eq!(file_model, model);
                if explicit || from_env || saved {
                    let card = resolve_transcribe_model(&cards, model.as_deref(), home).unwrap();
                    assert_eq!(
                        card.id,
                        if !explicit && !from_env {
                            "whisper-tiny"
                        } else if !explicit {
                            "whisper-large-v3-turbo"
                        } else {
                            "whisper-small"
                        }
                    );
                } else {
                    assert!(model.is_none());
                }
                let effective =
                    pull_cli::requested_source(&config, explicit.then_some("global")).unwrap();
                assert_eq!(
                    effective,
                    if explicit {
                        source("global")
                    } else if from_env {
                        source("china")
                    } else {
                        config.download_source.clone()
                    }
                );
                assert_eq!(snapshot(), before);
            }
        }
    }

    #[test]
    fn cli_model_overrides_config_default_model() {
        let cards = vec![
            test_card("whisper-small"),
            test_card("whisper-large-v3-turbo"),
        ];
        let config = OpenAsrConfig {
            default_model: Some("whisper-small".to_string()),
            ..OpenAsrConfig::default()
        };

        let home = tempfile::tempdir().unwrap();
        save_config(home.path(), &config).unwrap();
        let card =
            resolve_transcribe_model(&cards, Some("whisper-large-v3-turbo"), home.path()).unwrap();

        assert_eq!(card.id, "whisper-large-v3-turbo");
    }

    #[test]
    fn removed_whisper_tiny_default_model_is_unknown() {
        let cards = vec![
            test_card("whisper-small"),
            test_card("whisper-large-v3-turbo"),
        ];
        let config = OpenAsrConfig {
            default_model: Some("whisper-tiny".to_string()),
            ..OpenAsrConfig::default()
        };

        let home = tempfile::tempdir().unwrap();
        save_config(home.path(), &config).unwrap();
        let error = resolve_transcribe_model(&cards, None, home.path()).unwrap_err();
        assert!(error.to_string().contains("Unknown model: whisper-tiny"));
    }

    #[test]
    fn removed_whisper_family_default_model_is_unknown() {
        let cards = vec![
            test_card("whisper-small"),
            test_card("whisper-large-v3-turbo"),
        ];
        let config = OpenAsrConfig {
            default_model: Some("whisper-tiny.en".to_string()),
            ..OpenAsrConfig::default()
        };

        let home = tempfile::tempdir().unwrap();
        save_config(home.path(), &config).unwrap();
        let error = resolve_transcribe_model(&cards, None, home.path()).unwrap_err();
        assert!(error.to_string().contains("Unknown model: whisper-tiny.en"));
    }

    #[test]
    fn unknown_tagged_model_refs_fail_fast() {
        let cards = vec![
            test_card("whisper-small"),
            test_card("whisper-large-v3-turbo"),
        ];
        for alias in [
            "unknown-family:q4",
            "unknown-family:q5",
            "unknown-family:onnx",
        ] {
            let config = OpenAsrConfig {
                default_model: Some(alias.to_string()),
                ..OpenAsrConfig::default()
            };
            let home = tempfile::tempdir().unwrap();
            save_config(home.path(), &config).unwrap();
            let error = resolve_transcribe_model(&cards, None, home.path()).unwrap_err();
            assert!(error.to_string().contains("Unknown model"), "{alias}");
        }
    }

    #[test]
    fn unknown_saved_default_model_still_fails_fast() {
        let cards = vec![
            test_card("whisper-small"),
            test_card("whisper-large-v3-turbo"),
        ];
        let config = OpenAsrConfig {
            default_model: Some("not-a-model".to_string()),
            ..OpenAsrConfig::default()
        };

        let home = tempfile::tempdir().unwrap();
        save_config(home.path(), &config).unwrap();
        let error = resolve_transcribe_model(&cards, None, home.path()).unwrap_err();
        assert!(error.to_string().contains("Unknown model: not-a-model"));
    }

    #[test]
    fn accepts_native_default_backend_from_saved_config() {
        // `native` is the default backend now: with no explicit `--backend`,
        // transcription resolves an installed pack by model id (and the CLI
        // consent-pulls a missing one), so native no longer needs to be passed
        // explicitly and is a valid saved default.
        let config = OpenAsrConfig {
            default_backend: Some("native".to_string()),
            ..OpenAsrConfig::default()
        };

        assert_eq!(resolve_backend(None, &config).unwrap(), BackendKind::Native);
    }

    #[test]
    fn legacy_default_backend_from_saved_config_fails_closed() {
        let config = OpenAsrConfig {
            default_backend: Some("whisper.cpp".to_string()),
            ..OpenAsrConfig::default()
        };

        let error = resolve_backend(None, &config).unwrap_err().to_string();
        assert!(error.contains("retired and no longer executable"));
    }

    #[test]
    fn unknown_default_backend_from_saved_config_still_fails_fast() {
        let config = OpenAsrConfig {
            default_backend: Some("mokk".to_string()),
            ..OpenAsrConfig::default()
        };

        let error = resolve_backend(None, &config).unwrap_err().to_string();
        assert!(error.contains("Unsupported backend 'mokk'"));
    }

    #[test]
    fn cli_backend_overrides_config_default_backend() {
        let config = OpenAsrConfig {
            default_backend: Some("native".to_string()),
            ..OpenAsrConfig::default()
        };

        assert_eq!(
            resolve_backend(Some(BackendKind::Mock), &config).unwrap(),
            BackendKind::Mock
        );
    }

    #[test]
    fn rejects_unknown_transcribe_model_with_friendly_message() {
        let home = tempfile::tempdir().unwrap();
        let error = resolve_transcribe_model(&[], Some("not-a-model"), home.path()).unwrap_err();
        let message = error.to_string();

        assert!(message.contains("Unknown model: not-a-model"));
        assert!(message.contains("Run `openasr list` to see available models."));
    }

    #[test]
    fn model_pack_requires_native_backend_for_shared_cli_resolution() {
        let error = resolve_model_source_for_backend(
            "benchmark",
            None,
            BackendKind::Mock,
            Some(Path::new("model.gguf")),
            &OpenAsrConfig::default(),
            false,
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("--model-pack is only supported with --backend native"));
    }

    #[test]
    fn native_model_source_resolution_without_model_uses_auto_sentinel() {
        let temp = tempfile::tempdir().unwrap();
        let pack_root = temp.path().join("invalid model id!!.oasr");
        fs::write(&pack_root, b"GGUFpayload").unwrap();

        let source = resolve_model_source_for_backend(
            "transcription",
            None,
            BackendKind::Native,
            Some(&pack_root),
            &OpenAsrConfig::default(),
            false,
        )
        .expect("native local source should resolve without eager model-id probing");
        assert_eq!(source.model_id, NATIVE_RUNTIME_MODEL_ID_AUTO);
        assert_eq!(source.model_pack_path, Some(pack_root));
    }

    #[test]
    fn mock_model_source_resolution_uses_local_catalog_aliases() {
        let source = resolve_model_source_for_backend(
            "transcription",
            Some("qwen:q8"),
            BackendKind::Mock,
            None,
            &OpenAsrConfig::default(),
            false,
        )
        .expect("local catalog should resolve qwen alias for mock backend");

        assert_eq!(source.model_id, "qwen3-asr-0.6b");
        assert_eq!(source.model_pack_path, None);
    }

    #[test]
    fn native_model_source_resolution_uses_local_catalog_aliases_when_available() {
        let temp = tempfile::tempdir().unwrap();
        let pack_root = temp.path().join("qwen3-asr-0.6b-q8_0.oasr");
        fs::write(&pack_root, b"GGUFpayload").unwrap();

        let source = resolve_model_source_for_backend(
            "transcription",
            Some("qwen:q8"),
            BackendKind::Native,
            Some(&pack_root),
            &OpenAsrConfig::default(),
            false,
        )
        .expect("local catalog should resolve qwen alias for native backend");

        assert_eq!(source.model_id, "qwen3-asr-0.6b:q8_0");
        assert_eq!(source.model_pack_path, Some(pack_root));
    }

    #[test]
    fn resolve_serve_model_source_degrades_to_no_model_when_none_installed() {
        // Root-cause regression: `serve` must not fail closed at startup just
        // because a fresh install has zero pulled models -- that used to bail
        // via `resolve_installed_native_pack`'s "is not installed" error before
        // the HTTP listener ever bound, so the daemon process exited
        // immediately and desktop's health poll just timed out on a process
        // that was already dead.
        let temp = tempfile::tempdir().unwrap();
        unsafe { std::env::set_var("OPENASR_HOME", temp.path()) };

        let source = resolve_serve_model_source(
            Some("qwen3-asr-0.6b"),
            BackendKind::Native,
            None,
            false,
            &OpenAsrConfig::default(),
        )
        .expect("serve must resolve a model source even with zero packs installed");

        assert_eq!(source.model_pack_path, None);
        assert_eq!(source.model_id, "qwen3-asr-0.6b");
    }

    #[test]
    fn resolve_serve_model_source_still_validates_explicit_model_pack_path() {
        // The `--model-pack` escape hatch is explicit user input, so it must
        // still fail closed (unlike the "nothing installed yet" case above)
        // when the path itself does not validate.
        let temp = tempfile::tempdir().unwrap();
        unsafe { std::env::set_var("OPENASR_HOME", temp.path()) };
        let missing_pack = temp.path().join("does-not-exist.oasr");

        let error = resolve_serve_model_source(
            None,
            BackendKind::Native,
            Some(&missing_pack),
            false,
            &OpenAsrConfig::default(),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("Native model-pack path rejected"));
    }

    #[test]
    fn benchmark_flag_accepts_native_model_pack() {
        let cli = parse_cli([
            "openasr",
            "transcribe",
            "--benchmark",
            "--backend",
            "native",
            "--model-pack",
            "model.gguf",
            "audio.wav",
        ])
        .unwrap();

        let Command::Transcribe {
            benchmark,
            backend,
            model_pack,
            inputs,
            ..
        } = cli.command
        else {
            panic!("expected transcribe command");
        };

        assert!(benchmark);
        assert_eq!(backend, Some(BackendKind::Native));
        assert_eq!(model_pack, Some(PathBuf::from("model.gguf")));
        assert_eq!(inputs, vec![PathBuf::from("audio.wav")]);
    }

    #[test]
    fn align_command_parses_transcript_and_srt_format() {
        let cli = parse_cli([
            "openasr",
            "align",
            "audio.wav",
            "--transcript",
            "script.txt",
            "-f",
            "srt",
            "-l",
            "en",
            "-o",
            "out.srt",
        ])
        .expect("align parses");
        let Command::Align(args) = cli.command else {
            panic!("expected align command");
        };
        assert_eq!(args.audio, PathBuf::from("audio.wav"));
        assert_eq!(args.transcript, PathBuf::from("script.txt"));
        assert_eq!(args.formats, vec![ResponseFormat::Srt]);
        assert_eq!(args.language.as_deref(), Some("en"));
        assert_eq!(args.output, Some(PathBuf::from("out.srt")));
        assert!(!args.no_word_timestamps);
    }

    #[test]
    fn forced_aligner_import_cli_accepts_q8_and_policy_guarded_q4_k() {
        let base = [
            "openasr",
            "model-pack",
            "import",
            "qwen-forced-aligner",
            "source",
            "forced-aligner.oasr",
            "--package-id",
            "qwen3-forced-aligner-0.6b",
            "--source-revision",
            "test",
            "--license-source",
            "https://example.invalid/license",
            "--quantization",
        ];
        let cli = parse_cli(base.into_iter().chain(["q8-0"]))
            .expect("the production q8_0 tier must parse");
        let Command::ModelPack {
            command: ModelPackCommand::Import { command },
        } = cli.command
        else {
            panic!("expected forced-aligner import command");
        };
        let ImportCommand::QwenForcedAligner { quantization, .. } = *command else {
            panic!("expected forced-aligner import command");
        };
        assert_eq!(quantization, ImportQwenForcedAlignerQuantization::Q8_0);

        let cli = parse_cli(base.into_iter().chain(["q4-k"]))
            .expect("the policy-guarded q4_k tier must parse");
        let Command::ModelPack {
            command: ModelPackCommand::Import { command },
        } = cli.command
        else {
            panic!("expected forced-aligner import command");
        };
        let ImportCommand::QwenForcedAligner { quantization, .. } = *command else {
            panic!("expected forced-aligner import command");
        };
        assert_eq!(quantization, ImportQwenForcedAlignerQuantization::Q4_K);

        let error = parse_cli(base.into_iter().chain(["q4-k-m"]))
            .expect_err("q4_k_m must not become a second forced-aligner product identity");
        assert!(error.to_string().contains("invalid value 'q4-k-m'"));
    }

    #[test]
    fn canary_import_cli_accepts_only_stage_one_quantization_tiers() {
        let base = [
            "openasr",
            "model-pack",
            "import",
            "canary",
            "source",
            "canary.oasr",
            "--package-id",
            "canary-180m-flash",
        ];
        for (args, expected) in [
            (&[][..], ImportCanaryQuantization::Fp16),
            (
                &["--quantization", "q8_0"][..],
                ImportCanaryQuantization::Q8_0,
            ),
        ] {
            let cli = parse_cli(base.into_iter().chain(args.iter().copied())).unwrap();
            let Command::ModelPack {
                command: ModelPackCommand::Import { command },
            } = cli.command
            else {
                panic!("expected model-pack import command");
            };
            let ImportCommand::Canary { quantization, .. } = *command else {
                panic!("expected Canary import command");
            };
            assert_eq!(quantization, expected);
        }
        assert!(parse_cli(base.into_iter().chain(["--quantization", "q4_k"])).is_err());
    }

    #[test]
    fn audit_quant_cli_accepts_the_policy_guarded_q4_k_tier() {
        let cli = parse_cli([
            "openasr",
            "model-pack",
            "audit-quant",
            "forced-aligner-q4_k.oasr",
            "--quant",
            "q4-k",
        ])
        .expect("q4-k must be an auditable declared tier");
        let Command::ModelPack {
            command: ModelPackCommand::AuditQuant { quant, .. },
        } = cli.command
        else {
            panic!("expected audit-quant command");
        };
        assert_eq!(quant, Some(AuditQuantTier::Q4_K));
    }

    #[test]
    fn rumble_flags_preserve_explicit_false_and_omissions() {
        let cli = parse_cli([
            "openasr",
            "transcribe",
            "--digits",
            "false",
            "--filler",
            "true",
            "audio.wav",
        ])
        .unwrap();
        let Command::Transcribe { language_task, .. } = cli.command else {
            panic!("expected transcribe")
        };
        assert_eq!(language_task.digits, Some(false));
        assert_eq!(language_task.filler, Some(true));
        assert_eq!(language_task.verbatim, None);
        assert!(parse_cli(["openasr", "transcribe", "--digits", "invalid", "audio.wav"]).is_err());
    }

    #[test]
    fn transcribe_cli_accepts_repeated_hotwords_and_boost() {
        let cli = parse_cli([
            "openasr",
            "transcribe",
            "--hotword",
            "OpenASR Core",
            "--hotword",
            "Qwen",
            "--hotword-boost",
            "3.5",
            "audio.wav",
        ])
        .unwrap();

        let Command::Transcribe {
            phrase_bias,
            inputs,
            ..
        } = cli.command
        else {
            panic!("expected transcribe command");
        };

        assert_eq!(inputs, vec![PathBuf::from("audio.wav")]);
        assert_eq!(
            phrase_bias.hotwords,
            vec!["OpenASR Core".to_string(), "Qwen".to_string()]
        );
        assert_eq!(phrase_bias.hotword_boost, Some(3.5));
    }

    #[test]
    fn rejects_directory_input_with_friendly_message() {
        let error = openasr_core::validate_audio_input(Path::new(".")).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("Input path is a directory: ."));
        assert!(message.contains("Please provide a valid audio or video file path."));
    }

    #[test]
    fn live_defaults_source_to_mic() {
        let cli = parse_cli(["openasr", "live"]).expect("live parses with no --source");
        let Command::Live { source, .. } = cli.command else {
            panic!("expected live command");
        };
        assert_eq!(source, crate::live::LiveSource::Mic);
    }

    #[test]
    fn default_model_ref_matches_documented_constant() {
        // No --model and no saved default resolves to the built-in default,
        // which must stay the documented qwen3-asr-0.6b (guards code/doc drift).
        let home = tempfile::tempdir().unwrap();
        assert_eq!(
            selected_model_ref(None, home.path()).unwrap(),
            "qwen3-asr-0.6b"
        );
        assert_eq!(DEFAULT_MODEL_ID, "qwen3-asr-0.6b");
    }

    #[test]
    fn language_auto_and_empty_normalize_to_no_hint() {
        assert_eq!(normalize_language_hint(None), None);
        assert_eq!(normalize_language_hint(Some("auto".to_string())), None);
        assert_eq!(normalize_language_hint(Some("AUTO".to_string())), None);
        assert_eq!(normalize_language_hint(Some(String::new())), None);
        assert_eq!(
            normalize_language_hint(Some("en".to_string())),
            Some("en".to_string())
        );
    }

    fn local_test_catalog() -> openasr_core::ModelCatalog {
        // The committed catalog is the authoritative advertised-code source; read
        // it directly (network-free) so these assertions track real model data.
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry/catalog.json");
        let contents = fs::read_to_string(&path).expect("read model-registry/catalog.json");
        parse_model_catalog(&contents, path.to_string_lossy().as_ref()).expect("parse catalog")
    }

    #[test]
    fn validate_requested_language_rejects_unadvertised_code_for_selectable_models() {
        let catalog = local_test_catalog();
        // Multilingual Whisper (detect_and_specify) honors an explicit code: an
        // advertised one passes; an unadvertised one fails closed naming the model.
        assert!(validate_requested_language(&catalog, "whisper-large-v3", "fr").is_ok());
        let message = validate_requested_language(&catalog, "whisper-large-v3", "zz")
            .expect_err("an unadvertised code must fail closed")
            .to_string();
        assert!(message.contains("does not support"), "{message}");
        assert!(message.contains("whisper-large-v3"), "{message}");
        // Cohere (specify_only) is likewise checkable early.
        assert!(validate_requested_language(&catalog, "cohere-transcribe-03-2026", "en").is_ok());
        assert!(validate_requested_language(&catalog, "cohere-transcribe-03-2026", "zz").is_err());
    }

    #[test]
    fn validate_requested_language_is_case_insensitive_and_ignores_quant_suffix() {
        let catalog = local_test_catalog();
        assert!(validate_requested_language(&catalog, "whisper-large-v3", "FR").is_ok());
        // A `:quant` suffix on the ref does not change the language axis.
        assert!(validate_requested_language(&catalog, "whisper-large-v3:q8_0", "fr").is_ok());
    }

    #[test]
    fn validate_requested_language_rejects_fixed_modes_but_defers_unknown_refs() {
        let catalog = local_test_catalog();
        for id in ["qwen3-asr-0.6b", "xasr-zh-en"] {
            for hint in ["en", "zz"] {
                let error = validate_requested_language(&catalog, id, hint).unwrap_err();
                assert!(error.to_string().contains("Omit --language"), "{error}");
            }
        }
        // A ref with no public catalog model resolves to nothing -> skip.
        assert!(validate_requested_language(&catalog, "not-a-real-model", "zz").is_ok());
    }

    #[test]
    fn resolve_public_model_maps_refs_and_quant_suffixes() {
        let catalog = local_test_catalog();
        assert_eq!(
            catalog
                .resolve_public_model("whisper-large-v3")
                .map(|model| model.id.as_str()),
            Some("whisper-large-v3")
        );
        assert_eq!(
            catalog
                .resolve_public_model("whisper-large-v3:q8_0")
                .map(|model| model.id.as_str()),
            Some("whisper-large-v3")
        );
        assert!(catalog.resolve_public_model("not-a-real-model").is_none());
    }

    #[test]
    fn language_mode_label_is_stable_for_each_policy() {
        use openasr_core::CatalogLanguageMode::{
            DetectAndSpecify, DetectImplicit, FixedMonolingual, FixedMultilingual, SpecifyOnly,
        };
        assert!(language_mode_label(Some(DetectAndSpecify)).starts_with("detect_and_specify"));
        assert!(language_mode_label(Some(DetectImplicit)).starts_with("detect_implicit"));
        assert!(language_mode_label(Some(SpecifyOnly)).starts_with("specify_only"));
        assert!(language_mode_label(Some(FixedMonolingual)).starts_with("fixed_monolingual"));
        assert!(language_mode_label(Some(FixedMultilingual)).starts_with("fixed_multilingual"));
        assert_eq!(language_mode_label(None), "unspecified");
    }

    /// Desktop-sidecar contract: the desktop sidecar spawns
    /// this binary as `openasr serve --backend native --parent-pid <pid> ...`.
    /// `--backend` and `--parent-pid` are hidden launch details, while
    /// `--no-model` is the explicit fail-closed recovery mode used when the
    /// desktop cannot launch its configured pack. This test locks all three
    /// flags' presence and shape so a future CLI cleanup fails CI here instead
    /// of silently breaking the desktop sidecar contract.
    #[test]
    fn serve_accepts_desktop_sidecar_contract_flags() {
        let cli = parse_cli([
            "openasr",
            "serve",
            "--backend",
            "native",
            "--parent-pid",
            "4321",
            "--no-model",
        ])
        .expect(
            "serve must keep accepting --backend, --parent-pid, and --no-model for the desktop sidecar",
        );

        let Command::Serve {
            backend,
            no_model,
            max_native_sessions_per_model,
            parent_pid,
            ..
        } = cli.command
        else {
            panic!("expected serve command");
        };

        assert_eq!(backend, Some(BackendKind::Native));
        assert!(no_model);
        assert_eq!(max_native_sessions_per_model.get(), 1);
        assert_eq!(parent_pid, Some(4321));
    }

    #[test]
    fn serve_no_model_conflicts_with_explicit_model_sources() {
        assert!(
            parse_cli([
                "openasr",
                "serve",
                "--no-model",
                "--model",
                "moonshine-tiny",
            ])
            .is_err()
        );
        assert!(
            parse_cli([
                "openasr",
                "serve",
                "--no-model",
                "--model-pack",
                "moonshine.oasr",
            ])
            .is_err()
        );
    }

    #[test]
    fn serve_rejects_zero_native_sessions_per_model() {
        assert!(parse_cli(["openasr", "serve", "--max-native-sessions-per-model", "0",]).is_err());
    }

    #[test]
    fn serve_still_works_without_the_desktop_sidecar_flags() {
        // Both flags are optional launch details for interactive/manual use
        // (e.g. `openasr serve` from a terminal); they must stay optional so
        // this test only pins their *presence and shape*, not that every
        // caller supplies them.
        let cli = parse_cli(["openasr", "serve"])
            .expect("serve must remain usable without the desktop-only flags");

        let Command::Serve {
            backend,
            no_model,
            max_native_sessions_per_model,
            parent_pid,
            ..
        } = cli.command
        else {
            panic!("expected serve command");
        };

        assert_eq!(backend, None);
        assert!(!no_model);
        assert_eq!(max_native_sessions_per_model.get(), 1);
        assert_eq!(parent_pid, None);
    }
}
