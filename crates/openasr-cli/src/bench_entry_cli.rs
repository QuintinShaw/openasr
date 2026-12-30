//! Isolated single-entry measurement for local diagnostic and publishing tools.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use openasr_core::{
    BackendKind, ExecutionTarget, NATIVE_RUNTIME_MODEL_ID_AUTO, TranscriptionRequest, load_config,
    openasr_home, peak_rss_bytes, prepare_audio_input, validate_local_native_model_pack_path,
    wer_counts,
};

use crate::cli_args::BenchEntryArgs;
use crate::native_segment_cli::{
    audio_preparation_options, configure_native_cpu_inference_threads, resolve_explicit_ffmpeg_bin,
    resolve_ffmpeg_bin, transcribe_with_backend,
};

const ENTRY_IPC_MARKER: &str = "__OASR_BENCH_ENTRY__";
const BENCH_ENTRY_IPC_SCHEMA_VERSION: u32 = 2;

pub(crate) fn bench_entry(
    native_execution_services: &Arc<openasr_core::NativeExecutionServices>,
    entry: BenchEntryArgs,
) -> Result<()> {
    if entry.runs == 0 {
        bail!("--runs must be positive");
    }
    let app_config = load_config(&openasr_home()?)?;
    let ffmpeg_bin_explicit =
        resolve_explicit_ffmpeg_bin(entry.ffmpeg_bin.clone(), &app_config).is_some();
    let ffmpeg_bin = resolve_ffmpeg_bin(entry.ffmpeg_bin.clone(), &app_config);
    let metrics = run_entry(
        native_execution_services,
        &entry,
        ffmpeg_bin,
        ffmpeg_bin_explicit,
    )
    .with_context(|| format!("Bench entry '{}' failed", entry.id))?;
    let envelope = serde_json::json!({
        "schema_version": BENCH_ENTRY_IPC_SCHEMA_VERSION,
        "metrics": metrics,
    });
    println!("{ENTRY_IPC_MARKER} {}", serde_json::to_string(&envelope)?);
    Ok(())
}

/// Honor an explicit accelerator selection even for families that default to CPU.
fn bench_execution_target() -> Option<ExecutionTarget> {
    let raw = std::env::var("OPENASR_GGML_BACKEND").ok()?;
    let value = raw.trim();
    if value.eq_ignore_ascii_case("cpu") {
        Some(ExecutionTarget::Cpu)
    } else if value.is_empty() {
        None
    } else {
        // metal / gpu / vendor aliases: the pass explicitly asked for an
        // accelerated backend.
        Some(ExecutionTarget::Accelerated)
    }
}

/// Builds one bench entry's [`TranscriptionRequest`]. Split out from
/// [`run_entry`] so the `RequestSource` wiring is unit-testable without a
/// real model pack.
fn entry_transcription_request(
    entry: &BenchEntryArgs,
    validated_pack: &Path,
    prepared: &openasr_core::PreparedAudioInput,
) -> TranscriptionRequest {
    TranscriptionRequest::new(prepared.path(), NATIVE_RUNTIME_MODEL_ID_AUTO)
        .with_source(openasr_core::RequestSource::CliBenchEntry)
        .with_model_pack_path(Some(validated_pack.to_path_buf()))
        .with_language(entry.language.clone())
        .with_task(entry.task)
        .with_execution_target(bench_execution_target())
        // Measure ASR decode RTF/RSS; an optional
        // post-process stage running when a FireRedPunc pack happens to be
        // installed would skew both, so it stays off for every entry.
        .with_punctuation(false)
        .with_prepared_samples(prepared.shared_samples())
}

fn run_entry(
    native_execution_services: &Arc<openasr_core::NativeExecutionServices>,
    entry: &BenchEntryArgs,
    ffmpeg_bin: Option<PathBuf>,
    ffmpeg_bin_explicit: bool,
) -> Result<serde_json::Value> {
    let validated_pack = validate_local_native_model_pack_path(&entry.pack)
        .with_context(|| format!("Invalid model pack: {}", entry.pack.display()))?;

    let prepared = prepare_audio_input(
        &entry.audio,
        &audio_preparation_options(BackendKind::Native, ffmpeg_bin, ffmpeg_bin_explicit),
    )
    .with_context(|| format!("Could not prepare audio: {}", entry.audio.display()))?;

    let audio_seconds = prepared.duration_seconds();
    let reference = entry
        .reference
        .as_ref()
        .map(|path| {
            fs::read_to_string(path)
                .with_context(|| format!("Could not read reference: {}", path.display()))
        })
        .transpose()?;

    // Best-of-N: keep the fastest wall-clock sample so a single noisy run
    // (background load, scheduling) doesn't gate. WER/text are deterministic
    // for a fixed model+audio, so they come from the first run.
    let mut best_elapsed: Option<std::time::Duration> = None;
    let mut min_peak_rss: Option<u64> = None;
    // Cold-vs-warm split (goals 7+8 Step 0): the first run pays the one-time
    // weight-bind/load (prepared-runtime cache is cold); runs >= 1 reuse the hot
    // cache and are compute-only. `load_ms = cold - warm` surfaces the weight-bind
    // cost the best-of-N `elapsed_ms` otherwise hides — the metric the zero-copy
    // binding lever (Step 1+) must move. Per-request-loading families (no cache)
    // show ~0 here, itself a signal. Requires runs >= 2 to split.
    let mut first_run: Option<std::time::Duration> = None;
    let mut warm_best: Option<std::time::Duration> = None;
    let mut transcription_text = String::new();
    let mut segment_count = 0;
    for run_index in 0..entry.runs {
        let request = entry_transcription_request(entry, &validated_pack, &prepared);
        configure_native_cpu_inference_threads();
        let started = Instant::now();
        let transcription =
            transcribe_with_backend(native_execution_services, BackendKind::Native, request)?;
        let elapsed = started.elapsed();
        if best_elapsed.is_none_or(|best| elapsed < best) {
            best_elapsed = Some(elapsed);
        }
        if let Some(peak) = peak_rss_bytes() {
            min_peak_rss = Some(min_peak_rss.map_or(peak, |current| current.min(peak)));
        }
        if run_index == 0 {
            first_run = Some(elapsed);
            transcription_text = transcription.text;
            segment_count = transcription.segments.len();
        } else {
            warm_best = Some(warm_best.map_or(elapsed, |best| best.min(elapsed)));
        }
    }
    let elapsed = best_elapsed.unwrap_or_default();
    let (load_ms, compute_ms) = match (first_run, warm_best) {
        (Some(cold), Some(warm)) => (
            Some(cold.saturating_sub(warm).as_millis()),
            Some(warm.as_millis()),
        ),
        _ => (None, None),
    };
    let rtf = audio_seconds
        .filter(|seconds| *seconds > 0.0)
        .map(|seconds| elapsed.as_secs_f64() / seconds);

    let (wer_value, wer_errors, wer_ref_words) = match reference {
        Some(reference) => {
            let counts = wer_counts(&transcription_text, &reference);
            let value = if counts.ref_units == 0 {
                None
            } else {
                Some(counts.errors as f64 / counts.ref_units as f64)
            };
            (value, Some(counts.errors), Some(counts.ref_units))
        }
        None => (None, None, None),
    };

    Ok(serde_json::json!({
        "id": entry.id,
        "family": entry.family,
        "quant": entry.quant,
        "elapsed_ms": elapsed.as_millis(),
        "audio_seconds": audio_seconds,
        "rtf": rtf,
        "peak_rss_bytes": min_peak_rss,
        "wer": wer_value,
        "wer_errors": wer_errors,
        "wer_ref_words": wer_ref_words,
        "text_chars": transcription_text.chars().count(),
        "transcription_text": transcription_text,
        "segment_count": segment_count,
        "load_ms": load_ms,
        "compute_ms": compute_ms,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_wav_fixture_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/jfk.wav")
            .canonicalize()
            .expect("sample wav fixture path must exist")
    }

    fn sample_entry() -> BenchEntryArgs {
        BenchEntryArgs {
            id: "test-entry".to_string(),
            family: "whisper".to_string(),
            quant: "q4_k".to_string(),
            pack: PathBuf::from("/nonexistent/pack.oasr"),
            audio: sample_wav_fixture_path(),
            language: None,
            task: None,
            reference: None,
            runs: 3,
            ffmpeg_bin: None,
        }
    }

    #[test]
    fn entry_transcription_request_labels_source_as_cli_bench_entry() {
        let entry = sample_entry();
        let prepared = prepare_audio_input(
            &entry.audio,
            &audio_preparation_options(BackendKind::Native, None, false),
        )
        .expect("fixture wav must prepare");
        let validated_pack = PathBuf::from("/nonexistent/pack.oasr");
        let request = entry_transcription_request(&entry, &validated_pack, &prepared);
        assert_eq!(request.source, openasr_core::RequestSource::CliBenchEntry);
    }
}
