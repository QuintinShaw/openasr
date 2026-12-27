use std::{
    net::SocketAddr,
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use openasr_core::{
    BackendKind, BenchmarkFormat, MAX_PHRASE_BIAS_ENTRIES, MAX_PHRASE_BIAS_PHRASE_CHARS,
    MAX_PHRASE_BIAS_TOTAL_CHARS, ResponseFormat, TranscriptionTask,
};

use crate::{
    live, parse_backend_kind, parse_benchmark_format, parse_response_format,
    parse_transcription_task,
};

#[derive(Debug, Default, Clone)]
pub(crate) struct RuntimePathOverrides {
    pub(crate) ffmpeg_bin: Option<PathBuf>,
}

#[derive(Debug, Clone, clap::Args)]
pub(crate) struct QualifyFamilyDecodeArgs {
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    #[arg(long)]
    pub audio: PathBuf,
    #[arg(long, default_value = "cpu")]
    pub device: String,
    #[arg(long)]
    pub model_pack: Option<PathBuf>,
    /// JSON `RealFamilyEvidenceBinding` with matrix/catalog/artifact identity.
    #[arg(long)]
    pub binding: PathBuf,
    #[arg(long)]
    pub out_dir: PathBuf,
    #[arg(long)]
    pub core_commit: Option<String>,
    #[arg(long)]
    pub ffmpeg_bin: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Args)]
pub(crate) struct AlignCliArgs {
    /// Source audio (or `-` for a WAV stream on stdin).
    #[arg(value_name = "AUDIO")]
    pub(crate) audio: PathBuf,
    /// Plain-text transcript file (`-` reads stdin). Cannot be `-` when
    /// AUDIO is also `-`.
    #[arg(long)]
    pub(crate) transcript: PathBuf,
    /// Output format(s): text, json, srt, vtt, verbose_json, markdown.
    /// Repeat `-f` to write several sidecar files.
    #[arg(long = "format", short = 'f', value_name = "FORMAT", default_value = "json", value_parser = parse_response_format)]
    pub(crate) formats: Vec<ResponseFormat>,
    /// Language hint (e.g. en, zh, English). Omit or `auto` defaults to en.
    /// Japanese and Korean fail closed.
    #[arg(long, short = 'l', value_name = "LANG")]
    pub(crate) language: Option<String>,
    /// Write output to this file. Defaults to stdout.
    #[arg(long, short = 'o')]
    pub(crate) output: Option<PathBuf>,
    /// Transcription backend: mock or native. Align is native-only.
    #[arg(long, value_parser = parse_backend_kind, hide = true)]
    pub(crate) backend: Option<BackendKind>,
    /// Path to an existing ffmpeg binary for preparing recognized non-WAV inputs.
    #[arg(long)]
    pub(crate) ffmpeg_bin: Option<PathBuf>,
    /// Hardware target: auto, cpu, accelerated, or a physical GPU id from GET /v1/devices.
    #[arg(long, value_name = "TARGET")]
    pub(crate) execution_target: Option<String>,
    /// Strip per-word arrays from the JSON result (segment/cue times stay).
    #[arg(long)]
    pub(crate) no_word_timestamps: bool,
    /// Download a missing Forced Aligner pack without the interactive
    /// confirmation (also set by OPENASR_ASSUME_YES).
    #[arg(long, short = 'y')]
    pub(crate) yes: bool,
    /// Never download: fail closed if the Forced Aligner pack is not installed
    /// (also set by OPENASR_OFFLINE).
    #[arg(long, visible_alias = "no-pull")]
    pub(crate) offline: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct AlignCommandOptions<'a> {
    pub(crate) audio: &'a Path,
    pub(crate) transcript: &'a Path,
    pub(crate) formats: &'a [ResponseFormat],
    pub(crate) language: Option<String>,
    pub(crate) output: Option<&'a Path>,
    pub(crate) backend_kind: Option<BackendKind>,
    pub(crate) runtime_paths: RuntimePathOverrides,
    pub(crate) execution_target: Option<&'a str>,
    pub(crate) keep_word_timestamps: bool,
    pub(crate) consent: crate::consent::PullConsent,
}

#[derive(Debug, Clone)]
pub(crate) struct TranscribeCommandOptions<'a> {
    pub(crate) inputs: &'a [PathBuf],
    pub(crate) formats: &'a [ResponseFormat],
    pub(crate) model: Option<&'a str>,
    pub(crate) backend_kind: Option<BackendKind>,
    pub(crate) runtime_paths: RuntimePathOverrides,
    pub(crate) diarize: bool,
    pub(crate) anonymous_diarize: bool,
    pub(crate) speaker_segmenter: Option<openasr_core::config::VoiceIdSegmenterPreference>,
    pub(crate) speakers: Option<u8>,
    /// Opt-out of the auto-gated punctuation-restoration stage (`--no-punctuate`).
    pub(crate) punctuate: bool,
    pub(crate) word_timestamps_mode: Option<WordTimestampsMode>,
    pub(crate) model_pack: Option<&'a Path>,
    /// OADP Phase 0 `.oadp` adapter pack; plumbed through the transcription
    /// request (never the process environment  -  workers are already running).
    pub(crate) adapter: Option<&'a Path>,
    pub(crate) output: Option<&'a Path>,
    pub(crate) continue_on_error: bool,
    pub(crate) jobs: Option<u8>,
    pub(crate) benchmark: bool,
    pub(crate) longform: NativeLongFormCliOptions,
    pub(crate) phrase_bias: PhraseBiasCliOptions,
    pub(crate) rumble: openasr_core::RumbleOptions,
    pub(crate) gigaam: openasr_core::GigaamOptions,
    pub(crate) language: Option<String>,
    pub(crate) task: Option<TranscriptionTask>,
    /// Non-interactive consent for the auto-pull of a missing model.
    pub(crate) consent: crate::consent::PullConsent,
}

#[derive(Debug, Clone)]
pub(crate) struct BenchSuiteCommandOptions<'a> {
    pub(crate) config: &'a Path,
    pub(crate) baseline: Option<&'a Path>,
    pub(crate) write_baseline: Option<&'a Path>,
    pub(crate) format: BenchmarkFormat,
    pub(crate) family: Option<&'a str>,
    pub(crate) runs: usize,
    pub(crate) run_single_entry: Option<&'a str>,
    pub(crate) runtime_paths: RuntimePathOverrides,
}

#[derive(Debug, Clone)]
pub(crate) struct BatchRunContext<'a> {
    pub(crate) rumble: openasr_core::RumbleOptions,
    pub(crate) gigaam: openasr_core::GigaamOptions,
    pub(crate) punctuate: bool,
    pub(crate) formats: &'a [ResponseFormat],
    pub(crate) model_id: &'a str,
    pub(crate) model_pack_path: Option<PathBuf>,
    pub(crate) backend_kind: BackendKind,
    pub(crate) ffmpeg_bin: Option<PathBuf>,
    pub(crate) ffmpeg_bin_explicit: bool,
    pub(crate) longform: Option<openasr_core::LongFormOptions>,
    pub(crate) diarize: bool,
    pub(crate) anonymous_diarize: bool,
    pub(crate) voice_id_embedder: openasr_core::config::VoiceIdEmbedderPreference,
    pub(crate) voice_id_segmenter: openasr_core::config::VoiceIdSegmenterPreference,
    pub(crate) speakers: Option<u8>,
    pub(crate) language: Option<String>,
    pub(crate) task: Option<TranscriptionTask>,
}

#[derive(Debug, Clone)]
pub(crate) struct PullCommandOptions<'a> {
    pub(crate) reference: &'a str,
    pub(crate) quant: Option<&'a str>,
    pub(crate) size: Option<&'a str>,
    pub(crate) catalog_url: Option<&'a str>,
    pub(crate) source: Option<&'a str>,
    pub(crate) accept_license: bool,
    pub(crate) from: Option<&'a Path>,
}

#[derive(Debug, Parser)]
#[command(name = "openasr")]
#[command(about = "Local-first speech-to-text -- no cloud, no telemetry, fail-closed by design")]
#[command(version)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Debug, Default, Clone, PartialEq, Args)]
pub(crate) struct NativeLongFormCliOptions {
    /// Native longform segmentation mode for ggml local runtime execution.
    #[arg(long, hide = true)]
    pub(crate) segment_mode: Option<NativeSegmentMode>,
    /// Native longform chunk length in seconds.
    #[arg(long, hide = true)]
    pub(crate) chunk_seconds: Option<f64>,
    /// Native longform overlap between adjacent chunks in seconds.
    #[arg(long, hide = true)]
    pub(crate) segment_overlap_seconds: Option<f64>,
    /// Native longform silence threshold in dBFS for energy-aware splitting/suppression.
    #[arg(long, hide = true)]
    pub(crate) vad_threshold_db: Option<f32>,
    /// Native longform VAD minimum silence duration that ends a segment.
    #[arg(long, hide = true)]
    pub(crate) vad_min_silence_ms: Option<usize>,
    /// Native longform context padding around each segment.
    #[arg(long, hide = true)]
    pub(crate) vad_padding_ms: Option<usize>,
    /// Native longform minimum segment duration before padding.
    #[arg(long, hide = true)]
    pub(crate) min_segment_seconds: Option<f64>,
    /// Skip whole longform chunks whose in-window audio is effectively silent.
    #[arg(long, default_value_t = false, hide = true)]
    pub(crate) suppress_silent_slices: bool,
}

#[derive(Debug, Default, Clone, PartialEq, Args)]
pub(crate) struct PhraseBiasCliOptions {
    #[arg(
        long = "hotword",
        value_name = "PHRASE",
        help = format!(
            "Bias transcription toward this phrase on supported models. Repeat for up to \
             {MAX_PHRASE_BIAS_ENTRIES} phrases, with at most {MAX_PHRASE_BIAS_PHRASE_CHARS} \
             characters per phrase and {MAX_PHRASE_BIAS_TOTAL_CHARS} total after normalizing \
             whitespace. Phrases must be non-empty and unique (case-insensitive). \
             MOSS uses a prompt list. Its prompt, audio and generation share the decoder \
             context, capped at 8,192 tokens."
        )
    )]
    pub(crate) hotwords: Vec<String>,
    /// Base boost for each --hotword phrase. Defaults to 5.0 when --hotword is
    /// present. Positive favors the phrase; a negative value suppresses it
    /// (anti-context). Applied as-is to a phrase's first token and scaled up
    /// mid-phrase with matched depth; every applied value is capped at 20.0.
    /// Omit for MOSS, which accepts an unweighted prompt list.
    #[arg(long = "hotword-boost", value_name = "BOOST")]
    pub(crate) hotword_boost: Option<f32>,
}

/// `--word-timestamps` tier: bare (or `=approximate`) keeps the model family's
/// own decode-time word timestamps (free, every native family); `=aligned`
/// additionally refines them by running the finished transcript and full
/// audio back through the installed Qwen3-ForcedAligner-0.6B capability pack
/// (native backend only, download requires confirmation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
#[value(rename_all = "kebab-case")]
pub(crate) enum WordTimestampsMode {
    Approximate,
    Aligned,
}

#[derive(Debug, Default, Clone, PartialEq, Args)]
pub(crate) struct LanguageTaskCliOptions {
    /// Rumble-2-Flash: write numbers as digits (default true).
    #[arg(long,action=clap::ArgAction::Set)]
    pub(crate) digits: Option<bool>,
    /// Rumble-2-Flash: retain fillers (default false).
    #[arg(long,action=clap::ArgAction::Set)]
    pub(crate) filler: Option<bool>,
    /// Rumble-2-Flash: retain repetitions (default true).
    #[arg(long,action=clap::ArgAction::Set)]
    pub(crate) verbatim: Option<bool>,
    /// GigaAM: use the raw head instead of the default end-to-end head.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub(crate) gigaam_raw: Option<bool>,
    /// Source language hint (e.g. en, fr, zh). Use `auto` or omit to let the
    /// model detect the language.
    #[arg(long, short = 'l', value_name = "LANG")]
    pub(crate) language: Option<String>,
    /// Speech task: transcribe (keep the source language) or translate (to English).
    /// Whisper-only; other families reject translate / a non-default language.
    #[arg(long, value_parser = parse_transcription_task, value_name = "TASK")]
    pub(crate) task: Option<TranscriptionTask>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub(crate) enum SkillTopic {
    /// Read-only local transcript search and citation guide.
    Memory,
    /// Synthetic memory query example and its daily transcript.
    MemoryExample,
    /// File, batch, alignment, capture, and model management examples.
    Workflows,
    /// Batch scheduling, device calibration and Windows GPU installation.
    Devices,
    /// Local HTTP endpoints and request/response formats.
    Http,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Record, transcribe and query an explicit local audio archive.
    Archive(crate::archive_cli::Options),
    /// Print the agent guide bundled with this executable.
    Skill {
        #[arg(value_enum)]
        topic: Option<SkillTopic>,
    },
    /// List installed model packs.
    List {
        /// Emit an array of installed pack records.
        #[arg(long)]
        json: bool,
    },
    /// Recommend a local model, device and file count without downloading.
    Recommend(crate::recommend_cli::Options),
    /// Search the model catalog for models you can pull.
    Search {
        /// Optional name or family filter.
        query: Option<String>,
    },
    /// Download a local OpenASR model pack from the model catalog.
    Pull {
        /// Model reference in <id> or <id>:<quant> form, for example moonshine-tiny:q8.
        reference: String,
        /// Override the quant suffix or quant id, for example q8 or q8_0.
        #[arg(long)]
        quant: Option<String>,
        /// Disambiguate an alias by model size when needed.
        #[arg(long)]
        size: Option<String>,
        /// Override the model catalog URL or local catalog path.
        #[arg(long)]
        catalog_url: Option<String>,
        /// Download source: auto, china, global, hf, hf-mirror, or weights.
        /// `china`/`global` pin the region-aware chain's direction explicitly
        /// instead of judging it from locale/timezone (see `auto`).
        #[arg(
            long,
            value_parser = ["auto", "china", "global", "hf", "hf-mirror", "weights"]
        )]
        source: Option<String>,
        /// Acknowledge the model license when the catalog requires it.
        #[arg(long)]
        accept_license: bool,
        /// Verify and install a local pack. Required when OPENASR_OFFLINE=1.
        #[arg(long)]
        from: Option<PathBuf>,
    },
    /// Remove an installed model pack.
    Rm {
        /// Installed model id (optionally with a quant suffix).
        id: String,
    },
    /// Read and update saved OpenASR config.
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Print local OpenASR environment diagnostics.
    Doctor,
    /// Verify a local OpenASR model pack (`.oasr`) via a ggml integrity probe.
    Verify {
        /// Path to a local `.oasr` pack file.
        path: PathBuf,
    },
    /// Show details for a model id (catalog card) or a local `.oasr` pack file.
    Show {
        /// A model id, or a path to a local `.oasr` pack.
        target: String,
        /// Emit one exact model ID as JSON (catalog lookup only).
        #[arg(long)]
        json: bool,
    },
    /// Validate and inspect local OpenASR model packs (`.oasr`).
    ModelPack {
        #[command(subcommand)]
        command: ModelPackCommand,
    },
    /// Manage optional GPU plugins on Windows x64
    Backend {
        #[command(subcommand)]
        command: BackendCommand,
        /// Print a single JSON record
        #[arg(long, global = true)]
        json: bool,
        /// Use local catalog and cached files only
        #[arg(long, global = true)]
        offline: bool,
    },
    /// Internal machine protocol for optional GPU backend packs.
    #[command(name = "__openasr-backend-plugin", hide = true)]
    BackendPlugin {
        #[command(subcommand)]
        command: BackendPluginCommand,
    },
    /// Qualification-only Windows helper that safely creates real host-memory
    /// pressure for the ownership/activation evidence harness.
    #[command(name = "__openasr-memory-pressure-helper", hide = true)]
    MemoryPressureHelper {
        /// PID of the qualification parent. The helper exits if it dies.
        #[arg(long)]
        parent_pid: u32,
        /// Exact candidate request whose native observation must cross from
        /// admissible to rejected. This is not an arbitrary allocation size.
        #[arg(long)]
        candidate_required_bytes: u64,
        /// Absolute available-memory floor. Values below 2 GiB are rejected.
        #[arg(long, default_value_t = 2 * 1024_u64 * 1024 * 1024)]
        absolute_floor_bytes: u64,
        /// Proportional available-memory floor in basis points of physical RAM.
        #[arg(long, default_value_t = 2_000)]
        proportional_floor_basis_points: u16,
        /// Hard lifetime limit. The helper never accepts more than 120 seconds.
        #[arg(long, default_value_t = 60)]
        timeout_seconds: u64,
    },
    /// Validate a complete artifact-bound ownership evidence bundle without
    /// consulting runtime policy or network state.
    #[command(name = "__openasr-validate-ownership-evidence", hide = true)]
    ValidateOwnershipEvidence {
        /// Directory containing the immutable release evidence artifacts.
        #[arg(long)]
        artifact_dir: PathBuf,
        /// Ownership envelope. Repeat exactly once per required scenario.
        #[arg(long = "envelope", required = true)]
        envelopes: Vec<PathBuf>,
    },
    /// Internal helper for sandboxed GGUF C parser probes.
    #[command(name = "__openasr-gguf-c-parser-probe", hide = true)]
    GgufCParserProbe {
        /// Runtime pack path to parse.
        path: PathBuf,
    },
    /// Internal helper for release AND local/dev catalog signature manifests.
    /// A local `--catalog-url file://...` catalog now requires the same
    /// signed `catalog.signature.json` sidecar a production catalog does; use
    /// `--key-id openasr-catalog-local-dev-v1` with
    /// `OPENASR_CATALOG_SIGNING_KEY_SEED_HEX` set to
    /// `openasr_core::LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX` (documented, not
    /// secret) to sign a local preview catalog instead of the real release.
    #[command(name = "__openasr-sign-catalog-manifest", hide = true)]
    SignCatalogManifest {
        /// Catalog JSON file to sign.
        catalog: PathBuf,
        /// Output catalog.signature.json path.
        #[arg(long)]
        out: PathBuf,
        /// Monotonic catalog epoch.
        #[arg(long)]
        epoch: u64,
        /// Override catalog_url from the catalog JSON.
        #[arg(long)]
        catalog_url: Option<String>,
        /// Signature key id: `openasr-catalog-v1` (production; needs the real
        /// signing seed) or `openasr-catalog-local-dev-v1` (public dev key,
        /// for local `--catalog-url file://...` previews only).
        #[arg(long, default_value = "openasr-catalog-v1")]
        key_id: String,
        /// Print the derived public key for the env signing seed and exit.
        #[arg(long)]
        print_public_key: bool,
    },
    /// Internal helper: print the embedded bundled catalog's signature-verified
    /// fingerprint (sha256 + epoch) as a single JSON line. No network, no side
    /// effects. Used by packaging tooling to confirm a prebuilt sidecar's
    /// embedded catalog matches a copied catalog resource.
    #[command(name = "catalog-fingerprint", hide = true)]
    CatalogFingerprint,
    /// Internal helper: sign an inert exact-cell qualification manifest with
    /// the production catalog key under the qualification-specific signature
    /// domain. This command never signs a capability or activation policy.
    #[command(name = "__openasr-sign-qualification-manifest", hide = true)]
    SignQualificationManifest {
        /// Exact-cell qualification manifest file to sign.
        manifest: PathBuf,
        /// Output qualification-manifest.signature.json path.
        #[arg(long)]
        out: PathBuf,
        /// Canonical immutable release URL bound into the signature.
        #[arg(long)]
        manifest_url: String,
        /// Production catalog key id. Qualification has no local-dev key.
        #[arg(long, default_value = "openasr-catalog-v1")]
        key_id: String,
        /// Print the derived public key for the env signing seed and exit.
        #[arg(long)]
        print_public_key: bool,
    },
    /// Internal read-only verifier for a signed qualification manifest. It
    /// validates the signature and the inert schema but does not download or
    /// load any artifact.
    #[command(name = "__openasr-verify-qualification-manifest", hide = true)]
    VerifyQualificationManifest {
        /// Exact-cell qualification manifest file to verify.
        manifest: PathBuf,
        /// qualification-manifest.signature.json sidecar.
        #[arg(long)]
        signature: PathBuf,
        /// Canonical immutable release URL the signature must bind.
        #[arg(long)]
        manifest_url: String,
    },
    /// Explicit parent runner for inert, signed backend qualification assets.
    /// It has no plugin-path or activation-mode argument and spawns a fresh
    /// child using this exact executable.
    #[command(name = "__openasr-qualify-backend", hide = true)]
    QualifyBackend {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        signature: PathBuf,
        #[arg(long)]
        manifest_url: String,
        #[arg(long)]
        qualification_home: PathBuf,
    },
    /// Fresh-process half of `__openasr-qualify-backend`. The expected
    /// manifest digest binds the child to the bytes the parent prepared.
    #[command(name = "__openasr-qualification-child", hide = true)]
    QualificationChild {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        signature: PathBuf,
        #[arg(long)]
        manifest_url: String,
        #[arg(long)]
        qualification_home: PathBuf,
        #[arg(long)]
        expected_manifest_sha256: String,
    },
    /// Transcribe one or more audio files (or directories of audio).
    #[command(visible_alias = "t")]
    #[command(after_help = "Use --help for all options and advanced controls.")]
    Transcribe {
        /// Audio file(s) or directories. A single file prints to stdout (or
        /// `--output`); multiple inputs or a directory write one transcript per
        /// file into the `--output` directory.
        #[arg(required = true, num_args = 1.., value_name = "INPUTS")]
        inputs: Vec<PathBuf>,
        /// Output format(s): text, json, srt, vtt, verbose_json, markdown. Repeat
        /// `-f` to write several at once as sidecar files (next to the input, or
        /// in the `--output` directory).
        #[arg(long = "format", short = 'f', value_name = "FORMAT", default_value = "text", value_parser = parse_response_format)]
        formats: Vec<ResponseFormat>,
        /// Model id from the registry.
        #[arg(long, short = 'm', env = "OPENASR_MODEL")]
        model: Option<String>,
        /// Transcription backend: mock or native.
        #[arg(long, value_parser = parse_backend_kind, hide = true)]
        backend: Option<BackendKind>,
        /// Path to an existing ffmpeg binary for preparing recognized non-WAV inputs with the native backend.
        #[arg(hide_short_help = true, long)]
        ffmpeg_bin: Option<PathBuf>,
        /// Separate speakers and match locally enrolled voices when available.
        /// Missing speaker packs require download approval.
        #[arg(long)]
        diarize: bool,
        /// Separate speakers without looking up locally enrolled voices.
        #[arg(long, conflicts_with = "diarize")]
        anonymous_diarize: bool,
        /// Override the file diarizer (auto, segmentation_3_0, nemotron-3-diarization).
        #[arg(long, value_parser = parse_speaker_segmenter)]
        speaker_segmenter: Option<openasr_core::config::VoiceIdSegmenterPreference>,
        /// Force an exact speaker count during diarization clustering.
        #[arg(hide_short_help = true, long, requires = "diarize", value_parser = clap::value_parser!(u8).range(1..))]
        speakers: Option<u8>,
        /// Skip punctuation restoration for models whose transcripts are
        /// honestly unpunctuated (e.g. dolphin). Punctuation restoration is
        /// on by default but only ever activates when both the model's
        /// catalog `emits_punctuation` capability is `false` and the
        /// FireRedPunc capability pack is installed; this flag opts out even
        /// then. Never installs anything either way.
        #[arg(hide_short_help = true, long)]
        no_punctuate: bool,
        /// Request per-word timestamps (rendered in json/verbose_json and
        /// word-timed VTT output). Bare flag (or `=approximate`) uses the
        /// model's own decode-time timestamps; `=aligned` refines them with
        /// the Qwen3-ForcedAligner-0.6B capability pack (may install it if
        /// missing; native backend only).
        #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "approximate")]
        word_timestamps: Option<WordTimestampsMode>,
        /// Local `.oasr` runtime pack file for native backend transcription.
        #[arg(hide_short_help = true, long)]
        model_pack: Option<PathBuf>,
        /// Local `.oadp` adapter pack (unsigned, base-bound). Fails closed when
        /// it does not match the executing base pack exactly or the selected
        /// family has no concrete adapter binding strategy.
        #[arg(hide_short_help = true, long)]
        adapter: Option<PathBuf>,
        /// Write to a file for one input and one format (default: stdout).
        /// With multiple formats, this is a directory (default: beside the input).
        /// Multiple inputs or a directory input require an output directory.
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,
        /// With multiple inputs, keep going on per-file errors and report them
        /// at the end instead of stopping at the first failure.
        #[arg(hide_short_help = true, long)]
        continue_on_error: bool,
        /// Maximum number of files to run together on a compatible native
        /// executor. Use 1 for serial execution. Requires multiple inputs.
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=openasr_core::NativeBackendBatch::MAX_FILES as i64))]
        jobs: Option<u8>,
        /// Print run timing (elapsed, audio duration, real-time factor) instead
        /// of the transcript. Single input only.
        #[arg(hide_short_help = true, long)]
        benchmark: bool,
        /// Approve missing model and capability downloads without prompting
        /// (also set by OPENASR_ASSUME_YES).
        #[arg(long, short = 'y')]
        yes: bool,
        /// Never download: fail closed if the resolved model is not installed
        /// (also set by OPENASR_OFFLINE).
        #[arg(long, visible_alias = "no-pull")]
        offline: bool,
        #[command(flatten)]
        longform: NativeLongFormCliOptions,
        #[command(flatten)]
        phrase_bias: PhraseBiasCliOptions,
        #[command(flatten)]
        language_task: LanguageTaskCliOptions,
    },
    /// Force-align a user-provided plain-text transcript onto audio and emit a
    /// timed timeline (JSON / SRT / VTT). Requires the Qwen3-ForcedAligner
    /// pack. Confirm the download or install it separately before running offline.
    Align(AlignCliArgs),
    /// Run the committed performance suite (RTF + peak RSS + WER) and gate
    /// against a baseline.
    BenchSuite {
        /// Committed suite config (TOML).
        #[arg(long, default_value = "perf/suite.toml")]
        config: PathBuf,
        /// Baseline JSON to gate against. Defaults to the suite's sibling
        /// `perf/baselines/` when omitted at the call site.
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// Write measured metrics as a new baseline instead of gating.
        #[arg(long)]
        write_baseline: Option<PathBuf>,
        /// Output format: text, json, markdown.
        #[arg(long, default_value = "markdown", value_parser = parse_benchmark_format)]
        format: BenchmarkFormat,
        /// Only run entries for this family.
        #[arg(long)]
        family: Option<String>,
        /// Runs per entry; the fastest wall-clock sample is kept (best-of-N).
        #[arg(long, default_value_t = 3)]
        runs: usize,
        /// Path to an existing ffmpeg binary for non-WAV audio preparation.
        #[arg(long)]
        ffmpeg_bin: Option<PathBuf>,
        /// Internal: run ONLY this entry id, in-process, and emit its metrics as
        /// a JSON envelope on stdout. The parent spawns one such child per entry
        /// so each entry's peak RSS (a process high-water mark) is uncontaminated
        /// by earlier entries. Not for direct use.
        #[arg(long, hide = true)]
        run_single_entry: Option<String>,
    },
    /// Capture microphone or system audio and print final-per-utterance live captions.
    #[command(after_help = "Use --help for all options and advanced controls.")]
    Live {
        /// Audio source: mic for the default input device, system for loopback/system audio.
        #[arg(long, value_parser = live::parse_live_source, default_value = "mic")]
        source: live::LiveSource,
        /// List available input devices/configs and exit.
        #[arg(long)]
        list_devices: bool,
        /// Optional exact or best-effort microphone device name.
        #[arg(long)]
        device: Option<String>,
        /// Replay a local audio file through the live pipeline (WAV/MP3/MP4/M4A/WEBM/FLAC/OGG).
        ///
        /// Near-real-time pacing means one hour of audio takes roughly one hour of wall-clock time.
        /// OpenASR feeds fixed-duration frames from this file instead of capturing from microphone.
        #[arg(hide_short_help = true, long)]
        input_file: Option<PathBuf>,
        /// Model id from the registry.
        #[arg(long, short = 'm', env = "OPENASR_MODEL")]
        model: Option<String>,
        /// Transcription backend: mock or native.
        #[arg(long, value_parser = parse_backend_kind, hide = true)]
        backend: Option<BackendKind>,
        /// Local `.oasr` runtime pack file for native backend live transcription.
        #[arg(hide_short_help = true, long)]
        model_pack: Option<PathBuf>,
        /// Output format: text or jsonl.
        #[arg(long, default_value = "text", value_parser = live::parse_live_output_format)]
        format: live::LiveOutputFormat,
        /// Stop after this many seconds.
        #[arg(long)]
        max_seconds: Option<u64>,
        /// Stop after this many completed utterances.
        #[arg(hide_short_help = true, long)]
        max_utterances: Option<usize>,
        /// Realtime frame duration in milliseconds: 10, 20, or 30.
        #[arg(hide_short_help = true, long, default_value_t = 20)]
        frame_duration_ms: u32,
        /// Required speech duration before VAD starts an utterance.
        #[arg(hide_short_help = true, long)]
        speech_start_ms: Option<u32>,
        /// Required silence duration before VAD closes an utterance.
        #[arg(hide_short_help = true, long)]
        speech_stop_ms: Option<u32>,
        /// Audio kept before VAD speech start.
        #[arg(hide_short_help = true, long)]
        pre_roll_ms: Option<u32>,
        /// Maximum utterance duration before forced close.
        #[arg(hide_short_help = true, long)]
        max_utterance_ms: Option<u32>,
        /// Initial no-speech timeout.
        #[arg(hide_short_help = true, long)]
        no_speech_timeout_ms: Option<u32>,
        /// Energy threshold for the MVP VAD.
        #[arg(hide_short_help = true, long)]
        energy_threshold: Option<f32>,
        /// Minimum interval between partial snapshot emissions.
        #[arg(hide_short_help = true, long)]
        partial_interval_ms: Option<u64>,
        /// Sliding-window duration for partial snapshot audio.
        #[arg(hide_short_help = true, long)]
        partial_window_ms: Option<u32>,
        /// Save finalized live transcript history at session end.
        ///
        /// Extension controls export format: .txt, .json, .md, .srt, or .vtt.
        #[arg(long)]
        save: Option<PathBuf>,
        /// Join finalized caption segments into one paragraph when exporting with --save.
        #[arg(hide_short_help = true, long)]
        save_join_segments: bool,
        /// Suggest a conservative title from transcript text when exporting with --save.
        #[arg(hide_short_help = true, long)]
        save_suggest_title: bool,
        /// Update this local text file for OBS Text Source "Read from file" prototype.
        #[arg(long)]
        obs_text_file: Option<PathBuf>,
        /// Max finalized/revised lines to keep in OBS text file updates.
        #[arg(hide_short_help = true, long)]
        obs_max_lines: Option<usize>,
        /// Clear OBS text file on live session start.
        #[arg(hide_short_help = true, long)]
        obs_clear_on_start: bool,
        /// Clear OBS text file on live session stop.
        #[arg(hide_short_help = true, long)]
        obs_clear_on_stop: bool,
        /// Write a local Markdown live session note prototype on stop.
        #[arg(long)]
        markdown_note: Option<PathBuf>,
        /// Append Markdown session note content instead of replacing the file.
        #[arg(hide_short_help = true, long)]
        markdown_append: bool,
        /// Override Markdown session note title.
        #[arg(hide_short_help = true, long)]
        markdown_title: Option<String>,
        /// Suggest a conservative Markdown note title from transcript text.
        #[arg(hide_short_help = true, long)]
        markdown_suggest_title: bool,
        /// Accepted for consistency; live temp WAV utterances normally do not require ffmpeg.
        #[arg(hide_short_help = true, long)]
        ffmpeg_bin: Option<PathBuf>,
        /// Approve missing model and capability downloads without prompting
        /// (also set by OPENASR_ASSUME_YES).
        #[arg(long, short = 'y')]
        yes: bool,
        /// Never download: fail closed if the resolved model is not installed
        /// (also set by OPENASR_OFFLINE).
        #[arg(long, visible_alias = "no-pull")]
        offline: bool,
    },
    /// Start the OpenAI-compatible API server.
    ///
    /// Defaults to local HTTP on 127.0.0.1:8080 (a fixed, predictable port so
    /// scripts and coding agents can rely on it). Loopback callers are trusted
    /// by default (no key required); once an API key exists (`openasr apikey
    /// create`) loopback requests must send it too. Non-loopback remote
    /// serving must always use HTTPS/WSS and pairing auth, regardless of API
    /// keys.
    Serve {
        /// Address to bind.
        #[arg(long, default_value = "127.0.0.1:8080", env = "OPENASR_ADDR")]
        addr: SocketAddr,
        /// Serve HTTPS/WSS with a generated self-signed certificate; required for non-loopback remote serving.
        #[arg(long)]
        tls_self_signed: bool,
        /// Subject alternative name for the generated self-signed certificate.
        #[arg(long = "tls-san")]
        tls_sans: Vec<String>,
        /// Environment variable containing the pairing administrator token for remote device approval.
        #[arg(long)]
        pairing_admin_token_env: Option<String>,
        /// Owner-only file holding the pairing administrator token. Created
        /// with a random token if missing. When this flag is set, a non-empty
        /// `$OPENASR_PAIRING_ADMIN_TOKEN` is used instead of the file.
        #[arg(long, value_name = "PATH")]
        pairing_admin_token_file: Option<PathBuf>,
        /// Model id from the registry.
        #[arg(long, env = "OPENASR_MODEL")]
        model: Option<String>,
        /// Server transcription backend: mock or native.
        #[arg(long, value_parser = parse_backend_kind, hide = true)]
        backend: Option<BackendKind>,
        /// Path to an existing ffmpeg binary for preparing recognized non-WAV uploads.
        #[arg(long)]
        ffmpeg_bin: Option<PathBuf>,
        /// Local `.oasr` runtime pack file for native backend transcription.
        #[arg(long)]
        model_pack: Option<PathBuf>,
        /// Start without binding a model, even if a configured default is installed.
        #[arg(long, conflicts_with_all = ["model", "model_pack"])]
        no_model: bool,
        /// Maximum admitted native sessions for one resolved model. `1` keeps
        /// offline decoding serial; eligible direct-GPU families batch admitted
        /// jobs internally up to width 8, while larger values continue in
        /// multiple batches. Keep the default unless the host has capacity.
        #[arg(
            long,
            env = "OPENASR_MAX_NATIVE_SESSIONS_PER_MODEL",
            default_value_t = NonZeroUsize::new(1).expect("one is non-zero")
        )]
        max_native_sessions_per_model: NonZeroUsize,
        /// Pid of the process that launched this daemon (e.g. a desktop app's
        /// supervisor). While set, this process watches that pid and exits
        /// shortly after it disappears -- including an ungraceful death (a
        /// SIGKILL, a crash, a Force Quit/End Task) that never reaches the
        /// supervisor's normal stop/shutdown path and would otherwise leave
        /// this daemon running forever as an orphan. Internal launch detail,
        /// not meant for interactive use.
        #[arg(long, hide = true)]
        parent_pid: Option<u32>,
    },
    /// Emit a machine-readable short-audio audit receipt (tooling / C-class gate).
    ///
    /// Explicit subcommand  -  not part of the default `transcribe` user path.
    BenchReceipt {
        #[command(subcommand)]
        command: BenchReceiptCommand,
    },
    /// Manage local API keys for `openasr serve` (`Authorization: Bearer
    /// <key>`). Loopback callers need no key by default; creating one forces
    /// every loopback request to present it too. Only a key's hash is
    /// persisted -- the plaintext is shown once, at creation.
    Apikey {
        #[command(subcommand)]
        command: ApiKeyCommand,
    },
}

const GPU_PROVIDERS: [&str; 3] = ["cuda", "hip", "vulkan"];

#[derive(Debug, Subcommand)]
pub(crate) enum BackendCommand {
    /// Show host support and the saved selection, without loading the plugin
    Status,
    /// Check target, activation eligibility and missing bytes. Does not install files
    Plan {
        #[arg(value_parser = GPU_PROVIDERS)]
        provider: String,
        /// Update the signed catalog from the configured source before planning
        #[arg(long)]
        refresh: bool,
    },
    /// Accept exactly one current plan. Keeps the existing selection unless --enable is set
    Install {
        #[arg(value_parser = GPU_PROVIDERS)]
        provider: String,
        /// Identifier returned by `openasr backend plan` after reviewing the download
        #[arg(long)]
        plan_id: String,
        /// Verify the plugin and select it for subsequent CLI processes
        #[arg(long)]
        enable: bool,
        /// Consent to an offline CPU/GPU check with a bundled sample and an installed model
        #[arg(long)]
        allow_local_verification: bool,
    },
    /// Clear the saved CLI selection without removing any installed files
    Disable,
}

#[derive(Debug, Subcommand)]
pub(crate) enum BackendPluginCommand {
    /// Print the neutral-host ABI and current activation selector.
    Status {
        /// Enumerate adapters only for an explicit recommendation request.
        #[arg(long)]
        recommend: bool,
    },
    /// Check local GPU eligibility and required bytes without downloading.
    DescribeProvider {
        /// Allow a previous local HIP check to estimate the initial transfer.
        #[arg(long)]
        preview: bool,
        #[arg(value_parser = GPU_PROVIDERS)]
        provider: String,
    },
    /// Discover the live GPU target and install only its signed pack without
    /// changing the activation selector.
    PrepareProvider {
        #[arg(value_parser = GPU_PROVIDERS)]
        provider: String,
        /// Require the exact plan returned by describe-provider.
        #[arg(long)]
        plan_id: Option<String>,
        /// Explicitly allow a local trial for this exact download plan
        #[arg(long, requires = "plan_id")]
        allow_local_verification: bool,
    },
    /// Download and fully verify a signed-catalog pack without activating it.
    Install { backend_id: String },
    /// Live-probe and atomically activate an already installed pack.
    Activate { backend_id: String },
    /// Install, live-probe, and atomically activate one pack.
    InstallActivate { backend_id: String },
    /// Discover the current GPU target, install its signed pack, and activate
    /// it after live target proof.
    InstallActivateProvider {
        #[arg(value_parser = GPU_PROVIDERS)]
        provider: String,
    },
    /// Install and live-probe one exact inert candidate for an isolated,
    /// non-product qualification scope. Never writes `active.json`.
    #[command(name = "prepare-qualification", hide = true)]
    PrepareQualification {
        backend_id: String,
        /// Exact live capability target. Required for generic Vulkan artifacts;
        /// CUDA/HIP infer it from their one-target catalog entry.
        #[arg(long)]
        device_target: Option<String>,
        #[arg(long)]
        scope: String,
    },
    /// Delete the selector for one completed qualification scope.
    #[command(name = "clear-qualification", hide = true)]
    ClearQualification {
        #[arg(long)]
        scope: String,
    },
    /// Remove the optional GPU selector; bundled CPU remains.
    Deactivate,
    /// Reclaim replaced backend-pack generations and unreferenced vendor objects.
    /// Installed library packs stay until explicitly uninstalled.
    Gc {
        #[arg(long = "keep-backend-id")]
        keep_backend_ids: Vec<String>,
        #[arg(long, default_value_t = 7 * 24 * 60 * 60)]
        min_age_seconds: u64,
    },
    /// List installed optional GPU packs (library membership, not the active kernel).
    List,
    /// Delete one vendor's installed library pack. Refuses if that pack is in use.
    Uninstall {
        #[arg(value_parser = GPU_PROVIDERS)]
        provider: String,
    },
    /// Import an official GPU pack from a local file or folder. Does not activate.
    Import {
        #[arg(value_parser = GPU_PROVIDERS)]
        provider: String,
        path: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
// Clap owns this short-lived parse tree exactly once per process. Boxing an
// individual option solely to shrink the enum would complicate every command
// pattern without reducing resident runtime state.
#[allow(clippy::large_enum_variant)]
pub(crate) enum BenchReceiptCommand {
    /// Run one short-audio transcription and write `openasr.short-audio-receipt.v0` JSON.
    #[command(name = "short-audio")]
    ShortAudio {
        /// Model reference (`id` or `id:quant`), for example `funasr-nano:q4`.
        #[arg(long, short = 'm')]
        model: Option<String>,
        /// Short audio fixture path (WAV preferred).
        #[arg(long)]
        audio: PathBuf,
        /// Transcription backend: `native` (default) or `mock` (plumbing only).
        #[arg(long, default_value = "native", value_parser = parse_backend_kind)]
        backend: BackendKind,
        /// Device label recorded in the receipt and mapped to execution target:
        /// `cpu`, `metal`, `cuda`, `accelerated`, or `auto`.
        #[arg(long, default_value = "cpu")]
        device: String,
        /// Explicit local `.oasr` pack (native only).
        #[arg(long)]
        model_pack: Option<PathBuf>,
        /// Output receipt JSON path.
        #[arg(long, short = 'o')]
        out: PathBuf,
        /// Timed runs that contribute RTF samples (after warmup).
        #[arg(long, default_value_t = 1)]
        runs: usize,
        /// Untimed warmup passes before RTF sampling (marks receipt warm/populated).
        #[arg(long, default_value_t = 0)]
        warmup_runs: usize,
        /// 40-hex core commit. Defaults to OPENASR_BUILD_COMMIT or `git rev-parse HEAD`.
        #[arg(long)]
        core_commit: Option<String>,
        /// Gate scope label.
        #[arg(long, default_value = "short-audio-gate")]
        scope: String,
        /// Optional ffmpeg binary for non-WAV preparation.
        #[arg(long)]
        ffmpeg_bin: Option<PathBuf>,
        /// Write the request-scoped native token trace. This strict output is
        /// unavailable to mock runs and is produced only after a complete
        /// native candidate records execution facts.
        #[arg(long)]
        trace_out: Option<PathBuf>,
        /// Write the complete per-step f32 logits artifact. Requires
        /// `--trace-out` and a native FullLogits execution plan.
        #[arg(long, requires = "trace_out")]
        logits_out: Option<PathBuf>,
    },
    /// Validate one or more receipts with the core-owned release qualification
    /// predicate. This command does not approve a matrix cell; it only proves
    /// that the receipt is eligible to be consumed by the existing gate.
    #[command(name = "validate-qualification", hide = true)]
    ValidateQualification {
        /// Receipt JSON to validate. Repeat for every candidate receipt.
        #[arg(long, required = true)]
        receipt: Vec<PathBuf>,
    },
    /// Bind a native short-audio cold+reuse pair to formal evidence.v1.
    /// Generic `short-audio` remains evidence-free.
    #[command(name = "qualify-family", hide = true)]
    QualifyFamily {
        #[command(flatten)]
        args: Box<QualifyFamilyDecodeArgs>,
    },
}

#[derive(Debug, Subcommand)]
pub(crate) enum ApiKeyCommand {
    /// Create a new API key. Prints the plaintext key exactly once -- it is
    /// not recoverable afterward; only its hash is persisted.
    Create {
        /// Optional label to tell keys apart in `apikey list` (for example the
        /// agent or host it is issued to).
        #[arg(long)]
        name: Option<String>,
    },
    /// List issued API keys (id, name, creation time, key preview). Never
    /// prints a full key.
    List,
    /// Revoke (delete) an API key by id.
    Revoke {
        /// Key id, as printed by `apikey list` (e.g. key_1a2b3c4d5e6f7a8b).
        id: String,
    },
}

#[derive(Debug, Subcommand)]
pub(crate) enum ConfigCommand {
    /// Print saved OpenASR config.
    List,
    /// Print one saved config value.
    Get { key: String },
    /// Save one config value.
    Set { key: String, value: String },
    /// Remove one saved config value.
    Unset { key: String },
    /// Preserve a corrupt V2 default record and reset it to a checksummed Unset.
    #[command(name = "recover-default")]
    RecoverDefault,
}

#[derive(Debug, Subcommand)]
pub(crate) enum ModelPackCommand {
    /// Build a local runtime pack (`.oasr`) from model source weights.
    ///
    /// Boxed: `ImportCommand` carries every family's import arguments and dwarfs
    /// the store-maintenance variants beside it.
    Import {
        #[command(subcommand)]
        command: Box<ImportCommand>,
    },
    /// Re-hash every installed pack and report any that is missing or corrupt.
    Verify,
    /// Run the exact install-time preflight a client applies to a downloaded
    /// pack: structural GGUF scan + the `.oasr` v1 required-metadata gate
    /// (`openasr.package.version = "1"`) + runtime-source validation + the
    /// family runtime contract. Fail-closed gate for packs about to ship.
    Preflight {
        /// Path to a local `.oasr` pack file.
        path: PathBuf,
        /// Copy into this new destination and verify the staged bytes. The
        /// destination is never overwritten and is sealed read-only on success.
        #[arg(long)]
        stage: Option<PathBuf>,
        /// Emit the versioned verification receipt as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Audit a pack's tensor quantization against the current policy: every
    /// family-specific semantic precision floor plus, when `--quant` names
    /// the tier the pack claims, the declared-tier ceiling. Reads only the GGUF
    /// header, so it also works on published, remotely-hosted packs via an
    /// HTTP `Range` prefix fetch -- no source weights, no download, no
    /// inference.
    #[command(name = "audit-quant")]
    AuditQuant {
        /// Local `.oasr` pack path, or an http(s) URL of a published pack file.
        target: String,
        /// The quant tier the pack claims (enables the ceiling check).
        #[arg(long, value_enum)]
        quant: Option<AuditQuantTier>,
    },
    /// Requantize an ASR pack through the shared Rust/ggml K-quant seam.
    ///
    /// The source is verified before any tensor is read and the output is
    /// sealed and verified before this command succeeds.  v1 intentionally
    /// exposes only `q4-k`; other target tiers remain importer-owned until
    /// their exact policy and proof contract are designed.
    Requant {
        /// Source `.oasr` pack to verify and transform.
        source: PathBuf,
        /// New `.oasr` pack path.  It must not already exist.
        output: PathBuf,
        /// Target quantization.  The only supported value is `q4-k`.
        #[arg(long, value_enum)]
        quant: RequantTarget,
    },
    /// Show where model-pack storage space has gone and how much is reclaimable.
    Usage,
    /// Reclaim abandoned model-pack storage (unreferenced content and dead
    /// installer scratch files). Installed models are never touched.
    Gc {
        /// Report what would be reclaimed without deleting anything.
        #[arg(long)]
        dry_run: bool,
    },
}

/// The quant tier a pack claims, for `model-pack audit-quant --quant`.
/// Mirrors `openasr_core::models::pack_quant::PackQuant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum AuditQuantTier {
    Fp16,
    Q8_0,
    Q3_K,
    Q4_K,
}

/// Target tier exposed by the generic post-build requant seam.
///
/// Keep this separate from [`AuditQuantTier`]: the audit command accepts the
/// complete set of declared tiers, while the writer currently has one and only
/// one mathematically implemented target.  A future writer target must be
/// added explicitly here rather than being accepted by a broad parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum RequantTarget {
    #[value(name = "q4-k")]
    Q4K,
}

impl RequantTarget {
    pub(crate) fn to_pack_quant(self) -> openasr_core::models::pack_quant::PackQuant {
        openasr_core::models::pack_quant::PackQuant::Q4_K
    }
}

impl AuditQuantTier {
    pub(crate) fn to_pack_quant(self) -> openasr_core::models::pack_quant::PackQuant {
        use openasr_core::models::pack_quant::PackQuant;
        match self {
            Self::Fp16 => PackQuant::Fp16,
            Self::Q8_0 => PackQuant::Q8_0,
            Self::Q3_K => PackQuant::Q3_K,
            Self::Q4_K => PackQuant::Q4_K,
        }
    }
}

#[derive(Debug, Subcommand)]
pub(crate) enum ImportCommand {
    /// Whisper HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "whisper")]
    Whisper {
        /// Source directory containing config.json, tokenizer.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Package id written to manifest.package.id.
        #[arg(long)]
        package_id: String,
        /// Optional package variant written to manifest.package.variant.
        #[arg(long)]
        package_variant: Option<String>,
        /// Model language written to manifest.model.language.
        #[arg(long, default_value = "en")]
        model_language: String,
        /// Source name written to provenance.source_name.
        #[arg(long, default_value = "openai/whisper")]
        source_name: String,
        /// Source revision written to provenance.source_revision.
        #[arg(long)]
        source_revision: String,
        /// License name written to manifest.license.name.
        #[arg(long, default_value = "MIT")]
        license_name: String,
        /// License source URL/path written to manifest.license.source.
        #[arg(
            long,
            default_value = "https://github.com/openai/whisper/blob/main/LICENSE"
        )]
        license_source: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportWhisperQuantization::Fp16)]
        quantization: ImportWhisperQuantization,
    },
    /// Import one local Qwen ASR HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "qwen")]
    Qwen {
        /// Source directory containing config.json, tokenizer artifacts, and one or more *.safetensors files.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Package id written to manifest.package.id.
        #[arg(long)]
        package_id: String,
        /// Optional package variant written to manifest.package.variant.
        #[arg(long)]
        package_variant: Option<String>,
        /// Source name written to provenance.source_name.
        #[arg(long, default_value = "Qwen/Qwen3-ASR")]
        source_name: String,
        /// Source revision written to provenance.source_revision.
        #[arg(long)]
        source_revision: String,
        /// License name written to manifest.license.name.
        #[arg(long, default_value = "Apache-2.0")]
        license_name: String,
        /// License source URL/path written to manifest.license.source.
        #[arg(long)]
        license_source: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportQwen3AsrQuantization::Fp16)]
        quantization: ImportQwen3AsrQuantization,
    },
    /// Import one local Cohere Transcribe HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "cohere")]
    Cohere {
        /// Source directory containing config.json, tokenizer.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Package id written to manifest.package.id.
        #[arg(long)]
        package_id: String,
        /// Optional package variant written to manifest.package.variant.
        #[arg(long)]
        package_variant: Option<String>,
        /// Source name written to provenance.source_name.
        #[arg(long, default_value = "CohereLabs/cohere-transcribe-03-2026")]
        source_name: String,
        /// Source revision written to provenance.source_revision.
        #[arg(long)]
        source_revision: String,
        /// License name written to manifest.license.name.
        #[arg(long, default_value = "Cohere Community License")]
        license_name: String,
        /// License source URL/path written to manifest.license.source.
        #[arg(long)]
        license_source: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportCohereQuantization::Fp16)]
        quantization: ImportCohereQuantization,
    },
    /// Build a local Cohere Transcribe 2 or Transcribe 2 Nano runtime pack.
    #[command(name = "cohere-v2")]
    CohereV2 {
        /// Directory containing the official checkpoint, tokenizer, and processor configuration.
        source_root: PathBuf,
        /// Destination .oasr file.
        output_root: PathBuf,
        /// Package id of this checkpoint.
        #[arg(long)]
        package_id: String,
        #[arg(long)]
        package_variant: Option<String>,
        /// Upstream repository for this checkpoint (CohereLabs/cohere-transcribe-2.0 or its -nano variant).
        #[arg(long)]
        source_name: String,
        #[arg(long)]
        source_revision: String,
        #[arg(long, default_value = "Apache-2.0")]
        license_name: String,
        #[arg(long)]
        license_source: String,
        #[arg(long,value_enum,default_value_t = ImportCohereV2Quantization::Fp16)]
        quantization: ImportCohereV2Quantization,
    },
    /// Import one local Parakeet-CTC (NVIDIA FastConformer-CTC) HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "parakeet-ctc")]
    ParakeetCtc {
        /// Source directory containing config.json, tokenizer.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (depthwise convs always stay f16).
        #[arg(long, value_enum, default_value_t = ImportParakeetQuantization::Fp16)]
        quantization: ImportParakeetQuantization,
    },
    /// Import one local Parakeet-TDT (NVIDIA FastConformer Token-and-Duration Transducer) HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "parakeet-tdt")]
    ParakeetTdt {
        /// Source directory containing config.json, tokenizer.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (predictor/joint host tensors stay f16/f32).
        #[arg(long, value_enum, default_value_t = ImportParakeetQuantization::Fp16)]
        quantization: ImportParakeetQuantization,
    },
    /// Import one local GigaAM-v4 CTC or RNN-T source directory into one runtime pack file (`.oasr`).
    #[command(name = "gigaam")]
    Gigaam {
        /// Source directory containing config.json and model.safetensors; RNN-T also requires raw_tokenizer.model and e2e_tokenizer.model.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportParakeetQuantization::Fp16)]
        quantization: ImportParakeetQuantization,
    },
    /// Import one local Nemotron 3.5 Streaming RNNT HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "nemotron-streaming")]
    NemotronStreaming {
        /// Source directory containing config.json, processor_config.json, tokenizer.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (Q4_K keeps predictor and joint matrices at Q8_0).
        #[arg(long, value_enum, default_value_t = ImportParakeetQuantization::Fp16)]
        quantization: ImportParakeetQuantization,
    },
    /// Import one local Dolphin (WeNet E-Branchformer CTC + attention) source directory into one runtime pack file (`.oasr`).
    #[command(name = "dolphin")]
    Dolphin {
        /// Source directory containing full.safetensors (exported state dict, global_cmvn folded in) and units.txt.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (context_module/CMVN/mel filterbank always stay f32).
        #[arg(long, value_enum, default_value_t = ImportDolphinQuantization::Fp16)]
        quantization: ImportDolphinQuantization,
        /// Decode-prefix scheme the checkpoint's vocab uses: `cn-dialect` (fixed `<zh>` language token, small.cn/cn-dialect-base) or `multilingual` (per-code `<lang>` + `<region>`, dolphin-small/dolphin-base). REQUIRED: there is no default -- a missing scheme once silently built a multilingual checkpoint with the cn-dialect prefix.
        #[arg(long, value_enum)]
        language_scheme: ImportDolphinLanguageScheme,
    },
    /// Import one local SenseVoiceSmall (FunASR SAN-M/CTC) source directory into one runtime pack file (`.oasr`).
    #[command(name = "sensevoice")]
    Sensevoice {
        /// Source directory containing model.safetensors (from pt_to_safetensors.py), am.mvn, config.yaml, and the SentencePiece bpe model.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (FSMN kernels/norms always stay f32).
        #[arg(long, value_enum, default_value_t = ImportSensevoiceQuantization::Fp16)]
        quantization: ImportSensevoiceQuantization,
    },
    /// Import one local FireRedASR-AED (Conformer encoder + Transformer decoder AED) source directory into one runtime pack file (`.oasr`).
    #[command(name = "firered-aed")]
    FireredAed {
        /// Source directory containing model.safetensors (from pt_to_safetensors.py), dict.txt, and cmvn.txt.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (conv kernels/norms/CMVN always stay f16/f32).
        #[arg(long, value_enum, default_value_t = ImportFireredAedQuantization::Fp16)]
        quantization: ImportFireredAedQuantization,
    },
    /// Import one local FireRedASR2-LLM (Conformer encoder + Adapter + LoRA-merged Qwen2-7B-Instruct) source into one runtime pack file (`.oasr`).
    /// The resulting pack is runnable by `openasr transcribe`: the family has
    /// a dedicated ggml executor and decode policy built on the shared
    /// greedy seq2seq decode driver.
    #[command(name = "firered-llm")]
    FireredLlm {
        /// Directory containing model.safetensors (pt_to_safetensors.py output over model.pth.tar's model_state_dict) and cmvn.txt (firered_llm_cmvn_ark_to_txt.py output).
        encoder_adapter_source_root: PathBuf,
        /// The LoRA-merged Qwen2 safetensors file (firered_llm_merge_lora.py's --out).
        qwen2_merged_safetensors_path: PathBuf,
        /// Directory containing the official Qwen2-7B-Instruct config.json, vocab.json, merges.txt, and tokenizer_config.json.
        qwen2_metadata_source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (encoder conv kernels/norms/CMVN and LLM biases/norms always stay f16/f32).
        #[arg(long, value_enum, default_value_t = ImportFireredLlmQuantization::Fp16)]
        quantization: ImportFireredLlmQuantization,
    },
    /// Import a local FireRedPunc (chinese-lert-base BERT + 5-class head) source into one punctuation runtime pack file (`.oasr`).
    #[command(name = "firered-punc")]
    FireredPunc {
        /// Source F32 model.safetensors (from pt_to_safetensors.py of model.pth.tar).
        source_safetensors: PathBuf,
        /// Upstream WordPiece vocab.txt (21128 lines).
        vocab_txt: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_pack: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long, default_value = "firered-punc")]
        package_id: String,
        /// Source name written to openasr.source.name.
        #[arg(long, default_value = "FireRedTeam/FireRedPunc")]
        source_name: String,
        /// Source revision written to openasr.source.revision.
        #[arg(long, default_value = "main")]
        source_revision: String,
        /// License name written to openasr.license.name.
        #[arg(long, default_value = "Apache-2.0")]
        license_name: String,
        /// License/source URL written to openasr.license.source.
        #[arg(long, default_value = "https://huggingface.co/FireRedTeam/FireRedPunc")]
        license_source: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (1D biases/norms always stay f16).
        #[arg(long, value_enum, default_value_t = ImportFireredPuncQuantization::Fp16)]
        quantization: ImportFireredPuncQuantization,
    },
    /// Import one local X-ASR Zipformer2 transducer source directory into one runtime pack file (`.oasr`).
    #[command(name = "xasr-zipformer")]
    XasrZipformer {
        /// Source directory containing config.json, tokens.txt, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportXasrZipformerQuantization::Fp16)]
        quantization: ImportXasrZipformerQuantization,
    },
    /// Import one local wav2vec2-CTC (facebook/wav2vec2-*) HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "wav2vec2-ctc")]
    Wav2Vec2Ctc {
        /// Source directory containing config.json, vocab.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (conv kernels always stay f16).
        #[arg(long, value_enum, default_value_t = ImportWav2Vec2Quantization::Q4_K)]
        quantization: ImportWav2Vec2Quantization,
    },
    /// Import one local facebook/s2t-small-librispeech-asr HF-style source directory (config.json, preprocessor_config.json, vocab.json, model.safetensors) into one runtime pack file (`.oasr`).
    #[command(name = "s2t")]
    S2t {
        /// Source directory containing config.json, preprocessor_config.json, vocab.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (conv kernels and position tables stay f16/f32).
        #[arg(long, value_enum, default_value_t = ImportS2tQuantization::Fp16)]
        quantization: ImportS2tQuantization,
    },
    /// Import one local UsefulSensors Moonshine HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "moonshine")]
    Moonshine {
        /// Source directory containing config.json, tokenizer.json, and model.safetensors.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Package id written to manifest.package.id.
        #[arg(long)]
        package_id: String,
        /// Optional package variant written to manifest.package.variant.
        #[arg(long)]
        package_variant: Option<String>,
        /// Source name written to provenance.source_name.
        #[arg(long, default_value = "UsefulSensors/moonshine-tiny")]
        source_name: String,
        /// Source revision written to provenance.source_revision.
        #[arg(long, default_value = "main")]
        source_revision: String,
        /// License name written to manifest.license.name.
        #[arg(long, default_value = "MIT")]
        license_name: String,
        /// License source URL/path written to manifest.license.source.
        #[arg(
            long,
            default_value = "https://huggingface.co/UsefulSensors/moonshine-tiny"
        )]
        license_source: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportMoonshineQuantization::Fp16)]
        quantization: ImportMoonshineQuantization,
    },
    /// Import a local pyannote segmentation-3.0 safetensors into one diarization runtime pack (`.oasr`).
    #[command(name = "pyannote")]
    Pyannote {
        /// Source pyannote-seg safetensors weight file (pyannote_seg.safetensors).
        source_safetensors: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
    },
    /// Import one local Qwen3-ForcedAligner HF-style source directory into one runtime pack file (`.oasr`).
    ///
    /// Shares its thinker (audio encoder + LM) tensor layout byte-for-byte
    /// with qwen3-asr; only the final head differs (an independent
    /// timestamp-bin classification head instead of the tied lm_head).
    #[command(name = "qwen-forced-aligner")]
    QwenForcedAligner {
        /// Source directory containing config.json, tokenizer artifacts, and one or more *.safetensors files.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Optional package variant written to manifest.package.variant.
        #[arg(long)]
        package_variant: Option<String>,
        /// Source name written to provenance.source_name.
        #[arg(long, default_value = "Qwen/Qwen3-ForcedAligner-0.6B")]
        source_name: String,
        /// Source revision written to provenance.source_revision.
        #[arg(long)]
        source_revision: String,
        /// License name written to manifest.license.name.
        #[arg(long, default_value = "Apache-2.0")]
        license_name: String,
        /// License source URL/path written to manifest.license.source.
        #[arg(long)]
        license_source: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportQwenForcedAlignerQuantization::Fp16)]
        quantization: ImportQwenForcedAlignerQuantization,
    },
    /// Import one local MOSS-Transcribe-Diarize HF-style source directory into one runtime pack file (`.oasr`).
    #[command(name = "moss")]
    Moss {
        /// Source directory containing config.json, safetensors shard(s), vocab.json, merges.txt, and tokenizer.json.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output.
        #[arg(long, value_enum, default_value_t = ImportMossQuantization::Fp16)]
        quantization: ImportMossQuantization,
    },
    /// Import one local Fun-ASR-Nano-2512 (FunASR SAN-M/DFSMN encoder + adaptor + stock Qwen3-0.6B decoder) source directory into one runtime pack file (`.oasr`).
    #[command(name = "funasr-nano")]
    FunasrNano {
        /// Source directory containing model.safetensors + funasr_nano_meta.json (from funasr_nano_pt_to_safetensors.py) and the stock Qwen3-0.6B tokenizer dir.
        source_root: PathBuf,
        /// Output path for one runtime pack file (`.oasr`).
        output_root: PathBuf,
        /// Model id written to pack metadata (openasr.model.id).
        #[arg(long)]
        package_id: String,
        /// Runtime tensor quantization for GGUF-backed `.oasr` output (FSMN kernels/norms always stay f32; the encoder half keeps the Q8_0 floor).
        #[arg(long, value_enum, default_value_t = ImportFunasrNanoQuantization::Fp16)]
        quantization: ImportFunasrNanoQuantization,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum NativeSegmentMode {
    Off,
    Auto,
    Fixed,
    Energy,
    Vad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportWhisperQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportQwen3AsrQuantization {
    Fp16,
    Q8_0,
    Q3_K,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportQwenForcedAlignerQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportCohereQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ImportCohereV2Quantization {
    Fp16,
    #[value(name = "q8_0", alias = "q8-0")]
    Q8,
    #[value(name = "q4_k", alias = "q4-k")]
    Q4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportParakeetQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportSensevoiceQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportDolphinQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportFunasrNanoQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportFireredAedQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportFireredLlmQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportFireredPuncQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

/// Which decode-prefix scheme the checkpoint's vocab uses. The argument is
/// required at the CLI layer: picking the wrong scheme silently produces a
/// pack that decodes garbage language tokens (the q4_k-era incident), so the
/// caller must state it explicitly. `cn-dialect` matches the `small.cn` /
/// `cn-dialect-base` checkpoints (fixed `<zh>` language token); `multilingual`
/// matches `dolphin-small` / `dolphin-base`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ImportDolphinLanguageScheme {
    CnDialect,
    Multilingual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportXasrZipformerQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportWav2Vec2Quantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportS2tQuantization {
    Fp16,
    #[value(name = "q8_0", alias = "q8-0")]
    Q8_0,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportMoonshineQuantization {
    Fp16,
    Q8_0,
    Q4_K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[allow(non_camel_case_types)]
pub(crate) enum ImportMossQuantization {
    Fp16,
    Q8_0,
    Q3_K,
    Q4_K,
}

fn parse_speaker_segmenter(
    value: &str,
) -> Result<openasr_core::config::VoiceIdSegmenterPreference, String> {
    serde_json::from_value(serde_json::Value::String(value.to_owned())).map_err(|e| e.to_string())
}
