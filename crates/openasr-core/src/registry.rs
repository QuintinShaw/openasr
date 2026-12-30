use std::{
    cmp::Ordering,
    collections::BTreeMap,
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    sync::mpsc,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    atomic_file,
    backend_distribution::{BACKEND_HOST_ABI_SCHEMA_VERSION, BackendHostAbi},
    catalog_security,
    catalog_series::{CatalogSeriesSpec, catalog_series_spec},
    config::DEFAULT_MODEL_ID,
    http, transport,
};

mod execution_approvals;
mod resolution;
mod validation;

pub use execution_approvals::{
    CATALOG_EXECUTION_APPROVAL_SCHEMA_VERSION, CatalogExecutionActivationMode,
    CatalogExecutionApprovalCell, CatalogExecutionApprovalDecision, CatalogExecutionApprovalSet,
    CatalogExecutionCaptureMode, CatalogExecutionOutputPlan, CatalogExecutionPlacement,
    CatalogExecutionProvider, CatalogExecutionReuseMode, CatalogExecutionSchedulerMode,
};

const DEFAULT_CATALOG_URL: &str = "https://catalog.openasr.org/v1/catalog.json";
const SUPPORTED_CATALOG_SCHEMA_VERSION: u32 = 1;
// Single source of truth for the canonical Hugging Face host: the same constant
// the transport-rewrite layer keys off (`http::HUGGING_FACE_HOST`), so the host
// we build weight URLs against and the host the catalog endpoint rewrites away
// from can never drift apart.
const HUGGING_FACE_BASE_URL: &str = crate::http::HUGGING_FACE_HOST;
const CATALOG_HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const CATALOG_HTTP_TIMEOUT: Duration = Duration::from_secs(60);
pub const CATALOG_FEATURE_SPEAKER_DIARIZATION: &str = "speaker-diarization";
const CATALOG_SPEAKER_EMBEDDER_REDIMNET_ID: &str = "redimnet2-b6-cn";
/// Capability-pack feature key for the optional forced-alignment word-timestamp
/// refinement tier (`--word-timestamps=aligned`). Mirrors
/// `CATALOG_FEATURE_SPEAKER_DIARIZATION`'s role as the shared vocabulary
/// between the catalog and the CLI/server opt-in wiring.
pub const CATALOG_FEATURE_WORD_TIMESTAMPS: &str = "word-timestamps";
/// Capability-pack feature key for the optional punctuation-restoration
/// post-processing stage (restores Chinese full-width marks on an unpunctuated
/// family's transcript). Mirrors `CATALOG_FEATURE_SPEAKER_DIARIZATION` /
/// `CATALOG_FEATURE_WORD_TIMESTAMPS` as the shared catalog<->runtime vocabulary
/// for an opt-in capability pack.
pub const CATALOG_FEATURE_PUNCTUATION: &str = "punctuation";
// Soft-disabled for the initial public release lane. The ModelScope URL
// validation block below stays in place so re-enabling is a one-switch decision.
const MODELSCOPE_CATALOG_MIRRORS_ENABLED: bool = false;

/// The signed **public** catalog projection compiled into the binary — the
/// last-resort offline fallback (see [`load_embedded_signed_catalog`]) so a device
/// that has never been online still shows the model list. This is
/// `catalog.public.json` (the `public:true` models only — the same signed artifact
/// served on catalog.openasr.org), NOT the full `catalog.json` (which also carries
/// staged `public:false` entries): no unreleased model metadata ships in the
/// binary. The path reaches the repo-root `model-registry/`: this crate is
/// workspace-only by design (built as part of the OpenASR binary, never published
/// standalone), so the out-of-crate `include_str!` is intentional.
const EMBEDDED_CATALOG_JSON: &str = include_str!("../../../model-registry/catalog.public.json");
const EMBEDDED_CATALOG_SIGNATURE_JSON: &str =
    include_str!("../../../model-registry/catalog.public.signature.json");

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCard {
    pub id: String,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub default_variant: Option<String>,
    #[serde(default)]
    pub variant: Option<ModelVariantMetadata>,
    pub display_name: String,
    #[serde(default = "default_model_backend")]
    pub backend: String,
    #[serde(default = "default_model_task")]
    pub task: String,
    pub languages: Vec<String>,
    pub size: String,
    #[serde(default = "default_model_recommended_hardware")]
    pub recommended_hardware: String,
    pub license: String,
    #[serde(default = "default_model_features")]
    pub features: Vec<String>,
    #[serde(default = "default_model_quality_profile")]
    pub quality_profile: String,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelVariantMetadata {
    #[serde(default = "default_model_variant_tag")]
    pub tag: String,
    #[serde(default = "default_model_variant_format")]
    pub format: String,
    #[serde(default)]
    pub quantization: Option<String>,
    #[serde(default = "default_model_variant_role")]
    pub role: Option<String>,
}

fn default_model_backend() -> String {
    "native".to_string()
}

fn default_model_task() -> String {
    "transcription".to_string()
}

fn default_model_recommended_hardware() -> String {
    "CPU or Apple Silicon".to_string()
}

fn default_model_features() -> Vec<String> {
    vec!["transcription".to_string()]
}

fn default_model_quality_profile() -> String {
    "published-oasr".to_string()
}

fn default_model_variant_format() -> String {
    "oasr".to_string()
}

fn default_model_variant_tag() -> String {
    "published".to_string()
}

fn default_model_variant_role() -> Option<String> {
    Some("default".to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    pub family: String,
    pub tag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel<'a> {
    pub card: &'a ModelCard,
    pub requested: String,
    pub resolved_id: String,
    pub family: String,
    pub tag: Option<String>,
    pub is_default_variant: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeModelRefSource {
    Catalog,
    Registry,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRuntimeModelRef<'a> {
    pub card: Option<&'a ModelCard>,
    pub requested: String,
    pub model_id: String,
    pub quant: Option<String>,
    pub runtime_model_id: String,
    pub pull: Option<String>,
    pub source: RuntimeModelRefSource,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub schema_version: u32,
    pub generated_at: String,
    pub catalog_url: String,
    pub models: Vec<CatalogModel>,
    /// Downloadable GPU backend plugin packs (HIP / Vulkan / CUDA). A top-level
    /// array authored from day one (design D7), distinct from `models[]`. Absent
    /// in the catalog until the packs land (Phases 3-4); `skip_serializing_if`
    /// keeps the signed catalog byte-identical while empty so the signature and
    /// drift gates stay green.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backends: Vec<CatalogBackend>,
    /// Signed exact-cell runtime approvals. Qualification manifests never enter
    /// this field: absence means no optional provider capability can be minted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_approvals: Option<CatalogExecutionApprovalSet>,
    /// Curated display labels for language/dialect recognition codes, keyed by
    /// the exact code a model advertises in `languages` (e.g. `zh-sichuan`).
    /// Carried as signed catalog DATA so app surfaces -- including the web app,
    /// which has no `@openasr/shared` dependency -- can render an advertised code
    /// without re-deriving its name. The single source of truth is
    /// `crate::models::language::language_display_label`; a drift test pins the
    /// emitted map back to it (like the canonical quant-tag contract) so Rust and
    /// the catalog cannot disagree. `skip_serializing_if` keeps a label-less
    /// catalog byte-identical while empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub language_labels: BTreeMap<String, CatalogLanguageLabel>,
}

/// A localized display label for one language/dialect recognition code in the
/// signed catalog's `language_labels` map. Mirrors
/// `crate::models::language::LanguageDisplayLabel` on the wire (English plus a
/// Simplified-Chinese `zh-CN` name) and is pinned to it by a drift test.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogLanguageLabel {
    pub en: String,
    #[serde(rename = "zh-CN")]
    pub zh_cn: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    #[serde(default)]
    pub kind: CatalogModelKind,
    #[serde(default)]
    pub capability: Option<CatalogCapability>,
    #[serde(default)]
    pub experimental: bool,
    pub display_name: String,
    pub family: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub pull_alias: Option<String>,
    pub size: String,
    pub languages: Vec<String>,
    // Per-model source-language parameter policy, mirroring the resolved
    // `LanguageMode` core dispatches on for this family (see
    // crate::models::language::LanguageMode and
    // crate::models::ggml_family_adapter::LanguageFamilyHint). Derived at
    // catalog-authoring time (tooling/publish-model/scripts/_catalog.py's
    // `language_mode_for_model`) from the model's family (Whisper: from its
    // resolved `languages`), not guessed per release. Absent for kinds core has
    // no source-language axis for (translation-model, capability-pack) -- old
    // clients and packs predating this field also parse fine via the default.
    #[serde(default)]
    pub language_mode: Option<CatalogLanguageMode>,
    // The language conditioned/reported when no explicit selection is made:
    // `specify_only`'s conditioned default, or `fixed_monolingual`'s single
    // language. Unset for `detect_and_specify` (auto stays unresolved until
    // decode-time detection), `detect_implicit`, and `fixed_multilingual`
    // (core exposes no per-request default for either).
    #[serde(default)]
    pub language_default: Option<String>,
    #[serde(default)]
    pub source_langs: Vec<String>,
    #[serde(default)]
    pub target_langs: Vec<String>,
    #[serde(default)]
    pub vendor: Option<String>,
    pub license: String,
    pub license_url: String,
    pub license_class: LicenseClass,
    pub hf_repo: String,
    pub hf_revision: String,
    #[serde(default)]
    pub public: bool,
    pub min_cli_version: String,
    // Optional, author-set (tooling/publish-model/models-core.toml) minimum core
    // RUNTIME version this model needs -- distinct from the publish-time
    // `min_cli_version` floor. A model forward-published before the running build
    // can execute its family (e.g. a new decoder path) sets this so a too-old
    // build gates it exactly like a too-new `min_cli_version`: surfaced as
    // "update to use" and refused at pull time, never hidden or fail-the-catalog
    // (see `availability`). Nullable; only serialized when set so unconstrained
    // models keep the Rust-side serde default (None) and the signed catalog stays
    // byte-identical while empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_core_version: Option<String>,
    // Denormalized signed-catalog wire fields derived from
    // tooling/publish-model/models-core.toml:recommended_quant. Keep all three:
    // Rust pull defaults consume recommended_quant, web/desktop use
    // quants[].recommended, and pull_recommended is the display/copyable token.
    pub recommended_quant: String,
    pub pull_recommended: String,
    // Explicit, author-set display-ranking hints from
    // tooling/publish-model/models-core.toml (`sort_weight`/`recommended`). No
    // threshold is inferred from perf/WER data here; a model opts in only via
    // an explicit catalog value. Higher `sort_weight` sorts first in
    // `models[]`; consumers needing "featured" models filter on `recommended`.
    #[serde(default)]
    pub sort_weight: i64,
    #[serde(default)]
    pub recommended: bool,
    // The UPSTREAM model's original release date (ISO `yyyy-mm-dd`), authored in
    // tooling/publish-model/models-core.toml and distinct from our repack
    // `generated_at`. Nullable: a model opts in only via an explicit catalog
    // value. Consumers use it as a display-sort tiebreaker (newest first within
    // equal `sort_weight`) and to mark recently released models. Only serialized
    // when set so unmarked models keep the Rust-side serde default (None) and the
    // signed catalog stays byte-identical while empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_release_date: Option<String>,
    /// Whether recording-local speaker tracks come from the ASR model itself
    /// or from OpenASR's shared external diarizer. This is a read-only mirror
    /// of `OpenAsrArchitectureDescriptor::speaker_segmentation`, denormalized
    /// into the signed catalog so clients can preflight capability-pack
    /// dependencies without maintaining model-id allowlists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_source: Option<CatalogSpeakerSource>,
    /// Where this ASR family obtains usable word anchors. This mirrors the
    /// architecture descriptor so clients can install a forced-aligner pack
    /// before starting external speaker attribution instead of failing late.
    /// Older signed catalogs label emission points and interpolated estimates
    /// as `Native`; local dependency planning must also consult
    /// [`crate::native_word_anchor_support`]. A catalog flag is not proof that
    /// an individual result has reliable acoustic word spans.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word_timestamp_source: Option<CatalogWordTimestampSource>,
    // Whether the model's transcripts include punctuation -- an architecture/
    // training-corpus property, not a per-release editorial choice. This field
    // is a read-only wire mirror, not an independent declaration: the single
    // Rust-side source of truth is
    // `arch::OpenAsrArchitectureDescriptor::emits_punctuation`. The versioned
    // model-family inventory projects that value into catalog authoring, and
    // `registry/tests/catalog.rs` cross-checks the shipped catalog against the
    // descriptor value. `None` means "unknown" (a
    // catalog predating this field, or a kind core has no
    // transcript-punctuation axis for, e.g. capability-pack); consumers must
    // treat `None` as "assume punctuated" (`true`) rather than surfacing a
    // false "no punctuation" notice for an older/omitted entry. Only
    // serialized when set so an unmarked/legacy catalog stays byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emits_punctuation: Option<bool>,
    #[serde(default)]
    pub prose: Option<CatalogProse>,
    // Per-locale tagline/highlights translations of `prose` (first iteration:
    // no `overview`). Absent for a model/locale falls back to the English
    // `prose` fields; consumers should never require a translation to exist.
    #[serde(default)]
    pub prose_locales: Option<BTreeMap<String, CatalogProseLocale>>,
    pub quants: Vec<CatalogQuant>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum CatalogModelKind {
    #[default]
    AsrModel,
    CapabilityPack,
    TranslationModel,
    /// A `kind` value this build does not recognize (a future catalog epoch
    /// introducing a new model kind). `#[serde(other)]` routes any
    /// unrecognized wire string here instead of failing the whole catalog
    /// parse; a model in this state is dropped from the loaded catalog by
    /// [`filter_forward_compatible_catalog`] (hidden, not rejected) with a
    /// one-line diagnostic -- see `docs/CATALOG_COMPATIBILITY.md`.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogSpeakerSource {
    Native,
    External,
    /// Future source values remain parseable; clients conservatively plan the
    /// external dependency set unless they explicitly recognize `Native`.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogWordTimestampSource {
    Native,
    ForcedAligner,
    /// Future values remain parseable. Clients must conservatively require
    /// the aligner unless they explicitly recognize `Native`.
    #[serde(other)]
    Unknown,
}

/// Wire tags for a model's source-language parameter policy, reusing verbatim
/// the tags `LanguageCapability::mode` already serializes on
/// `/v1/capabilities` for the loaded pack (`crate::api::backend::mod`'s
/// `From<LanguageMode> for LanguageCapability`) -- the catalog and the
/// running-model capability surface stay one vocabulary for this axis instead
/// of drifting into two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogLanguageMode {
    /// Decode-time auto-detect plus explicit selection (multilingual Whisper).
    DetectAndSpecify,
    /// Self-detects internally; an explicit hint is rejected (Qwen3-ASR).
    DetectImplicit,
    /// Explicit selection required; `language_default` is used when unset
    /// (Cohere transcribe).
    SpecifyOnly,
    /// Intrinsically a single language; `language_default` names it
    /// (Moonshine, Whisper `*.en`, CTC families).
    FixedMonolingual,
    /// Intrinsically a fixed multilingual set with no per-request selection
    /// (X-ASR zh-en).
    FixedMultilingual,
    /// A `language_mode` value this build does not recognize. Purely
    /// descriptive metadata (never gates pull/dispatch), so an unrecognized
    /// value is tolerated in place rather than failing the catalog parse --
    /// see `docs/CATALOG_COMPATIBILITY.md`.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogCapability {
    pub feature: String,
    pub role: CatalogCapabilityRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CatalogCapabilityRole {
    SpeakerEmbedder,
    SpeakerSegmenter,
    /// A forced-alignment refinement model for the `word-timestamps` feature
    /// (e.g. Qwen3-ForcedAligner-0.6B): consumes a finished transcript's text
    /// plus the source audio and replaces the model family's own approximate
    /// per-word timestamps with aligner-refined spans. Opt-in only; the
    /// family's own approximate timestamps remain the default.
    ForcedAligner,
    /// A punctuation-restoration model for the `punctuation` feature (e.g.
    /// FireRedPunc): a text-in/labels-out BERT classifier that adds Chinese
    /// full-width marks to an unpunctuated family's transcript in a
    /// finalize-only post-process. Opt-in and auto-gated on the ASR model's
    /// `emits_punctuation == Some(false)`; never re-punctuates a punctuating
    /// family.
    PunctuationRestorer,
    /// A `capability.role` value this build does not recognize (a future
    /// capability-pack role). `#[serde(other)]` routes any unrecognized wire
    /// string here instead of failing the whole catalog parse; a
    /// capability-pack model in this state is dropped by
    /// [`filter_forward_compatible_catalog`] -- an unrecognized role means
    /// this build cannot safely wire the pack into any feature, so hiding it
    /// (not just failing to match a feature filter) avoids advertising a
    /// pack it cannot actually use.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LicenseClass {
    Permissive,
    Noncommercial,
    Gated,
    /// A `license_class` value this build does not recognize (a future
    /// licensing tier). `#[serde(other)]` routes any unrecognized wire string
    /// here instead of failing the whole catalog parse; a model in this state
    /// is dropped by [`filter_forward_compatible_catalog`] -- license class
    /// can gate what a client is allowed to show/download, so an
    /// unrecognized value must hide the model rather than silently pull it
    /// under an unknown compliance posture.
    #[serde(other)]
    Unknown,
}

/// Install-time admission decision for a catalog model's license class.
///
/// Every installation surface (CLI, HTTP server, and FFI) must use this
/// decision rather than interpreting [`LicenseClass`] independently. That
/// keeps local files and remote downloads under the same consent policy:
/// possession of a pack is not evidence that its license was accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum ModelInstallLicenseDecision {
    /// The model may be installed without an explicit license acknowledgement.
    Allowed,
    /// Installation is blocked until this request carries explicit acceptance.
    ExplicitAcceptanceRequired,
    /// This build cannot interpret the license class, so installation is
    /// always blocked even if the caller claims acceptance.
    Unsupported,
}

/// Return the authoritative install-license decision for one request.
///
/// Non-commercial and vendor-gated packs both require an explicit acceptance
/// bit on the installation request. Unknown/future license classes fail closed.
pub fn model_install_license_decision(
    license_class: &LicenseClass,
    explicitly_accepted: bool,
) -> ModelInstallLicenseDecision {
    match license_class {
        LicenseClass::Permissive => ModelInstallLicenseDecision::Allowed,
        LicenseClass::Noncommercial | LicenseClass::Gated if explicitly_accepted => {
            ModelInstallLicenseDecision::Allowed
        }
        LicenseClass::Noncommercial | LicenseClass::Gated => {
            ModelInstallLicenseDecision::ExplicitAcceptanceRequired
        }
        LicenseClass::Unknown => ModelInstallLicenseDecision::Unsupported,
    }
}

/// Whether the running build can use a catalog model, derived from its
/// `min_cli_version`. Models needing a newer OpenASR than the current build are
/// surfaced in listings as [`ModelAvailability::RequiresUpdate`] (not hidden) and
/// refused only at pull time — so an older client still *sees* newer models with a
/// clear "update to use" signal instead of a missing entry or a failed catalog load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelAvailability {
    /// This build satisfies the model's `min_cli_version`.
    Available,
    /// The model needs a newer OpenASR than the running build.
    RequiresUpdate {
        min_cli_version: String,
        current_cli_version: String,
    },
}

/// Whether the running build may resolve and install a catalog backend.
///
/// Backend entries are native code, so unlike model listings a future entry is
/// never returned as an executable candidate. The catalog may still parse for
/// forward-compatible display and update guidance, but every backend resolver
/// and the install boundary enforce this floor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendAvailability {
    Available,
    RequiresUpdate {
        min_cli_version: String,
        current_cli_version: String,
    },
}

/// The OpenASR version of the running build (`CARGO_PKG_VERSION`), used to gate
/// catalog models against their `min_cli_version`.
pub fn current_cli_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

impl CatalogModel {
    /// Shared eligibility for unattended choices. Explicit references still go
    /// through normal launch, version and license checks.
    pub fn is_recommendable_asr(&self) -> bool {
        self.public
            && !self.experimental
            && self.kind == CatalogModelKind::AsrModel
            && self.license_class == LicenseClass::Permissive
            && self.availability() == ModelAvailability::Available
    }

    /// None leaves an unknown policy to the installed adapter.
    pub fn accepts_language_hint(&self, code: &str) -> Option<bool> {
        use CatalogLanguageMode::*;
        match self.language_mode? {
            DetectImplicit | FixedMultilingual => Some(false),
            DetectAndSpecify | FixedMonolingual | SpecifyOnly => Some(
                self.languages
                    .iter()
                    .any(|l| l.eq_ignore_ascii_case(code.trim())),
            ),
            Unknown => None,
        }
    }

    /// Bind advice to the installed catalog variant. This metadata match is
    /// not a substitute for verifying bytes when opening a pack.
    pub fn installed_variant(&self, pack: &crate::InstalledPack) -> Option<&CatalogQuant> {
        if pack.model_id != self.id {
            return None;
        }
        self.quants.iter().find(|q| {
            q.pull == pack.pull
                && canonical_quant_tag(&q.quant) == canonical_quant_tag(&pack.quant)
                && q.sha256 == pack.sha256
                && q.size_bytes == pack.size_bytes
        })
    }

    pub fn is_market_listed(&self) -> bool {
        self.public
            && matches!(
                self.kind,
                CatalogModelKind::AsrModel | CatalogModelKind::TranslationModel
            )
    }

    /// Classify this model against the running build's version. The build must
    /// clear BOTH version floors the model declares: the publish-time
    /// `min_cli_version` and, when present, the author-set `min_core_version`
    /// runtime floor. The higher of the two unmet floors is reported as the
    /// version to update to. A malformed floor (already rejected at
    /// catalog-validation time) is treated leniently here as satisfied.
    ///
    /// Consumers: the pull path uses this in-repo to refuse a too-new model
    /// (`resolve_catalog_pull_with_profile`). The *listing* consumer — the model
    /// market that shows a too-new model with an "update to use" badge rather than
    /// hiding it — is the desktop/web app; it reads this classifier (or recomputes
    /// from the serialized `min_cli_version` / `min_core_version`). The catalog
    /// itself always loads regardless, so the app receives every model.
    pub fn availability(&self) -> ModelAvailability {
        let Some(current) = parse_semver_triplet(current_cli_version()) else {
            return ModelAvailability::Available;
        };
        // Both floors feed one "you need >= X" answer: keep only the unmet floors
        // and report whichever is highest as the version to update to.
        let unmet = [
            Some(self.min_cli_version.as_str()),
            self.min_core_version.as_deref(),
        ]
        .into_iter()
        .flatten()
        .filter_map(|raw| parse_semver_triplet(raw).map(|parsed| (parsed, raw)))
        .filter(|(parsed, _)| current < *parsed)
        .max_by(|left, right| left.0.cmp(&right.0));
        match unmet {
            Some((_, required)) => ModelAvailability::RequiresUpdate {
                min_cli_version: required.to_string(),
                current_cli_version: current_cli_version().to_string(),
            },
            None => ModelAvailability::Available,
        }
    }
}

fn backend_availability(min_cli_version: &str) -> BackendAvailability {
    let (Some(current), Some(minimum)) = (
        parse_semver_triplet(current_cli_version()),
        parse_semver_triplet(min_cli_version),
    ) else {
        // Catalog validation rejects malformed floors. Preserve a total helper
        // for already-constructed test values without turning malformed data
        // into an executable authorization.
        return BackendAvailability::RequiresUpdate {
            min_cli_version: min_cli_version.to_string(),
            current_cli_version: current_cli_version().to_string(),
        };
    };
    if current < minimum {
        BackendAvailability::RequiresUpdate {
            min_cli_version: min_cli_version.to_string(),
            current_cli_version: current_cli_version().to_string(),
        }
    } else {
        BackendAvailability::Available
    }
}

impl CatalogBackend {
    pub fn availability(&self) -> BackendAvailability {
        backend_availability(&self.min_cli_version)
    }
}

/// Advisory choices for a verified catalog. The caller still applies its
/// visible language filter and explicit local selections. No pull is authorized.
#[derive(Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogInstallAdvice {
    pub quant_pulls: BTreeMap<String, String>,
    pub installed_order: Vec<String>,
    pub starter_order: BTreeMap<String, Vec<String>>,
}

impl ModelCatalog {
    /// Best-effort resolve a user-facing model ref -- an id, `pull_alias`, alias,
    /// or series ref, optionally carrying a `:quant` suffix -- to the public
    /// catalog model it names, for surfacing advertised metadata (languages,
    /// `language_mode`, `language_default`) in the CLI. The `:quant` suffix is
    /// stripped (quant does not change the language axis) and the default size is
    /// used for a bare series ref. Returns `None` when the ref matches no public
    /// model -- a local-only or staged (`public:false`) pack -- so callers fall
    /// back to core's fail-closed executor seam rather than inventing a code list.
    pub fn resolve_public_model(&self, model_ref: &str) -> Option<&CatalogModel> {
        let (base, _quant) = parse_catalog_pull_reference(model_ref.trim()).ok()?;
        resolve_catalog_model(self, base, None).ok()
    }

    /// The install picker describes supported speech, not a decoder language
    /// hint. Fixed multilingual and implicit detectors can therefore be offered
    /// even though they reject an explicit language parameter at inference.
    pub fn installation_advice(
        &self,
        profile: CatalogQuantRecommendationProfile,
    ) -> CatalogInstallAdvice {
        let mut advice = CatalogInstallAdvice::default();
        for model in &self.models {
            let Ok(preferred) = recommend_catalog_quant(model, profile) else {
                continue;
            };
            advice
                .quant_pulls
                .insert(model.id.clone(), preferred.pull.clone());
            if model.is_recommendable_asr()
                && matches!(
                    model.language_mode,
                    Some(
                        CatalogLanguageMode::DetectAndSpecify
                            | CatalogLanguageMode::DetectImplicit
                            | CatalogLanguageMode::FixedMultilingual
                    )
                )
                && crate::NativeExecutionServices::preview_file_family(model).is_some()
            {
                advice.installed_order.push(model.id.clone());
            }
        }
        // Bound first downloads to the two starter models. A featured badge
        // alone must never promote a large or restricted alternative.
        let bilingual = "xasr-zh-en";
        for (locale, order) in [
            ("zh", [bilingual, DEFAULT_MODEL_ID]),
            ("en", [DEFAULT_MODEL_ID, bilingual]),
        ] {
            let visible = order
                .into_iter()
                .filter(|id| {
                    advice
                        .installed_order
                        .iter()
                        .any(|candidate| candidate.as_str() == *id)
                })
                .map(str::to_owned)
                .collect();
            advice.starter_order.insert(locale.into(), visible);
        }
        advice
    }

    /// Choose a file ASR only when neither the request nor the user selected
    /// one. Prefer installed packs, never make a persisted selection, and keep
    /// the bounded bootstrap when no local ASR matches. No device probes or I/O.
    pub fn automatic_transcription_reference(
        &self,
        installed: &[crate::InstalledPack],
        language: Option<&str>,
        profile: CatalogQuantRecommendationProfile,
    ) -> Option<&str> {
        let mut local = None;
        let mut download = None;
        for model in &self.models {
            if !model.is_recommendable_asr()
                || language.is_some_and(|code| model.accepts_language_hint(code) != Some(true))
                || crate::NativeExecutionServices::preview_file_family(model).is_none()
            {
                continue;
            }
            let Ok(preferred) = recommend_catalog_quant(model, profile) else {
                continue;
            };
            for quant in installed
                .iter()
                .filter_map(|pack| model.installed_variant(pack))
            {
                let fits = match (
                    catalog_quant_peak_rss_bytes(quant),
                    profile.memory_budget_bytes,
                ) {
                    (Some(peak), Some(budget)) if budget > 0 => peak <= budget,
                    _ => true,
                };
                let rank = (
                    fits,
                    model.id == crate::DEFAULT_MODEL_ID,
                    model.recommended,
                    model.sort_weight,
                    quant == preferred,
                    quant_quality_rank(&quant.quant),
                );
                if local.is_none_or(|(old, _)| rank > old) {
                    local = Some((rank, quant.pull.as_str()));
                }
            }
            // A user-specified language may require a different first download.
            // A cheaper matching variant beats an arbitrary large featured model.
            if language.is_some() {
                let rank = (preferred.size_bytes, std::cmp::Reverse(model.sort_weight));
                if download.is_none_or(|(old, _)| rank < old) {
                    download = Some((rank, preferred.pull.as_str()));
                }
            }
        }
        local
            .map(|(_, pull)| pull)
            .or_else(|| download.map(|(_, pull)| pull))
    }

    pub fn capability_packs_for_feature(&self, feature: &str) -> Vec<&CatalogModel> {
        self.models
            .iter()
            .filter(|model| model.public)
            .filter(|model| model.kind == CatalogModelKind::CapabilityPack)
            .filter(|model| {
                model
                    .capability
                    .as_ref()
                    .is_some_and(|capability| capability.feature == feature)
            })
            .collect()
    }

    /// The signed public default for an optional recording capability.
    pub fn recording_capability_pack(&self, role: CatalogCapabilityRole) -> Option<&CatalogModel> {
        match role {
            CatalogCapabilityRole::SpeakerEmbedder => {
                self.speaker_diarization_required_embedder_pack()
            }
            CatalogCapabilityRole::SpeakerSegmenter => {
                self.speaker_diarization_required_segmenter_pack()
            }
            CatalogCapabilityRole::ForcedAligner => self.word_timestamps_forced_aligner_pack(),
            CatalogCapabilityRole::PunctuationRestorer => self.punctuation_restorer_pack(),
            _ => None,
        }
    }

    /// Capability installs are bound to the model identity and recommended
    /// variant, not the human-readable pull hint.
    pub fn resolve_recording_pack(
        &self,
        role: CatalogCapabilityRole,
    ) -> Result<ResolvedCatalogPull, CatalogError> {
        let model = self.recording_capability_pack(role).ok_or_else(|| {
            CatalogError::InvalidCatalog(format!("No public capability pack for {role:?}"))
        })?;
        let pack = resolve_catalog_pull(
            self,
            &CatalogPullRequest {
                reference: model.id.clone(),
                quant: None,
                size: None,
            },
        )?;
        if pack.model_id != model.id || pack.quant != model.recommended_quant {
            return Err(CatalogError::InvalidCatalog(format!(
                "Inconsistent capability pack for {role:?}"
            )));
        }
        Ok(pack)
    }

    pub fn speaker_diarization_required_embedder_pack(&self) -> Option<&CatalogModel> {
        // Only ReDimNet2-B6 is supported. Absence fails closed at the CLI/API
        // gate rather than selecting any other embedder id.
        self.speaker_diarization_embedder_pack(CATALOG_SPEAKER_EMBEDDER_REDIMNET_ID)
    }

    pub fn speaker_diarization_required_segmenter_pack(&self) -> Option<&CatalogModel> {
        self.capability_packs_for_feature(CATALOG_FEATURE_SPEAKER_DIARIZATION)
            .into_iter()
            .find(|model| {
                model.id == crate::diarize::segment::SEGMENTER_PACK_ID
                    && model.capability.as_ref().is_some_and(|capability| {
                        capability.role == CatalogCapabilityRole::SpeakerSegmenter
                    })
            })
    }

    fn speaker_diarization_embedder_pack(&self, model_id: &str) -> Option<&CatalogModel> {
        self.capability_packs_for_feature(CATALOG_FEATURE_SPEAKER_DIARIZATION)
            .into_iter()
            .find(|model| {
                model.id == model_id
                    && model.capability.as_ref().is_some_and(|capability| {
                        capability.role == CatalogCapabilityRole::SpeakerEmbedder
                    })
            })
    }

    /// The forced-alignment capability pack for the `word-timestamps` feature
    /// (`--word-timestamps=aligned`), when the catalog carries one. Unlike
    /// diarization's single pinned embedder id, any public pack advertising
    /// `(word-timestamps, ForcedAligner)` qualifies -- there is exactly one
    /// today (Qwen3-ForcedAligner-0.6B) but callers should not hardcode its id.
    pub fn word_timestamps_forced_aligner_pack(&self) -> Option<&CatalogModel> {
        self.capability_packs_for_feature(CATALOG_FEATURE_WORD_TIMESTAMPS)
            .into_iter()
            .find(|model| {
                model.capability.as_ref().is_some_and(|capability| {
                    capability.role == CatalogCapabilityRole::ForcedAligner
                })
            })
    }

    /// The punctuation-restoration capability pack for the `punctuation`
    /// feature, when the catalog carries one. Any public pack advertising
    /// `(punctuation, PunctuationRestorer)` qualifies -- there is exactly one
    /// today (FireRedPunc) but callers should not hardcode its id (mirrors
    /// `word_timestamps_forced_aligner_pack`).
    pub fn punctuation_restorer_pack(&self) -> Option<&CatalogModel> {
        self.capability_packs_for_feature(CATALOG_FEATURE_PUNCTUATION)
            .into_iter()
            .find(|model| {
                model.capability.as_ref().is_some_and(|capability| {
                    capability.role == CatalogCapabilityRole::PunctuationRestorer
                })
            })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogProse {
    #[serde(default)]
    pub tagline: Option<String>,
    #[serde(default)]
    pub overview: Vec<String>,
    #[serde(default)]
    pub highlights: Vec<String>,
}

/// One locale's translation of [`CatalogProse`]. First iteration only covers
/// `tagline` + `highlights` (no `overview`); the publish pipeline
/// (`tooling/publish-model/scripts/_manifest.py`) machine-checks each
/// translation against the English source before it lands here (highlight
/// count, `**`/backtick/emoji parity per highlight, numeric-token parity, and
/// a `source_sha256` staleness check), so a stale or reformatted translation
/// fails catalog regeneration rather than shipping silently.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogProseLocale {
    #[serde(default)]
    pub tagline: Option<String>,
    #[serde(default)]
    pub highlights: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogQuant {
    pub quant: String,
    pub suffix: String,
    pub pull: String,
    pub filename: String,
    pub url: String,
    #[serde(default)]
    pub mirrors: Vec<CatalogMirror>,
    pub sha256: String,
    pub size_bytes: u64,
    #[serde(default)]
    // Generated from CatalogModel::recommended_quant, not an independent
    // authoring source.
    pub recommended: bool,
    #[serde(default)]
    pub perf: Option<CatalogQuantPerf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogMirror {
    pub source: String,
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogQuantPerf {
    #[serde(default)]
    pub rtf_cpu: Option<f64>,
    #[serde(default)]
    pub rtf_metal: Option<f64>,
    #[serde(default)]
    pub peak_rss_bytes: Option<u64>,
    #[serde(default)]
    pub jfk_wer_vs_fp16: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogQuantRecommendationProfile {
    pub memory_budget_bytes: Option<u64>,
}

/// A downloadable GPU backend plugin pack (design D7: top-level `backends[]`,
/// authored from day one, no schema_version bump). Unlike a model — one `.oasr`
/// per quant — a backend is a SET of files staged into
/// `OPENASR_HOME/backends/<vendor>/<version>/` and registered with the ggml
/// backend registry at startup (with automatic CPU fallback). The type, pull
/// path, and load path are authored now so populating the catalog with real
/// packs (Phases 3-4) is the only later change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogBackend {
    pub id: String,
    pub vendor: CatalogBackendVendor,
    /// Pack release version. Host compatibility is checked through `host_abi`.
    pub version: String,
    pub display_name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// Exact device architectures this pack can execute (HIP `gfx` ids,
    /// canonical CUDA `sm_XX` ids). Empty only for cross-vendor Vulkan or CPU.
    /// Production activation uses this field as a signed compatibility gate;
    /// catalog order and ggml score never choose an optional native module.
    #[serde(default)]
    pub targets: Vec<String>,
    /// Minimum provider driver-API compatibility level reported by the
    /// module's side-effect-free probe (for CUDA, `cudaDriverGetVersion`,
    /// e.g. `13.0.0`). This is deliberately not a Windows display-driver
    /// package version such as `580.xx`.
    #[serde(default, alias = "min_driver")]
    pub min_driver_api: Option<String>,
    pub min_cli_version: String,
    /// Signed publication/qualification state. Missing on older catalogs is
    /// fail-closed `published-inert`; installation may prepare those bytes,
    /// but ordinary Auto/explicit activation may consume only `activated`.
    #[serde(default)]
    pub activation: CatalogBackendActivation,
    /// Exact neutral-host ABI this plugin was built against. Backend packs are
    /// never selected by a loose core-version range.
    pub host_abi: BackendHostAbi,
    pub files: Vec<CatalogBackendFile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogBackendActivation {
    #[serde(default)]
    pub state: CatalogBackendActivationState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualification_source_catalog_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_evidence_sha256: Option<String>,
    /// Exact live GPU target proven by the hardware qualification receipt.
    /// CUDA/HIP must equal the entry's compiled target; Vulkan uses a narrow
    /// vendor/device/pipeline compatibility class with driver bound separately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualified_device_target: Option<String>,
    /// Exact live driver version used by hardware and correctness evidence.
    /// A driver change keeps the candidate inert until it is requalified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualified_driver_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correctness_matrix_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correctness_receipts_sha256: Option<String>,
}

impl Default for CatalogBackendActivation {
    fn default() -> Self {
        Self {
            state: CatalogBackendActivationState::PublishedInert,
            qualification_source_catalog_sha256: None,
            hardware_evidence_sha256: None,
            qualified_device_target: None,
            qualified_driver_version: None,
            correctness_matrix_sha256: None,
            correctness_receipts_sha256: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum CatalogBackendActivationState {
    #[default]
    PublishedInert,
    /// Explicit signed permission for a local test, never an official activation.
    LocalTrial,
    Qualified,
    Activated,
    Revoked,
    #[serde(other)]
    Unknown,
}

impl CatalogBackendActivation {
    pub fn is_activated(&self) -> bool {
        self.state == CatalogBackendActivationState::Activated
    }
}

/// One file in a [`CatalogBackend`] pack: the `ggml-<vendor>` plugin, a runtime
/// satellite DLL/shared object, or an archive extracted post-verify.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogBackendFile {
    pub filename: String,
    pub url: String,
    #[serde(default)]
    pub mirrors: Vec<CatalogMirror>,
    pub sha256: String,
    pub size_bytes: u64,
    #[serde(default)]
    pub role: CatalogBackendFileRole,
    /// For `role = archive`: the pack-relative directory the archive extracts
    /// into (e.g. `rocblas/library` for the rocBLAS Tensile set). Ignored for
    /// plugin/runtime files, which stage at the pack root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_subdir: Option<String>,
    /// Canonical digest of the extracted payload tree for an archive. The
    /// digest binds sorted relative paths, byte sizes, and file sha256 values,
    /// so a locally modified extraction cannot be accepted by editing the
    /// unsigned install marker. Required for archives and forbidden otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracted_tree_sha256: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum CatalogBackendFileRole {
    /// A runtime DLL/shared object staged as-is next to the plugin.
    #[default]
    Runtime,
    /// The `ggml-<vendor>` plugin the registry dlopens to register the backend.
    Plugin,
    /// An archive (zip) whose contents are extracted (post sha256 + signature
    /// verify) into `extract_subdir` — e.g. the rocBLAS Tensile `library/` set.
    Archive,
    /// A `role` value this build does not recognize (a future backend-pack
    /// file role). `#[serde(other)]` routes any unrecognized wire string here
    /// instead of failing the whole catalog parse; a backend pack carrying a
    /// file in this state is dropped whole by
    /// [`filter_forward_compatible_catalog`] -- staging or extracting a file
    /// under a role this build cannot interpret is unsafe, so the entire pack
    /// (not just the one file) is hidden.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CatalogBackendVendor {
    Cpu,
    Vulkan,
    Hip,
    Cuda,
    /// A `vendor` value this build does not recognize (a future GPU backend).
    /// `#[serde(other)]` routes any unrecognized wire string here instead of
    /// failing the whole catalog parse; a backend pack in this state is
    /// dropped by [`filter_forward_compatible_catalog`].
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogPullRequest {
    pub reference: String,
    pub quant: Option<String>,
    pub size: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCatalogPull {
    pub requested: String,
    pub model_id: String,
    /// Canonical family id carried by the signed catalog entry. Installation
    /// binds this value to the route proven from the exact pack bytes.
    pub catalog_family_id: String,
    pub display_name: String,
    pub quant: String,
    pub suffix: String,
    pub pull: String,
    pub filename: String,
    pub url: String,
    pub mirrors: Vec<CatalogMirror>,
    pub hf_revision: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub license: String,
    pub license_url: String,
    pub license_class: LicenseClass,
}

impl ResolvedCatalogPull {
    /// Build a `ResolvedCatalogPull` from a matched `(model, quant)` pair.
    /// `requested` is the only field that isn't derived from `model`/`quant`
    /// -- callers resolving a user-typed reference pass that reference
    /// through verbatim; callers matching by some other identity (e.g. a
    /// local file's sha256/size digest) pass `quant.pull.clone()` so
    /// `requested` still reads as a valid pull spec. Shared by
    /// [`resolve_catalog_pull`] and [`crate::pull::resolve_catalog_pull_by_file_digest`]
    /// so the 12 fields mapped straight from `model`/`quant` can't drift
    /// between the two call sites.
    pub fn from_model_and_quant(
        model: &CatalogModel,
        quant: &CatalogQuant,
        requested: String,
    ) -> Self {
        Self {
            requested,
            model_id: model.id.clone(),
            catalog_family_id: model.family.clone(),
            display_name: model.display_name.clone(),
            quant: quant.quant.clone(),
            suffix: quant.suffix.clone(),
            pull: quant.pull.clone(),
            filename: quant.filename.clone(),
            url: quant.url.clone(),
            mirrors: quant.mirrors.clone(),
            hf_revision: model.hf_revision.clone(),
            sha256: quant.sha256.clone(),
            size_bytes: quant.size_bytes,
            license: model.license.clone(),
            license_url: model.license_url.clone(),
            license_class: model.license_class.clone(),
        }
    }
}

/// A resolved backend-pack pull: the pack identity plus the files to download
/// into `OPENASR_HOME/backends/<vendor>/<version>/`. The download orchestration
/// fetches each file (sha256-verified, then [`crate::pull::preflight_backend_file`]),
/// and archive files extract into their `extract_subdir`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedCatalogBackendPull {
    pub backend_id: String,
    pub vendor: CatalogBackendVendor,
    pub version: String,
    pub display_name: String,
    pub min_cli_version: String,
    pub host_abi: BackendHostAbi,
    pub targets: Vec<String>,
    pub min_driver_api: Option<String>,
    pub activation: CatalogBackendActivation,
    pub files: Vec<CatalogBackendFile>,
}

impl ResolvedCatalogBackendPull {
    pub fn availability(&self) -> BackendAvailability {
        backend_availability(&self.min_cli_version)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BackendResolutionError {
    #[error("The catalog declares no downloadable backends.")]
    NoBackends,
    #[error("Unknown backend '{reference}'. Available backends: {available}.")]
    UnknownBackend {
        reference: String,
        available: String,
    },
    #[error(
        "Backend '{backend_id}' requires OpenASR >= {min_cli_version} (this build is {current_cli_version}). Update OpenASR to use it."
    )]
    BackendRequiresNewerCli {
        backend_id: String,
        min_cli_version: String,
        current_cli_version: String,
    },
    #[error(
        "No {vendor} backend pack matches host ABI '{host_fingerprint}' and device target '{device_target}'."
    )]
    NoCompatibleBackend {
        vendor: String,
        host_fingerprint: String,
        device_target: String,
    },
    #[error(
        "More than one {vendor} backend pack matches host ABI '{host_fingerprint}' and device target '{device_target}': {matches}."
    )]
    AmbiguousCompatibleBackend {
        vendor: String,
        host_fingerprint: String,
        device_target: String,
        matches: String,
    },
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelResolutionError {
    #[error("Invalid model reference '{0}'. Use model or model:tag.")]
    InvalidRef(String),
    #[error("Unknown model: {0}\nRun `openasr list` to see available models.")]
    UnknownModel(String),
    #[error(
        "Model family '{family}' does not have variant tag '{tag}'. Available tags: {available_tags}."
    )]
    UnknownVariantTag {
        family: String,
        tag: String,
        available_tags: String,
    },
    #[error(
        "Model reference '{model_ref}' is ambiguous. Use an explicit tag such as one of: {available_refs}."
    )]
    AmbiguousModelRef {
        model_ref: String,
        available_refs: String,
    },
    #[error(
        "Model family '{family}' has default variant '{default_variant}', but no matching registry card was found."
    )]
    MissingDefaultVariant {
        family: String,
        default_variant: String,
    },
}

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("Model registry directory was not found: {0}")]
    MissingDirectory(PathBuf),
    #[error("Could not read model registry directory '{path}': {source}")]
    ReadDirectory {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Could not read model card '{path}': {source}")]
    ReadCard {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Could not parse model card '{path}': {source}")]
    ParseCard {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("Invalid model card '{path}': {message}")]
    ValidateCard { path: PathBuf, message: String },
    #[error("Invalid model registry: duplicate model id '{model_id}'")]
    DuplicateModelId { model_id: String },
    #[error("Invalid model registry: duplicate variant '{family}:{tag}'")]
    DuplicateVariant { family: String, tag: String },
    #[error(
        "Invalid model registry: family '{family}' default_variant '{default_variant}' does not match any variant tag"
    )]
    MissingDefaultVariant {
        family: String,
        default_variant: String,
    },
    #[error(
        "Invalid model registry: family '{family}' has conflicting default_variant values: '{left}' and '{right}'"
    )]
    ConflictingDefaultVariant {
        family: String,
        left: String,
        right: String,
    },
}

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error(
        "Unsupported model catalog schema_version {found}; update OpenASR to read this catalog."
    )]
    UnsupportedSchema { found: u32 },
    #[error("Could not read model catalog '{catalog_source}': {message}")]
    ReadCatalog {
        catalog_source: String,
        message: String,
    },
    #[error("Could not parse model catalog '{catalog_source}': {source_error}")]
    ParseCatalog {
        catalog_source: String,
        #[source]
        source_error: serde_json::Error,
    },
    #[error("Could not cache model catalog at '{path}': {source}")]
    CacheCatalog {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Could not create OpenASR home directory '{path}': {source}")]
    CreateHome {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Model catalog security check failed for '{catalog_source}': {message}")]
    CatalogSecurity {
        catalog_source: String,
        message: String,
    },
    #[error(
        "Catalog '{catalog_source}' verified under the production signing key but contains staged (public: false) entries, which the production endpoint never serves; refusing to use it as the production catalog"
    )]
    UnexpectedStagedEntries { catalog_source: String },
    #[error("Invalid model catalog: {0}")]
    InvalidCatalog(String),
    #[error(
        "Invalid pull reference '{0}'. Use <id> or <id>:<quant>, for example moonshine-tiny:q8."
    )]
    InvalidPullReference(String),
    #[error("Model '{reference}' was not found in the model catalog.")]
    UnknownModel { reference: String },
    #[error(
        "Model '{model_id}' requires OpenASR >= {min_cli_version} (this build is {current_cli_version}). Update OpenASR to use it."
    )]
    ModelRequiresNewerCli {
        model_id: String,
        min_cli_version: String,
        current_cli_version: String,
    },
    #[error("Model reference '{reference}' is ambiguous. Use one of: {available}.")]
    AmbiguousModelRef {
        reference: String,
        available: String,
    },
    #[error("Model '{model_id}' does not provide quant '{quant}'. Available pulls: {available}.")]
    UnknownQuant {
        model_id: String,
        quant: String,
        available: String,
    },
    #[error(
        "Catalog model '{model_id}' has recommended_quant '{quant}', but no matching quant entry."
    )]
    MissingRecommendedQuant { model_id: String, quant: String },
    #[error(
        "Conflicting quant selection: reference requested '{reference_quant}' but --quant requested '{option_quant}'."
    )]
    ConflictingQuant {
        reference_quant: String,
        option_quant: String,
    },
}

#[derive(Debug, Error)]
pub enum RuntimeModelResolutionError {
    #[error(transparent)]
    Registry(#[from] ModelResolutionError),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
}

/// Environment override that points the runtime model registry at an on-disk
/// `model-registry/models` directory instead of deriving it from the signed
/// catalog. Set it for fast `cargo run` iteration against a working tree; it is
/// NEVER set in a bundled/release environment (see [`runtime_registry`]).
pub const OPENASR_REGISTRY_DIR_ENV: &str = "OPENASR_REGISTRY_DIR";

/// The on-disk registry directory a WORKING TREE resolves to, relative to the
/// current directory. This is a build-time / tooling / test convenience only --
/// it is NOT a release runtime source (a deployed binary ships no
/// `model-registry/` tree). The release runtime resolves the registry from the
/// signed catalog via [`runtime_registry`]; the only on-disk path the runtime
/// ever reads is an explicit [`OPENASR_REGISTRY_DIR_ENV`] override.
pub fn default_registry_dir() -> PathBuf {
    PathBuf::from("model-registry/models")
}

/// The explicit dev override directory, when [`OPENASR_REGISTRY_DIR_ENV`] is set
/// to a non-empty value. Absent otherwise, which drives the runtime onto the
/// catalog-derived registry.
fn registry_dir_override() -> Option<PathBuf> {
    std::env::var_os(OPENASR_REGISTRY_DIR_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// The registry directory a test/tooling harness reads from the committed
/// working tree (an absolute path, independent of the process cwd). Kept out of
/// the release runtime deliberately: `env!("CARGO_MANIFEST_DIR")` is a
/// build-machine path that does not exist on a user's device.
#[cfg(test)]
pub(crate) fn test_model_registry_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-registry/models")
}

pub fn default_catalog_url() -> &'static str {
    DEFAULT_CATALOG_URL
}

// Single source of truth for which alternate spellings collapse onto the same
// canonical quant tag. `canonical_quant_tag` and `is_recognized_quant_alias_token`
// both derive from this one table so a native-runtime legacy-source-id matcher
// (or any other alias-aware comparison) can never drift from the canonicalizer
// by maintaining a second copy of the mapping.
// PARITY: must match the desktop TypeScript client's `canonicalQuantTag` exactly.
const QUANT_ALIAS_GROUPS: &[(&[&str], &str)] = &[
    (&["q8", "q8_0"], "q8_0"),
    // "q4km" is the catalog product suffix for mixed Q4_K_M packs;
    // see tooling/publish-model/scripts/_catalog.py's QUANT_METADATA table.
    (&["q4", "q4_k", "q4_k_m", "q4km"], "q4_k"),
    (&["q3", "q3_k"], "q3_k"),
    (&["fp16"], "fp16"),
];

pub fn canonical_quant_tag(tag: &str) -> &str {
    let trimmed = tag.trim();
    for (aliases, canonical) in QUANT_ALIAS_GROUPS {
        if aliases.contains(&trimmed) {
            return canonical;
        }
    }
    trimmed
}

/// True when `tag` (after trimming) is one of the recognized alternate
/// spellings in [`QUANT_ALIAS_GROUPS`] -- i.e. a token `canonical_quant_tag`
/// actually translates, as opposed to an already-canonical or unrecognized tag
/// that merely passes through unchanged. Used to recognize a legacy
/// hyphen-joined native runtime source id (`family-<alias>`, baked into
/// already-published packs by an older conversion tool) as carrying a quant
/// suffix, without maintaining a second copy of the alias table.
pub(crate) fn is_recognized_quant_alias_token(tag: &str) -> bool {
    let trimmed = tag.trim();
    QUANT_ALIAS_GROUPS
        .iter()
        .any(|(aliases, _)| aliases.contains(&trimmed))
}

// PARITY: keep in lockstep with the desktop TypeScript client's `recommendedQuantForDevice`.
// Same contract: pick the
// highest-quality quant (fp16 > q8_0 > q4_k) whose peak RSS fits the budget,
// else the catalog default.
pub fn recommend_catalog_quant(
    model: &CatalogModel,
    profile: CatalogQuantRecommendationProfile,
) -> Result<&CatalogQuant, CatalogError> {
    let recommended = resolve_catalog_quant(model, None)?;
    let Some(memory_budget_bytes) = profile.memory_budget_bytes.filter(|budget| *budget > 0) else {
        return Ok(recommended);
    };
    let Some(recommended_peak_rss) = catalog_quant_peak_rss_bytes(recommended) else {
        return Ok(recommended);
    };
    if recommended_peak_rss <= memory_budget_bytes {
        return Ok(recommended);
    }

    Ok(model
        .quants
        .iter()
        .filter(|quant| {
            catalog_quant_peak_rss_bytes(quant)
                .is_some_and(|peak_rss| peak_rss <= memory_budget_bytes)
        })
        .max_by(|left, right| {
            catalog_quant_quality_rank(left)
                .cmp(&catalog_quant_quality_rank(right))
                .then_with(|| {
                    catalog_quant_peak_rss_bytes(right).cmp(&catalog_quant_peak_rss_bytes(left))
                })
        })
        .unwrap_or(recommended))
}

pub fn default_catalog_cache_path(openasr_home: impl AsRef<Path>) -> PathBuf {
    openasr_home.as_ref().join("catalog.json")
}

/// Loads the model catalog from `catalog_url` (default: [`DEFAULT_CATALOG_URL`]),
/// always through the same fail-closed signature-verification pipeline --
/// remote (`https://`), local (`file://`/bare filesystem path), and the
/// on-disk signed cache all require a matching, valid `catalog.signature.json`
/// sidecar. There is no unsigned/trust-bypass path: a local catalog source is
/// only ever reachable via an explicit `catalog_url` override, and whoever
/// supplies it must sign it (see [`catalog_security::verify_local_catalog_signature_manifest`]
/// and the local-dev key it accepts in addition to the production key).
pub fn load_model_catalog(
    catalog_url: Option<&str>,
    openasr_home: impl AsRef<Path>,
) -> Result<ModelCatalog, CatalogError> {
    load_model_catalog_with_transport(
        catalog_url,
        openasr_home,
        transport::CatalogTransportPreference::Environment,
    )
}

/// Loads and verifies a catalog with an explicit, request-local transport
/// preference. The preference affects only the allowlisted fetch hosts;
/// catalog identity, signature checks, epoch enforcement, and fallback tiers
/// are identical to [`load_model_catalog`]. No process environment is modified.
pub fn load_model_catalog_with_transport(
    catalog_url: Option<&str>,
    openasr_home: impl AsRef<Path>,
    preference: transport::CatalogTransportPreference,
) -> Result<ModelCatalog, CatalogError> {
    let home = openasr_home.as_ref();
    let cache_path = default_catalog_cache_path(home);
    let source = catalog_url.unwrap_or(DEFAULT_CATALOG_URL);

    match load_verified_catalog_bytes(source, home, preference) {
        Ok((contents, verified)) => {
            match parse_and_check_production_catalog(source, &contents, &verified.signature) {
                Ok(catalog) => {
                    // This tier (network fetch / explicit catalog_url
                    // override) always runs the STRICT
                    // `enforce_catalog_epoch_for_verified` (inside
                    // `load_verified_catalog_bytes` above) -- there is
                    // no below-floor outcome to reach here, so the floor
                    // always advances on success.
                    persist_catalog_cache(
                        home,
                        &cache_path,
                        &contents,
                        &verified.manifest_contents,
                        &verified.signature,
                        true,
                    );
                    catalog_security::clear_catalog_degraded(home);
                    Ok(catalog)
                }
                // Parse/validate (or the staged-entries check above) failed
                // even though the signature verified: fall through to the
                // same cache/embedded degrade chain as a transport/signature
                // failure, rather than hard-failing the whole load. See
                // docs/CATALOG_COMPATIBILITY.md's "fallback chain" section --
                // this is the fix for the incident where a signature-valid
                // but structurally-wrong cached payload bricked the daemon
                // with no fallback attempted.
                Err(error) => load_cached_signed_catalog(source, home, &cache_path, error),
            }
        }
        Err(error) => load_cached_signed_catalog(source, home, &cache_path, error),
    }
}

fn load_verified_catalog_bytes(
    source: &str,
    home: &Path,
    preference: transport::CatalogTransportPreference,
) -> Result<(String, VerifiedCatalogManifestContents), CatalogError> {
    if catalog_security::classify_catalog_identity(source)
        == catalog_security::CatalogSourceKind::Remote
    {
        return fetch_verified_remote_catalog(source, home, preference);
    }
    let contents = read_catalog_source(source)?;
    let verified = read_and_verify_catalog_manifest(source, home, &contents)?;
    Ok((contents, verified))
}

/// Loads `$OPENASR_HOME/catalog.json` when present, using the same
/// signature/identity/epoch verification as the installed-binary offline
/// cache fallback ([`load_model_catalog_from_verified_cache`]).
///
/// A missing file is `Ok(None)` so local discovery can continue without a
/// network fetch. A present file that fails verification is `Err`
/// (fail-closed). This never degrades to the embedded snapshot and never
/// contacts the network.
pub fn load_verified_home_catalog(
    openasr_home: impl AsRef<Path>,
) -> Result<Option<ModelCatalog>, CatalogError> {
    let home = openasr_home.as_ref();
    if !default_catalog_cache_path(home).is_file() {
        return Ok(None);
    }
    load_model_catalog_from_verified_cache(None, home).map(Some)
}

/// Resolve an explicit catalog source without opening a network transport.
pub fn load_model_catalog_offline(source: &str, home: &Path) -> Result<ModelCatalog, CatalogError> {
    if catalog_security::classify_catalog_identity(source)
        == catalog_security::CatalogSourceKind::Local
    {
        return load_model_catalog(Some(source), home);
    }
    if source == DEFAULT_CATALOG_URL && !default_catalog_cache_path(home).is_file() {
        return load_embedded_signed_catalog(home);
    }
    load_model_catalog_from_verified_cache(Some(source), home)
}

/// Loads only the already-verified on-disk catalog cache. Runtime backend
/// enumeration can run inside an async server handler, so it must never create
/// a blocking HTTP client or perform network I/O. Backend installation already
/// populated this signed cache; a missing or invalid cache therefore fails the
/// optional activation transaction while bundled CPU remains available.
/// CLI local discovery uses [`load_verified_home_catalog`], which wraps this
/// and treats a missing cache file as absence rather than an error.
pub(crate) fn load_model_catalog_from_verified_cache(
    catalog_url: Option<&str>,
    openasr_home: impl AsRef<Path>,
) -> Result<ModelCatalog, CatalogError> {
    let home = openasr_home.as_ref();
    let source = catalog_url.unwrap_or(DEFAULT_CATALOG_URL);
    let cache_path = default_catalog_cache_path(home);
    let offline = CatalogError::ReadCatalog {
        catalog_source: source.to_string(),
        message: "runtime backend activation is network-free".to_string(),
    };
    load_signed_catalog_from_cache(source, home, &cache_path, &offline)
}

/// Parses `contents` and, for a catalog verified under the PRODUCTION signing
/// key (see [`catalog_security::participates_in_epoch_floor`]), additionally
/// refuses one specific data anomaly: a payload that carries any staged
/// (`public: false`) entry. The production `catalog.openasr.org` endpoint --
/// and therefore the on-disk cache of what that endpoint served -- only ever
/// serves the public projection (`catalog.public.json`, the same artifact
/// embedded in the binary); a production-key-verified payload that ALSO
/// carries staged entries is not what that identity is supposed to produce.
/// It is validly signed (no signature/epoch violation), so this is a DATA
/// anomaly, not a security violation -- most likely a stray copy of the
/// internal, full `model-registry/catalog.json` (which intentionally carries
/// staged entries for repo-checkout dev preview, see
/// [`preview_local_catalog_file_with_identity`]) that ended up in the
/// runtime's `$OPENASR_HOME/catalog.json` cache -- exactly what happened in
/// the incident `docs/CATALOG_COMPATIBILITY.md` documents. Refusing to use it
/// here routes the caller into the normal cache/embedded fallback chain
/// rather than serving unreleased models under the production identity.
///
/// A local-dev-key-verified payload is exempt: dev preview intentionally
/// carries staged entries under a non-production identity, by design.
fn parse_and_check_production_catalog(
    source: &str,
    contents: &str,
    verified: &catalog_security::VerifiedCatalogSignature,
) -> Result<ModelCatalog, CatalogError> {
    let catalog = parse_model_catalog(contents, source)?;
    if catalog_security::participates_in_epoch_floor(&verified.key_id)
        && catalog.models.iter().any(|model| !model.public)
    {
        return Err(CatalogError::UnexpectedStagedEntries {
            catalog_source: source.to_string(),
        });
    }
    Ok(catalog)
}

/// Best-effort persist of a freshly verified+parsed catalog to the shared
/// on-disk cache (`$OPENASR_HOME/catalog.json` + its signature/epoch
/// sidecars) -- called only AFTER the catalog has fully verified and parsed
/// successfully (see [`parse_model_catalog`]'s doc comment for the "verify
/// before persist" invariant this preserves). A write failure here does NOT
/// fail the caller's load: the catalog is already verified and safe to serve
/// for THIS call; only a later restart without network would notice the
/// stale/absent cache, which is strictly better than throwing away a good,
/// already-verified in-memory result over a transient disk-write hiccup.
///
/// `advance_epoch_floor` must be `false` for a BOOT-LOCAL candidate accepted
/// via [`catalog_security::BootEpochOutcome::BelowFloor`] (see
/// [`load_local_catalog_file_with_identity`]): the content is still cached
/// normally (it is otherwise fully valid), but the recorded epoch floor must
/// never be pulled DOWN to a below-floor candidate's own (lower) epoch --
/// that would be a genuine floor rollback, the exact thing the floor exists
/// to prevent, not just "don't brick the boot".
fn persist_catalog_cache(
    home: &Path,
    cache_path: &Path,
    contents: &str,
    manifest_contents: &str,
    verified: &catalog_security::VerifiedCatalogSignature,
    advance_epoch_floor: bool,
) {
    if let Err(error) = cache_catalog(home, cache_path, contents) {
        let _ = writeln!(
            std::io::stderr().lock(),
            "openasr: warning: could not persist model catalog cache: {error}"
        );
        return;
    }
    if let Err(error) =
        cache_catalog_security(home, manifest_contents, verified, advance_epoch_floor)
    {
        let _ = writeln!(
            std::io::stderr().lock(),
            "openasr: warning: could not persist model catalog signature cache: {error}"
        );
    }
}

/// Result of reading, verifying, and parsing a local catalog file, shared by
/// [`load_local_catalog_file_with_identity`] and
/// [`preview_local_catalog_file_with_identity`] so the two differ only in
/// whether they persist to the shared cache and whether they fall back on
/// failure -- see each function's doc comment.
struct LocalCatalogFileLoad {
    catalog: ModelCatalog,
    contents: String,
    manifest_contents: String,
    verified: catalog_security::VerifiedCatalogSignature,
    /// `Some(reason)` when the catalog's epoch is below this machine's
    /// recorded floor but every other check passed -- see
    /// [`catalog_security::enforce_boot_catalog_epoch_for_verified`]. `None`
    /// means fully current.
    degraded_reason: Option<String>,
}

/// Model browsing may tolerate an older bundled catalog. Executable trial
/// plugins require current, production-signed bytes even on offline startup.
pub(crate) fn verify_trial_catalog(
    home: &Path,
    expected: &ModelCatalog,
) -> Result<String, CatalogError> {
    let (local, warning) = resolve_local_catalog_env_override();
    if let Some(message) = warning {
        return Err(CatalogError::InvalidCatalog(message));
    }
    let (path, source) = match local {
        Some(local) => (local.path, local.identity),
        None => (
            default_catalog_cache_path(home),
            std::env::var("OPENASR_CATALOG_URL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_CATALOG_URL.into()),
        ),
    };
    if !source.starts_with("https://") {
        return Err(CatalogError::InvalidCatalog(
            "local GPU checks require an HTTPS catalog identity".into(),
        ));
    }
    let load = read_and_verify_local_catalog_file(&path, &source, home)?;
    if load.degraded_reason.is_some()
        || load.verified.key_id != catalog_security::CATALOG_SIGNATURE_KEY_ID
        || load.catalog.models.iter().any(|m| !m.public)
        || &load.catalog != expected
    {
        return Err(CatalogError::InvalidCatalog(
            "local GPU checks require the current production catalog".into(),
        ));
    }
    Ok(load.verified.catalog_sha256)
}

fn read_and_verify_local_catalog_file(
    path: &Path,
    expected_catalog_url: &str,
    home: &Path,
) -> Result<LocalCatalogFileLoad, CatalogError> {
    let source_label = path.display().to_string();
    let contents = fs::read_to_string(path).map_err(|error| CatalogError::ReadCatalog {
        catalog_source: source_label.clone(),
        message: error.to_string(),
    })?;
    let manifest_path = path.with_file_name(catalog_security::CATALOG_SIGNATURE_FILE_NAME);
    let manifest_contents =
        fs::read_to_string(&manifest_path).map_err(|error| CatalogError::CatalogSecurity {
            catalog_source: source_label.clone(),
            message: format!(
                "could not read signature manifest '{}': {error}",
                manifest_path.display()
            ),
        })?;
    let verified =
        verify_catalog_manifest_for_source(expected_catalog_url, &contents, &manifest_contents)
            .map_err(|error| CatalogError::CatalogSecurity {
                catalog_source: source_label.clone(),
                message: error.to_string(),
            })?;
    // Boot-local candidate: an epoch-floor rollback degrades rather than
    // fails closed -- see `enforce_boot_catalog_epoch_for_verified`'s doc
    // comment for why (a reinstalled older release, or dev-tool epoch-marker
    // pollution on this machine, not a remote rollback attack). Any OTHER
    // verification failure (signature, structure) still fails closed.
    let degraded_reason = match catalog_security::enforce_boot_catalog_epoch_for_verified(
        home, &verified,
    ) {
        Ok(catalog_security::BootEpochOutcome::Current) => None,
        Ok(catalog_security::BootEpochOutcome::BelowFloor { floor }) => Some(format!(
            "local catalog '{source_label}' epoch {} is below the epoch floor {floor} recorded on this machine; loading it anyway as a degraded boot candidate rather than refusing to start (see docs/CATALOG_COMPATIBILITY.md)",
            verified.catalog_epoch
        )),
        Err(error) => {
            return Err(CatalogError::CatalogSecurity {
                catalog_source: source_label.clone(),
                message: error.to_string(),
            });
        }
    };
    let catalog = parse_model_catalog(&contents, &source_label)?;
    Ok(LocalCatalogFileLoad {
        catalog,
        contents,
        manifest_contents,
        verified,
        degraded_reason,
    })
}

/// Loads a LOCAL catalog file directly from `path`, verifying its adjacent
/// `catalog.signature.json` sidecar against `expected_catalog_url` -- which is
/// deliberately NOT required to be a `file://`/path form of `path` itself.
///
/// This exists for exactly one caller: `openasr-cli`'s (and
/// `openasr-server`'s) `OPENASR_CATALOG_FILE`/`OPENASR_CATALOG_IDENTITY`
/// startup resolution, i.e. a desktop-bundled, production-signed
/// `catalog.json` copied to `Contents/Resources/catalog.json` -- see
/// [`resolve_local_catalog_env_override`]. (The CLI's OTHER local-file
/// caller, the repo-checkout dev-preview auto-discovery, uses
/// [`preview_local_catalog_file_with_identity`] instead -- it must never
/// persist the repo's full, staged-entries-including catalog into the same
/// shared cache this function writes.)
///
/// The trust roots are chosen from `expected_catalog_url` itself, through the
/// same [`catalog_security::classify_catalog_identity`] used for every other
/// source (see [`verify_catalog_manifest_for_source`]): when the caller
/// asserts the canonical production (`https://`) identity -- as the desktop
/// bundled-catalog resolution does -- ONLY the production key verifies,
/// exactly like a real HTTPS/cached/embedded production catalog. The public
/// local-dev key is accepted only when `expected_catalog_url` is itself a
/// non-production (local) identity -- i.e. an explicit
/// `--catalog-url file://...`/`OPENASR_CATALOG_URL` override, which goes
/// through [`load_model_catalog`], not this function. A local-dev key bound
/// to the production identity must never be treated as a stand-in for the
/// real production catalog; see `registry/tests/catalog.rs`'s
/// `local_catalog_auto_discovery_rejects_dev_key_bound_to_production_identity`.
///
/// On any failure (read, signature, non-rollback epoch, parse/validate), this
/// falls back through the same on-disk-cache -> embedded chain as
/// [`load_model_catalog`] (see [`load_cached_signed_catalog`]) instead of
/// failing the whole load -- this is the desktop's actual `openasr serve`
/// startup path, so a corrupted/incompatible bundled resource must degrade,
/// not brick the daemon.
pub fn load_local_catalog_file_with_identity(
    path: &Path,
    expected_catalog_url: &str,
    openasr_home: impl AsRef<Path>,
) -> Result<ModelCatalog, CatalogError> {
    let home = openasr_home.as_ref();
    let cache_path = default_catalog_cache_path(home);
    match read_and_verify_local_catalog_file(path, expected_catalog_url, home) {
        Ok(load) => {
            // A below-floor boot candidate is cached normally (it is
            // otherwise fully valid) but must NOT advance the recorded epoch
            // floor down to its own lower epoch -- see
            // `persist_catalog_cache`'s doc comment.
            persist_catalog_cache(
                home,
                &cache_path,
                &load.contents,
                &load.manifest_contents,
                &load.verified,
                load.degraded_reason.is_none(),
            );
            match &load.degraded_reason {
                Some(reason) => {
                    let _ = writeln!(std::io::stderr().lock(), "openasr: warning: {reason}");
                    catalog_security::record_catalog_degraded(home, "local", reason);
                }
                None => catalog_security::clear_catalog_degraded(home),
            }
            Ok(load.catalog)
        }
        Err(error) => load_cached_signed_catalog(expected_catalog_url, home, &cache_path, error),
    }
}

/// Read-only preview of a local catalog file for the CLI's repo-checkout
/// dev-preview auto-discovery (`openasr-cli`'s `catalog_cli::load_cli_model_catalog`,
/// which auto-discovers `model-registry/catalog.json` relative to the current
/// directory / build tree when no `OPENASR_CATALOG_URL`/`OPENASR_CATALOG_FILE`
/// override is set). Verifies and parses exactly like
/// [`load_local_catalog_file_with_identity`] (including the same boot-local
/// epoch-floor degrade), but:
///
/// - Never writes to the shared `$OPENASR_HOME/catalog.json` cache (or its
///   signature/epoch sidecars). The repo's full `model-registry/catalog.json`
///   intentionally carries staged (`public: false`) pre-release entries so a
///   contributor can preview an unreleased model locally; persisting that
///   into the same cache a REAL installed OpenASR binary reads as its offline
///   fallback would contaminate it with unreleased-model data -- this is the
///   exact mechanism that produced a stale/incompatible cached catalog on a
///   contributor's machine (see `docs/CATALOG_COMPATIBILITY.md`). A plain
///   `cargo run -p openasr-cli -- doctor` from a checkout gains nothing from
///   caching this file (it is re-read fresh from the repo tree every run), so
///   there is no functional tradeoff in never writing it.
/// - Never falls back to a cached/embedded catalog on failure: a broken local
///   edit should surface its real error directly to the contributor
///   previewing it, not be silently masked by an unrelated older catalog.
pub fn preview_local_catalog_file_with_identity(
    path: &Path,
    expected_catalog_url: &str,
    openasr_home: impl AsRef<Path>,
) -> Result<ModelCatalog, CatalogError> {
    let home = openasr_home.as_ref();
    let load = read_and_verify_local_catalog_file(path, expected_catalog_url, home)?;
    if let Some(reason) = &load.degraded_reason {
        let _ = writeln!(std::io::stderr().lock(), "openasr: warning: {reason}");
    }
    Ok(load.catalog)
}

/// `OPENASR_CATALOG_FILE` env var name; paired with
/// [`OPENASR_CATALOG_IDENTITY_ENV_VAR`] to load a local catalog file's bytes
/// under an explicitly declared verification identity, decoupled from the
/// file's own path. See [`resolve_local_catalog_env_override`].
pub const OPENASR_CATALOG_FILE_ENV_VAR: &str = "OPENASR_CATALOG_FILE";
/// `OPENASR_CATALOG_IDENTITY` env var name; see
/// [`OPENASR_CATALOG_FILE_ENV_VAR`].
pub const OPENASR_CATALOG_IDENTITY_ENV_VAR: &str = "OPENASR_CATALOG_IDENTITY";

/// A local catalog file to load with its bytes and its verification identity
/// deliberately decoupled -- see [`resolve_local_catalog_env_override`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalCatalogEnvOverride {
    pub path: PathBuf,
    pub identity: String,
}

/// Reads the `OPENASR_CATALOG_FILE` + `OPENASR_CATALOG_IDENTITY` env var pair,
/// shared by every host binary that needs to load a local catalog file under
/// an identity decoupled from the file's own path -- e.g. `openasr-cli`'s
/// `serve`/`search`/`show` startup catalog resolution and `openasr-server`'s
/// per-request `DistributionRuntime`. The motivating case: a desktop-bundled,
/// production-signed `catalog.json` copied to
/// `Contents/Resources/catalog.json` must verify as the real
/// `https://catalog.openasr.org/v1/catalog.json` identity, not the incidental
/// `file:///Applications/...` install path -- the signature is bound to the
/// former, so asserting the latter (what a bare `OPENASR_CATALOG_URL=file://`
/// override does) fails closed via [`load_local_catalog_file_with_identity`]'s
/// underlying identity check.
///
/// Both vars must be set (and non-blank) together: a lone
/// `OPENASR_CATALOG_FILE` without a declared identity, or vice versa, is a
/// misconfiguration, not a valid override. Rather than silently dropping half
/// the config or guessing an identity, that case returns `(None, Some(warning))`
/// so the caller can surface the warning (stderr, log, ...) instead of
/// quietly changing trust behavior; a fully-set pair returns
/// `(Some(override), None)`, and an unset pair returns `(None, None)`.
///
/// This function has no loading side effects of its own -- callers still
/// route the actual load through [`load_local_catalog_file_with_identity`].
pub fn resolve_local_catalog_env_override() -> (Option<LocalCatalogEnvOverride>, Option<String>) {
    let file = env::var(OPENASR_CATALOG_FILE_ENV_VAR)
        .ok()
        .filter(|value| !value.trim().is_empty());
    let identity = env::var(OPENASR_CATALOG_IDENTITY_ENV_VAR)
        .ok()
        .filter(|value| !value.trim().is_empty());
    match (file, identity) {
        (Some(path), Some(identity)) => (
            Some(LocalCatalogEnvOverride {
                path: PathBuf::from(path),
                identity,
            }),
            None,
        ),
        (Some(_), None) => (
            None,
            Some(format!(
                "{OPENASR_CATALOG_FILE_ENV_VAR} is set without {OPENASR_CATALOG_IDENTITY_ENV_VAR}; ignoring {OPENASR_CATALOG_FILE_ENV_VAR} (both must be set together)."
            )),
        ),
        (None, Some(_)) => (
            None,
            Some(format!(
                "{OPENASR_CATALOG_IDENTITY_ENV_VAR} is set without {OPENASR_CATALOG_FILE_ENV_VAR}; ignoring {OPENASR_CATALOG_IDENTITY_ENV_VAR} (both must be set together)."
            )),
        ),
        (None, None) => (None, None),
    }
}

/// Whether the runtime should prefer the embedded catalog snapshot over the
/// network/cache tier, chosen purely by catalog_epoch freshness. Split out as a
/// pure function so the epoch-max policy is unit-testable without live signing.
///
/// SECURITY: this is a freshness preference only, never a rollback relaxation.
/// The embedded snapshot is only ever *loaded* through
/// [`load_embedded_signed_catalog`], which runs the same `enforce_catalog_epoch`
/// rollback guard as any other source (it refuses an embedded epoch below the
/// stored floor). Here we additionally require the embedded epoch to be STRICTLY
/// newer than the epoch the network/cache tier just established, so a lower/equal
/// embedded snapshot can never displace a newer catalog the device already has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuntimeCatalogChoice {
    Network,
    Embedded,
}

fn choose_runtime_catalog(
    network_epoch: Option<u64>,
    embedded_epoch: Option<u64>,
) -> RuntimeCatalogChoice {
    match (embedded_epoch, network_epoch) {
        (Some(embedded), Some(network)) if embedded > network => RuntimeCatalogChoice::Embedded,
        _ => RuntimeCatalogChoice::Network,
    }
}

/// Resolve the catalog the runtime should use, picking the signature-verified
/// source with the HIGHEST `catalog_epoch` across the network/on-disk-cache tier
/// ([`load_model_catalog`], which already falls back to the on-disk cache and the
/// embedded snapshot when offline) and the embedded signed snapshot as an
/// epoch-max floor.
///
/// Effect: in a release build the embedded epoch is <= production, so the network
/// catalog wins and users get the latest models; in a local preview build that
/// embeds a catalog AHEAD of production, the embedded snapshot wins (test
/// unreleased models with zero infrastructure). Offline with no cache, the
/// embedded snapshot is the permanent floor so the runtime still starts.
///
/// Scoped to the canonical [`default_catalog_url`]: an explicit override URL is
/// honored verbatim, never silently replaced by the bundled catalog. Anti-rollback
/// is unchanged (see [`choose_runtime_catalog`]).
pub fn resolve_runtime_catalog(
    catalog_url: Option<&str>,
    openasr_home: impl AsRef<Path>,
) -> Result<ModelCatalog, CatalogError> {
    let home = openasr_home.as_ref();
    let network = load_model_catalog(catalog_url, home)?;
    // The epoch-max embedded floor only applies to the canonical catalog: an
    // explicit override is authoritative on its own.
    if catalog_url.is_some_and(|url| url != DEFAULT_CATALOG_URL) {
        return Ok(network);
    }
    let embedded_epoch = embedded_catalog_fingerprint().ok().map(|(_, epoch)| epoch);
    // The stored epoch reflects what the network/cache tier just enforced/recorded.
    let network_epoch =
        catalog_security::read_catalog_epoch(&catalog_security::default_catalog_epoch_path(home))
            .ok()
            .flatten();
    match choose_runtime_catalog(network_epoch, embedded_epoch) {
        RuntimeCatalogChoice::Embedded => Ok(load_embedded_signed_catalog(home).unwrap_or(network)),
        RuntimeCatalogChoice::Network => Ok(network),
    }
}

/// Parse + validate a catalog document, tolerating forward-compatible data the
/// wire format allows a future catalog epoch to carry:
///
/// - Any string in `languages` (no enum, never validated/filtered here) --
///   an unrecognized recognition/dialect code just displays as its raw code.
/// - An unrecognized `kind` / `license_class` / capability `role` / backend
///   `vendor` / backend file `role`: the affected model or backend is hidden
///   (dropped) rather than failing the whole parse -- see
///   [`filter_forward_compatible_catalog`].
/// - Any JSON object key this build's structs don't declare: `ModelCatalog`
///   and `CatalogModel` carry no `#[serde(deny_unknown_fields)]`, so serde
///   already ignores an unrecognized field.
///
/// Still fails closed (`Err`) for a genuinely broken/incompatible document:
/// malformed JSON, a missing *required* field, an unsupported
/// `schema_version`, or a structurally invalid entry that survives filtering
/// (bad hex digest, URL not pinned to `hf_repo`/`hf_revision`, ...) --
/// `validate_model_catalog` below is unchanged for those. See
/// `docs/CATALOG_COMPATIBILITY.md` for the full contract and
/// `registry::load_model_catalog` for how a caller that gets `Err` here
/// degrades to a cached/embedded catalog instead of failing to start.
pub fn parse_model_catalog(contents: &str, source: &str) -> Result<ModelCatalog, CatalogError> {
    let mut catalog: ModelCatalog =
        serde_json::from_str(contents).map_err(|source_error| CatalogError::ParseCatalog {
            catalog_source: source.to_string(),
            source_error,
        })?;
    for note in filter_forward_compatible_catalog(&mut catalog) {
        // Library consumers may have no stderr or a launcher-owned pipe whose
        // reader has closed. A compatibility note must not turn an otherwise
        // valid catalog load into a panic, including during GUI startup.
        let _ = writeln!(std::io::stderr().lock(), "openasr: {note}");
    }
    validate_model_catalog(&catalog, source)?;
    Ok(catalog)
}

/// Drops catalog entries this build cannot safely interpret rather than
/// failing the whole catalog parse over one entry from a newer catalog epoch:
/// a model whose `kind`, `license_class`, or (for a `capability-pack`)
/// capability `role` deserialized to the tolerant `Unknown` catch-all (see
/// each enum's `#[serde(other)]` variant), or a backend pack whose `vendor`
/// activation state or any file's `role` did the same. `license_class` and capability `role`
/// can gate what a client is allowed to show/download/stage, so "hide" (not
/// "show with a guessed value") is the only safe degrade.
///
/// Returns human-readable notes for the caller to log. ABI schema mismatches
/// are counted in one summary per load, rather than one line per historical pack;
/// never panics. Deliberately does NOT touch `languages` -- a plain
/// `Vec<String>`, any code (including one this build has no curated label
/// for) is always tolerated and displayed as-is, no filtering needed. See
/// `docs/CATALOG_COMPATIBILITY.md`.
fn filter_forward_compatible_catalog(catalog: &mut ModelCatalog) -> Vec<String> {
    let mut notes = Vec::new();
    let mut incompatible_abi_counts = BTreeMap::<u32, usize>::new();
    catalog.models.retain(|model| {
        if model.kind == CatalogModelKind::Unknown {
            notes.push(format!(
                "catalog: hiding model '{}': unrecognized kind (needs a newer OpenASR build)",
                model.id
            ));
            return false;
        }
        if model.license_class == LicenseClass::Unknown {
            notes.push(format!(
                "catalog: hiding model '{}': unrecognized license_class (needs a newer OpenASR build)",
                model.id
            ));
            return false;
        }
        if let Some(capability) = &model.capability
            && capability.role == CatalogCapabilityRole::Unknown
        {
            notes.push(format!(
                "catalog: hiding model '{}': unrecognized capability role (needs a newer OpenASR build)",
                model.id
            ));
            return false;
        }
        true
    });
    catalog.backends.retain(|backend| {
        if backend.vendor == CatalogBackendVendor::Unknown {
            notes.push(format!(
                "catalog: hiding backend '{}': unrecognized vendor (needs a newer OpenASR build)",
                backend.id
            ));
            return false;
        }
        if backend.activation.state == CatalogBackendActivationState::Unknown {
            notes.push(format!(
                "catalog: hiding backend '{}': unrecognized activation state (needs a newer OpenASR build)",
                backend.id
            ));
            return false;
        }
        if backend.host_abi.schema_version != BACKEND_HOST_ABI_SCHEMA_VERSION {
            *incompatible_abi_counts.entry(backend.host_abi.schema_version).or_default() += 1;
            return false;
        }
        if backend
            .files
            .iter()
            .any(|file| file.role == CatalogBackendFileRole::Unknown)
        {
            notes.push(format!(
                "catalog: hiding backend '{}': unrecognized file role (needs a newer OpenASR build)",
                backend.id
            ));
            return false;
        }
        true
    });
    if !incompatible_abi_counts.is_empty() {
        let count: usize = incompatible_abi_counts.values().sum();
        let schemas = incompatible_abi_counts
            .iter()
            .map(|(schema, count)| format!("{schema}: {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        notes.push(format!(
            "catalog: hiding {count} backend packs with unsupported host ABI schemas ({schemas}); this build supports {BACKEND_HOST_ABI_SCHEMA_VERSION}"
        ));
    }
    notes
}

pub fn resolve_catalog_pull(
    catalog: &ModelCatalog,
    request: &CatalogPullRequest,
) -> Result<ResolvedCatalogPull, CatalogError> {
    resolve_catalog_pull_with_profile(catalog, request, None)
}

/// Resolve a backend reference (the backend `id`) against the catalog's
/// `backends[]` to the pack to download. Errors list the available backend ids
/// so a typo gets an actionable message, mirroring model resolution.
pub fn resolve_catalog_backend_pull(
    catalog: &ModelCatalog,
    reference: &str,
) -> Result<ResolvedCatalogBackendPull, BackendResolutionError> {
    if catalog.backends.is_empty() {
        return Err(BackendResolutionError::NoBackends);
    }
    let reference = reference.trim();
    let backend = catalog
        .backends
        .iter()
        .find(|backend| backend.id == reference)
        .ok_or_else(|| BackendResolutionError::UnknownBackend {
            reference: reference.to_string(),
            available: catalog
                .backends
                .iter()
                .map(|backend| backend.id.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        })?;
    ensure_catalog_backend_available(backend)?;
    Ok(resolved_catalog_backend_pull(backend))
}

/// Resolve the one fat pack authored for a provider and neutral-host ABI,
/// before downloading it. Target and driver-API proof deliberately happen
/// after installation through the module's side-effect-free live probe.
pub fn resolve_catalog_backend_pull_for_host(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    host_abi: &BackendHostAbi,
) -> Result<ResolvedCatalogBackendPull, BackendResolutionError> {
    let mut matches = catalog
        .backends
        .iter()
        .filter(|backend| backend.vendor == vendor)
        .filter(|backend| host_abi.is_compatible_with(&backend.host_abi))
        .collect::<Vec<_>>();
    let vendor_label = backend_vendor_label(vendor).to_string();
    if matches.is_empty() {
        return Err(BackendResolutionError::NoCompatibleBackend {
            vendor: vendor_label,
            host_fingerprint: host_abi.fingerprint.clone(),
            device_target: "post-install-live-probe".to_string(),
        });
    }
    ensure_matching_backends_available(&matches)?;
    matches.retain(|backend| matches!(backend.availability(), BackendAvailability::Available));
    if matches.len() > 1 {
        matches.sort_by(|left, right| left.id.cmp(&right.id));
        return Err(BackendResolutionError::AmbiguousCompatibleBackend {
            vendor: vendor_label,
            host_fingerprint: host_abi.fingerprint.clone(),
            device_target: "post-install-live-probe".to_string(),
            matches: matches
                .iter()
                .map(|backend| backend.id.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        });
    }
    Ok(resolved_catalog_backend_pull(matches[0]))
}

/// Resolve exactly one backend pack compatible with the current neutral host
/// and, when present, the current GPU architecture. Ambiguity fails closed;
/// catalog order must never silently decide which native DLL enters a process.
pub fn resolve_compatible_catalog_backend_pull(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    host_abi: &BackendHostAbi,
    device_target: Option<&str>,
) -> Result<ResolvedCatalogBackendPull, BackendResolutionError> {
    resolve_compatible_catalog_backend_pull_for_driver(
        catalog,
        vendor,
        host_abi,
        device_target,
        None,
    )
}

/// Resolve one exact backend pack using the signed host ABI, device target,
/// and (for CUDA) the driver-API floor.
///
/// CUDA probes OS `nvcuda.dll`, so a pack that declares `min_driver_api` is
/// never selected when the caller cannot provide a parseable current driver
/// at or above that floor.
///
/// HIP discovery LoadLibrary's the signed vendor zip from the same catalog
/// row, so `hipDriverGetVersion` is the pack's own runtime, not the user's
/// kernel driver. HIP matches on vendor + host ABI + exact target only.
pub fn resolve_compatible_catalog_backend_pull_for_driver(
    catalog: &ModelCatalog,
    vendor: CatalogBackendVendor,
    host_abi: &BackendHostAbi,
    device_target: Option<&str>,
    current_driver: Option<&str>,
) -> Result<ResolvedCatalogBackendPull, BackendResolutionError> {
    let mut matches = catalog
        .backends
        .iter()
        .filter(|backend| backend.vendor == vendor)
        .filter(|backend| host_abi.is_compatible_with(&backend.host_abi))
        .filter(|backend| match backend.vendor {
            CatalogBackendVendor::Cuda | CatalogBackendVendor::Hip => {
                device_target.is_some_and(|target| backend.targets.as_slice() == [target])
            }
            CatalogBackendVendor::Cpu | CatalogBackendVendor::Vulkan => backend.targets.is_empty(),
            CatalogBackendVendor::Unknown => false,
        })
        .filter(|backend| match backend.vendor {
            CatalogBackendVendor::Hip => true,
            _ => backend.min_driver_api.as_deref().is_none_or(|minimum| {
                current_driver.is_some_and(|current| driver_version_at_least(current, minimum))
            }),
        })
        .collect::<Vec<_>>();
    let vendor = backend_vendor_label(vendor).to_string();
    let device_target = device_target.unwrap_or("any").to_string();
    if matches.is_empty() {
        return Err(BackendResolutionError::NoCompatibleBackend {
            vendor,
            host_fingerprint: host_abi.fingerprint.clone(),
            device_target,
        });
    }
    ensure_matching_backends_available(&matches)?;
    matches.retain(|backend| matches!(backend.availability(), BackendAvailability::Available));
    if matches.len() > 1 {
        matches.sort_by(|left, right| left.id.cmp(&right.id));
        return Err(BackendResolutionError::AmbiguousCompatibleBackend {
            vendor,
            host_fingerprint: host_abi.fingerprint.clone(),
            device_target,
            matches: matches
                .iter()
                .map(|backend| backend.id.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        });
    }
    Ok(resolved_catalog_backend_pull(matches[0]))
}

/// Driver floor forwarded into the ggml live probe/load.
///
/// CUDA compares against OS nvcuda. HIP's live runtime is the signed vendor
/// zip already selected by catalog identity; do not re-apply `min_driver_api`
/// there (`ggml-backend-reg.cpp` treats a null/empty minimum as no floor).
/// `probe_exact_backend_plugin_candidate` / `load_exact_backend_plugin` apply
/// this at the FFI boundary so a caller cannot pass the catalog floor through.
pub(crate) fn live_backend_driver_floor(
    vendor: CatalogBackendVendor,
    min_driver_api: Option<&str>,
) -> Option<&str> {
    match vendor {
        CatalogBackendVendor::Hip => None,
        _ => min_driver_api,
    }
}

pub(crate) fn is_canonical_vulkan_qualification_target(target: &str) -> bool {
    let Some(rest) = target.strip_prefix("vk_caps_") else {
        return false;
    };
    let parts = rest.split('_').collect::<Vec<_>>();
    parts.len() == 3
        && parts[0].len() == 8
        && parts[1].len() == 8
        && parts[2].len() == 32
        && parts.iter().all(|part| {
            part.bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        })
}

fn driver_version_at_least(current: &str, minimum: &str) -> bool {
    fn parse(value: &str) -> Option<Vec<u64>> {
        let value = value.trim();
        if value.is_empty() {
            return None;
        }
        value
            .split('.')
            .map(|part| {
                (!part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
                    .then(|| part.parse::<u64>().ok())
                    .flatten()
            })
            .collect()
    }

    let (Some(mut current), Some(mut minimum)) = (parse(current), parse(minimum)) else {
        return false;
    };
    let width = current.len().max(minimum.len());
    current.resize(width, 0);
    minimum.resize(width, 0);
    current >= minimum
}

fn backend_vendor_label(vendor: CatalogBackendVendor) -> &'static str {
    match vendor {
        CatalogBackendVendor::Cpu => "cpu",
        CatalogBackendVendor::Vulkan => "vulkan",
        CatalogBackendVendor::Hip => "hip",
        CatalogBackendVendor::Cuda => "cuda",
        CatalogBackendVendor::Unknown => "unknown",
    }
}

fn ensure_catalog_backend_available(
    backend: &CatalogBackend,
) -> Result<(), BackendResolutionError> {
    match backend.availability() {
        BackendAvailability::Available => Ok(()),
        BackendAvailability::RequiresUpdate {
            min_cli_version,
            current_cli_version,
        } => Err(BackendResolutionError::BackendRequiresNewerCli {
            backend_id: backend.id.clone(),
            min_cli_version,
            current_cli_version,
        }),
    }
}

fn ensure_matching_backends_available(
    matches: &[&CatalogBackend],
) -> Result<(), BackendResolutionError> {
    if matches
        .iter()
        .any(|backend| matches!(backend.availability(), BackendAvailability::Available))
    {
        return Ok(());
    }
    let backend = matches
        .iter()
        .min_by(|left, right| left.id.cmp(&right.id))
        .expect("caller checked non-empty backend matches");
    ensure_catalog_backend_available(backend)
}

fn resolved_catalog_backend_pull(backend: &CatalogBackend) -> ResolvedCatalogBackendPull {
    ResolvedCatalogBackendPull {
        backend_id: backend.id.clone(),
        vendor: backend.vendor,
        version: backend.version.clone(),
        display_name: backend.display_name.clone(),
        min_cli_version: backend.min_cli_version.clone(),
        host_abi: backend.host_abi.clone(),
        targets: backend.targets.clone(),
        min_driver_api: backend.min_driver_api.clone(),
        activation: backend.activation.clone(),
        files: backend.files.clone(),
    }
}

/// Like [`resolve_catalog_pull`], but when the request carries no explicit quant
/// and `device_profile` is `Some`, the default quant becomes the device-recommended
/// one (the largest quant whose peak RSS fits the budget) instead of the catalog's
/// static `recommended_quant`. An explicit `:quant` / `--quant` always wins.
pub fn resolve_catalog_pull_with_profile(
    catalog: &ModelCatalog,
    request: &CatalogPullRequest,
    device_profile: Option<CatalogQuantRecommendationProfile>,
) -> Result<ResolvedCatalogPull, CatalogError> {
    let requested = request.reference.trim();
    if requested.is_empty() {
        return Err(CatalogError::InvalidPullReference(
            request.reference.clone(),
        ));
    }
    let (model_ref, reference_quant) = parse_catalog_pull_reference(requested)?;
    let quant_ref = match (
        reference_quant,
        request
            .quant
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty()),
    ) {
        (Some(left), Some(right)) => {
            if canonical_quant_tag(left) != canonical_quant_tag(right) {
                return Err(CatalogError::ConflictingQuant {
                    reference_quant: left.to_string(),
                    option_quant: right.to_string(),
                });
            }
            Some(canonical_quant_tag(left).to_string())
        }
        (Some(value), _) | (_, Some(value)) => Some(canonical_quant_tag(value).to_string()),
        (None, None) => None,
    };
    let model = resolve_catalog_model(catalog, model_ref, request.size.as_deref())?;
    // Forward-compat gate: the catalog lists models newer than this build can run
    // (so the market can surface them as "update to use"), but actually pulling one
    // is refused with a clear message rather than downloading a pack we can't load.
    if let ModelAvailability::RequiresUpdate {
        min_cli_version,
        current_cli_version,
    } = model.availability()
    {
        return Err(CatalogError::ModelRequiresNewerCli {
            model_id: model.id.clone(),
            min_cli_version,
            current_cli_version,
        });
    }
    let quant = match (quant_ref.as_deref(), device_profile) {
        // No explicit quant + a device profile: pick the device-recommended quant.
        (None, Some(profile)) => recommend_catalog_quant(model, profile)?,
        // Explicit quant, or no profile: keep the static catalog default behavior.
        (explicit, _) => resolve_catalog_quant(model, explicit)?,
    };

    Ok(ResolvedCatalogPull::from_model_and_quant(
        model,
        quant,
        requested.to_string(),
    ))
}

pub fn load_registry(path: impl AsRef<Path>) -> Result<Vec<ModelCard>, RegistryError> {
    let path = path.as_ref();
    if !path.exists() {
        return Err(RegistryError::MissingDirectory(path.to_path_buf()));
    }

    let entries = fs::read_dir(path).map_err(|source| RegistryError::ReadDirectory {
        path: path.to_path_buf(),
        source,
    })?;
    let mut cards = Vec::new();

    for entry in entries {
        let entry = entry.map_err(|source| RegistryError::ReadDirectory {
            path: path.to_path_buf(),
            source,
        })?;
        let card_path = entry.path();
        if card_path.extension().and_then(|ext| ext.to_str()) != Some("toml") {
            continue;
        }

        let contents =
            fs::read_to_string(&card_path).map_err(|source| RegistryError::ReadCard {
                path: card_path.clone(),
                source,
            })?;
        let card: ModelCard =
            toml::from_str(&contents).map_err(|source| RegistryError::ParseCard {
                path: card_path.clone(),
                source,
            })?;
        validation::validate_card(&card_path, &card)?;
        cards.push(card);
    }

    cards.sort_by(|left: &ModelCard, right| {
        match (
            left.id.as_str() == DEFAULT_MODEL_ID,
            right.id.as_str() == DEFAULT_MODEL_ID,
        ) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => left.id.cmp(&right.id),
        }
    });
    validation::validate_unique_ids(&cards)?;
    validation::validate_variant_index(&cards)?;
    Ok(cards)
}

#[derive(Debug, Error)]
pub enum RuntimeRegistryError {
    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
}

/// The runtime model registry -- the flat model-id list plus display metadata
/// every server/CLI resolution path needs -- resolved so a RELEASE binary is
/// self-contained and never depends on a source-tree `model-registry/` path.
///
/// Resolution order:
/// 1. [`OPENASR_REGISTRY_DIR_ENV`] override (dev/`cargo run` fast iteration) ->
///    load the on-disk cards. Never set in a bundle/release.
/// 2. Otherwise DERIVE the cards from the signed model catalog: the `catalog` the
///    caller already resolved (carrying the epoch-max embedded floor from
///    [`resolve_runtime_catalog`]) when present, else the signature-verified
///    embedded snapshot ([`load_embedded_signed_catalog`]) as the permanent
///    offline floor. No filesystem source dependency, so a deployed binary with
///    no `model-registry/` directory still resolves and lists models.
///
/// Family/alias resolution stays catalog-first (`resolve_runtime_model_ref`); the
/// derived registry only supplies the flat id list and display metadata, so each
/// derived card is its own family (`family_name() == id`, matching the committed
/// cards) and never collapses `whisper-*` into one ambiguous family.
pub fn runtime_registry(
    catalog: Option<&ModelCatalog>,
) -> Result<Vec<ModelCard>, RuntimeRegistryError> {
    if let Some(dir) = registry_dir_override() {
        return Ok(load_registry(dir)?);
    }
    match catalog {
        Some(catalog) => Ok(model_cards_from_catalog(catalog)?),
        None => {
            let home = crate::home::openasr_home().map_err(|_| {
                RegistryError::MissingDirectory(PathBuf::from(
                    "<embedded catalog: OPENASR_HOME unresolved>",
                ))
            })?;
            let embedded = load_embedded_signed_catalog(&home)?;
            Ok(model_cards_from_catalog(&embedded)?)
        }
    }
}

/// Derive the runtime [`ModelCard`] list from a resolved signed catalog. Every
/// `public` catalog entry becomes one card; the derivation is the empirically
/// verified 1:1 projection of the on-disk cards:
/// - `family = None` so `family_name()` falls back to `id` (the committed cards
///   set no family; using `catalog.family` would collapse `whisper-*` into one
///   family and break resolution/listing -- see [`runtime_registry`]).
/// - `variant.quantization = recommended_quant`; tag/format/role and
///   default_variant/backend/quality_profile are the same constants the on-disk
///   cards default to.
///
/// Non-public (staged) entries are intentionally excluded: the runtime registry
/// only advertises released models.
pub fn model_cards_from_catalog(catalog: &ModelCatalog) -> Result<Vec<ModelCard>, RegistryError> {
    let mut cards: Vec<ModelCard> = catalog
        .models
        .iter()
        .filter(|model| model.public)
        .map(model_card_from_catalog)
        .collect();
    cards.sort_by(|left: &ModelCard, right| {
        match (
            left.id.as_str() == DEFAULT_MODEL_ID,
            right.id.as_str() == DEFAULT_MODEL_ID,
        ) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => left.id.cmp(&right.id),
        }
    });
    validation::validate_unique_ids(&cards)?;
    validation::validate_variant_index(&cards)?;
    Ok(cards)
}

fn model_card_from_catalog(model: &CatalogModel) -> ModelCard {
    ModelCard {
        id: model.id.clone(),
        // Deliberately None: family_name() falls back to id, keeping each model
        // its own family exactly like the committed cards.
        family: None,
        default_variant: Some(default_model_variant_tag()),
        variant: Some(ModelVariantMetadata {
            tag: default_model_variant_tag(),
            format: default_model_variant_format(),
            quantization: Some(model.recommended_quant.clone()),
            role: default_model_variant_role(),
        }),
        display_name: model.display_name.clone(),
        backend: default_model_backend(),
        task: default_model_task(),
        languages: model.languages.clone(),
        size: model.size.clone(),
        recommended_hardware: default_model_recommended_hardware(),
        license: model.license.clone(),
        features: default_model_features(),
        quality_profile: default_model_quality_profile(),
        source: format!(
            "Published OpenASR packs: {HUGGING_FACE_BASE_URL}{}",
            model.hf_repo
        ),
    }
}

fn read_catalog_source(source: &str) -> Result<String, CatalogError> {
    // Transport dispatch shares `classify_catalog_identity` with trust-root
    // selection (`verify_catalog_manifest_for_source`) so the two can never
    // drift apart on a future scheme -- see that function's doc comment.
    if catalog_security::classify_catalog_identity(source)
        == catalog_security::CatalogSourceKind::Remote
    {
        let client = http::blocking_client(CATALOG_HTTP_CONNECT_TIMEOUT, CATALOG_HTTP_TIMEOUT)
            .map_err(|error| CatalogError::ReadCatalog {
                catalog_source: source.to_string(),
                message: http::error_message(&error),
            })?;
        let url = http::apply_catalog_endpoint(source);
        return get_https_text(&client, source, &url);
    }

    if let Some(path) = source.strip_prefix("file://") {
        return fs::read_to_string(path).map_err(|error| CatalogError::ReadCatalog {
            catalog_source: source.to_string(),
            message: error.to_string(),
        });
    }

    if source.starts_with("http://") {
        return Err(CatalogError::ReadCatalog {
            catalog_source: source.to_string(),
            message: "catalog URLs must use https://; http:// is not accepted".to_string(),
        });
    }

    fs::read_to_string(source).map_err(|error| CatalogError::ReadCatalog {
        catalog_source: source.to_string(),
        message: error.to_string(),
    })
}

fn get_https_text(
    client: &reqwest::blocking::Client,
    catalog_source: &str,
    url: &str,
) -> Result<String, CatalogError> {
    let response = client
        .get(url)
        .send()
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|error| CatalogError::ReadCatalog {
            catalog_source: catalog_source.to_string(),
            message: http::error_message(&error),
        })?;
    response.text().map_err(|error| CatalogError::ReadCatalog {
        catalog_source: catalog_source.to_string(),
        message: http::error_message(&error),
    })
}

fn fetch_and_verify_catalog_pair(
    identity: &str,
    client: &reqwest::blocking::Client,
    catalog_url: &str,
    signature_url: &str,
) -> Result<(String, String, catalog_security::VerifiedCatalogSignature), CatalogError> {
    let contents = get_https_text(client, identity, catalog_url)?;
    let manifest_contents = get_https_text(client, identity, signature_url)?;
    let signature = verify_catalog_manifest_for_source(identity, &contents, &manifest_contents)
        .map_err(|error| CatalogError::CatalogSecurity {
            catalog_source: identity.to_string(),
            message: error.to_string(),
        })?;
    Ok((contents, manifest_contents, signature))
}

fn fetch_verified_remote_catalog(
    source: &str,
    home: &Path,
    preference: transport::CatalogTransportPreference,
) -> Result<(String, VerifiedCatalogManifestContents), CatalogError> {
    let catalog_urls = transport::catalog_transport_urls(source, preference);
    let signature_source = catalog_security::catalog_signature_source(source);
    let signature_urls = transport::catalog_transport_urls(&signature_source, preference);
    let pairs: Vec<(String, String)> = catalog_urls.into_iter().zip(signature_urls).collect();
    let client = http::blocking_client(CATALOG_HTTP_CONNECT_TIMEOUT, CATALOG_HTTP_TIMEOUT)
        .map_err(|error| CatalogError::ReadCatalog {
            catalog_source: source.to_string(),
            message: http::error_message(&error),
        })?;
    let (contents, manifest_contents, signature) =
        race_verified_catalog_pairs(source, client, pairs)?;
    catalog_security::enforce_catalog_epoch_for_verified(home, &signature).map_err(|error| {
        CatalogError::CatalogSecurity {
            catalog_source: source.to_string(),
            message: error.to_string(),
        }
    })?;
    Ok((
        contents,
        VerifiedCatalogManifestContents {
            manifest_contents,
            signature,
        },
    ))
}

fn race_verified_catalog_pairs(
    identity: &str,
    client: reqwest::blocking::Client,
    pairs: Vec<(String, String)>,
) -> Result<(String, String, catalog_security::VerifiedCatalogSignature), CatalogError> {
    if pairs.is_empty() {
        return Err(CatalogError::ReadCatalog {
            catalog_source: identity.to_string(),
            message: "no catalog transport URL was available".to_string(),
        });
    }
    if pairs.len() == 1 {
        let (catalog_url, signature_url) = &pairs[0];
        return fetch_and_verify_catalog_pair(identity, &client, catalog_url, signature_url);
    }
    let (tx, rx) = mpsc::channel();
    let pair_count = pairs.len();
    for (catalog_url, signature_url) in pairs {
        let tx = tx.clone();
        let client = client.clone();
        let identity_owned = identity.to_string();
        std::thread::Builder::new()
            .name("openasr-catalog-race".to_string())
            .spawn(move || {
                let _ = tx.send(fetch_and_verify_catalog_pair(
                    &identity_owned,
                    &client,
                    &catalog_url,
                    &signature_url,
                ));
            })
            .map_err(|error| CatalogError::ReadCatalog {
                catalog_source: identity.to_string(),
                message: error.to_string(),
            })?;
    }
    drop(tx);
    let mut last_error = None;
    let mut remaining = pair_count;
    while remaining > 0 {
        match rx.recv() {
            Ok(Ok(value)) => return Ok(value),
            Ok(Err(error)) => {
                last_error = Some(error);
                remaining -= 1;
            }
            Err(_) => break,
        }
    }
    Err(last_error.unwrap_or_else(|| CatalogError::ReadCatalog {
        catalog_source: identity.to_string(),
        message: "catalog race produced no result".to_string(),
    }))
}

struct VerifiedCatalogManifestContents {
    manifest_contents: String,
    signature: catalog_security::VerifiedCatalogSignature,
}

/// Selects which signing keys a `catalog_url`/identity may be trusted under,
/// via the single shared [`catalog_security::classify_catalog_identity`]:
/// [`catalog_security::CatalogSourceKind::Remote`] (`https://`) sources are
/// restricted to the production-only root (the widely-known local-dev key
/// must never authorize a network catalog), while
/// [`catalog_security::CatalogSourceKind::Local`] (`file://`, a bare
/// filesystem path, or any other non-production identity -- i.e. anything
/// reached only through an explicit local `catalog_url` override, or asserted
/// by a caller as a non-production identity) additionally accepts the public
/// local-dev key. See the doc comment on `CATALOG_SIGNATURE_LOCAL_DEV_KEY_ID`
/// for why that key carries no confidentiality risk, and
/// [`classify_catalog_identity`]'s doc comment for why `read_catalog_source`
/// must classify through the same function.
///
/// [`classify_catalog_identity`]: catalog_security::classify_catalog_identity
fn verify_catalog_manifest_for_source(
    source: &str,
    catalog_contents: &str,
    manifest_contents: &str,
) -> Result<catalog_security::VerifiedCatalogSignature, catalog_security::CatalogSecurityError> {
    match catalog_security::classify_catalog_identity(source) {
        catalog_security::CatalogSourceKind::Remote => {
            catalog_security::verify_catalog_signature_manifest(
                catalog_contents,
                manifest_contents,
                source,
            )
        }
        catalog_security::CatalogSourceKind::Local => {
            catalog_security::verify_local_catalog_signature_manifest(
                catalog_contents,
                manifest_contents,
                source,
            )
        }
    }
}

fn read_and_verify_catalog_manifest(
    source: &str,
    home: &Path,
    contents: &str,
) -> Result<VerifiedCatalogManifestContents, CatalogError> {
    let manifest_source = catalog_security::catalog_signature_source(source);
    let manifest_contents =
        read_catalog_source(&manifest_source).map_err(|error| CatalogError::CatalogSecurity {
            catalog_source: source.to_string(),
            message: error.to_string(),
        })?;
    let verified = match verify_catalog_manifest_for_source(source, contents, &manifest_contents) {
        Ok(verified) => verified,
        Err(error) => {
            return Err(CatalogError::CatalogSecurity {
                catalog_source: source.to_string(),
                message: error.to_string(),
            });
        }
    };
    catalog_security::enforce_catalog_epoch_for_verified(home, &verified).map_err(|error| {
        CatalogError::CatalogSecurity {
            catalog_source: source.to_string(),
            message: error.to_string(),
        }
    })?;
    Ok(VerifiedCatalogManifestContents {
        manifest_contents,
        signature: verified,
    })
}

/// Degrade tier for [`load_model_catalog`]/[`load_local_catalog_file_with_identity`]
/// once their primary source fails: tries the on-disk signed cache, then the
/// embedded snapshot, recording [`catalog_security::record_catalog_degraded`]
/// (with a clear stderr line) on whichever tier actually succeeds, so the
/// daemon still starts instead of bricking on a bad primary source -- see
/// `docs/CATALOG_COMPATIBILITY.md`'s "fallback chain" section.
fn load_cached_signed_catalog(
    source: &str,
    home: &Path,
    cache_path: &Path,
    error: CatalogError,
) -> Result<ModelCatalog, CatalogError> {
    match load_signed_catalog_from_cache(source, home, cache_path, &error) {
        Ok(catalog) => {
            let reason = format!(
                "using the on-disk cached catalog at '{}' because the primary source failed: {error}",
                cache_path.display()
            );
            let _ = writeln!(std::io::stderr().lock(), "openasr: warning: {reason}");
            catalog_security::record_catalog_degraded(home, "cache", &reason);
            Ok(catalog)
        }
        Err(cache_error) => {
            // Final tier: the signed catalog snapshot compiled into the binary, so
            // a fresh *offline* install with no network and no on-disk cache still
            // shows the (signature-verified) model list. Scoped to the canonical
            // default catalog — an explicit OPENASR_CATALOG_URL override is honoured,
            // not silently replaced with the bundled official catalog.
            if source == DEFAULT_CATALOG_URL
                && let Ok(catalog) = load_embedded_signed_catalog(home)
            {
                let reason = format!(
                    "using the embedded offline catalog because neither the primary source nor the on-disk cache were usable: {cache_error}"
                );
                eprintln!("openasr: warning: {reason}");
                catalog_security::record_catalog_degraded(home, "embedded", &reason);
                return Ok(catalog);
            }
            Err(cache_error)
        }
    }
}

fn load_signed_catalog_from_cache(
    source: &str,
    home: &Path,
    cache_path: &Path,
    error: &CatalogError,
) -> Result<ModelCatalog, CatalogError> {
    let cached =
        fs::read_to_string(cache_path).map_err(|cache_error| CatalogError::ReadCatalog {
            catalog_source: source.to_string(),
            message: format!(
                "{error}; no usable signed cache at '{}': {cache_error}",
                cache_path.display()
            ),
        })?;
    let verified = read_and_verify_cached_catalog_manifest(source, home, &cached, error)?;
    parse_and_check_production_catalog(source, &cached, &verified).map_err(|parse_error| {
        CatalogError::CatalogSecurity {
            catalog_source: source.to_string(),
            message: format!("{error}; cached catalog rejected: {parse_error}"),
        }
    })
}

/// Load the signed catalog snapshot embedded in the binary at build time. Used as
/// the last-resort offline fallback (after the network source and the on-disk
/// cache) so a device that has never been online still sees the model list. The
/// embedded bytes are signature-verified against the canonical [`DEFAULT_CATALOG_URL`].
///
/// The embedded snapshot is a BOOT-LOCAL candidate (see
/// [`catalog_security::enforce_boot_catalog_epoch_for_verified`]): if its
/// epoch sits below this machine's recorded floor -- e.g. an older release
/// reinstalled over a newer one -- it degrades (records
/// [`catalog_security::record_catalog_degraded`], logs a warning) rather than
/// failing closed, so this last-resort tier can never itself brick the
/// daemon. Any OTHER verification failure (signature, structure) still fails
/// closed.
///
/// Also the CLI's network-free source for advertised model metadata (the
/// `openasr show` language block and the `transcribe --language` pre-check): those
/// must never trigger a catalog download, so they prefer a local/env override and
/// fall back to this embedded snapshot rather than [`load_model_catalog`].
pub fn load_embedded_signed_catalog(home: &Path) -> Result<ModelCatalog, CatalogError> {
    let verified = catalog_security::verify_catalog_signature_manifest(
        EMBEDDED_CATALOG_JSON,
        EMBEDDED_CATALOG_SIGNATURE_JSON,
        DEFAULT_CATALOG_URL,
    )
    .map_err(|error| CatalogError::CatalogSecurity {
        catalog_source: DEFAULT_CATALOG_URL.to_string(),
        message: format!("embedded catalog rejected: {error}"),
    })?;
    match catalog_security::enforce_boot_catalog_epoch_for_verified(home, &verified) {
        Ok(catalog_security::BootEpochOutcome::Current) => {}
        Ok(catalog_security::BootEpochOutcome::BelowFloor { floor }) => {
            let reason = format!(
                "embedded catalog epoch {} is below the epoch floor {floor} recorded on this machine; using it anyway as a degraded boot candidate rather than refusing to start (see docs/CATALOG_COMPATIBILITY.md)",
                verified.catalog_epoch
            );
            let _ = writeln!(std::io::stderr().lock(), "openasr: warning: {reason}");
            catalog_security::record_catalog_degraded(home, "embedded", &reason);
        }
        Err(error) => {
            return Err(CatalogError::CatalogSecurity {
                catalog_source: DEFAULT_CATALOG_URL.to_string(),
                message: format!("embedded catalog rejected: {error}"),
            });
        }
    }
    parse_model_catalog(EMBEDDED_CATALOG_JSON, "<embedded catalog>")
}

/// Qualification by shipped artifact must not touch the home catalog or its
/// epoch floor. An invalid embedded snapshot cannot authorize an optimization.
pub(crate) fn embedded_model_quants(id: &str) -> Option<Vec<CatalogQuant>> {
    embedded_catalog_fingerprint().ok()?;
    parse_model_catalog(EMBEDDED_CATALOG_JSON, "<embedded catalog>")
        .ok()?
        .models
        .into_iter()
        .find(|model| model.id == id)
        .map(|model| model.quants)
}

/// The embedded bundled catalog's signature-verified `(catalog_sha256,
/// catalog_epoch)` fingerprint, with no filesystem side effects (unlike
/// [`load_embedded_signed_catalog`], this never touches the on-disk
/// epoch-rollback guard). Used by packaging tooling (the CLI's hidden
/// `catalog-fingerprint` introspection command) to confirm a prebuilt
/// sidecar binary's embedded catalog matches a copied catalog resource
/// before it ships, without needing to run the binary's normal load path.
pub fn embedded_catalog_fingerprint() -> Result<(String, u64), CatalogError> {
    let verified = catalog_security::verify_catalog_signature_manifest(
        EMBEDDED_CATALOG_JSON,
        EMBEDDED_CATALOG_SIGNATURE_JSON,
        DEFAULT_CATALOG_URL,
    )
    .map_err(|error| CatalogError::CatalogSecurity {
        catalog_source: DEFAULT_CATALOG_URL.to_string(),
        message: format!("embedded catalog rejected: {error}"),
    })?;
    Ok((verified.catalog_sha256, verified.catalog_epoch))
}

/// Verifies the on-disk signed cache's manifest and returns the verified
/// signature (so the caller can additionally run
/// [`parse_and_check_production_catalog`]'s staged-entries guard). Kept
/// STRICT on the epoch floor (unlike the boot-local candidates) -- the cache
/// mirrors what a REMOTE fetch previously verified and recorded, the same
/// trust tier a network source gets, not a locally-reinstalled build's own
/// baked-in snapshot.
fn read_and_verify_cached_catalog_manifest(
    source: &str,
    home: &Path,
    cached: &str,
    original_error: &CatalogError,
) -> Result<catalog_security::VerifiedCatalogSignature, CatalogError> {
    let manifest_path = catalog_security::default_catalog_signature_cache_path(home);
    let manifest_contents =
        fs::read_to_string(&manifest_path).map_err(|cache_error| CatalogError::ReadCatalog {
            catalog_source: source.to_string(),
            message: format!(
                "{original_error}; no usable signed cache manifest at '{}': {cache_error}",
                manifest_path.display()
            ),
        })?;
    let verified = verify_catalog_manifest_for_source(source, cached, &manifest_contents).map_err(
        |error| CatalogError::CatalogSecurity {
            catalog_source: source.to_string(),
            message: format!("{original_error}; cached catalog rejected: {error}"),
        },
    )?;
    catalog_security::enforce_catalog_epoch_for_verified(home, &verified).map_err(|error| {
        CatalogError::CatalogSecurity {
            catalog_source: source.to_string(),
            message: format!("{original_error}; cached catalog rejected: {error}"),
        }
    })?;
    Ok(verified)
}

fn cache_catalog(home: &Path, cache_path: &Path, contents: &str) -> Result<(), CatalogError> {
    fs::create_dir_all(home).map_err(|source| CatalogError::CreateHome {
        path: home.to_path_buf(),
        source,
    })?;
    atomic_file::write_file_atomically(cache_path, contents.as_bytes()).map_err(|source| {
        CatalogError::CacheCatalog {
            path: cache_path.to_path_buf(),
            source,
        }
    })
}

/// `advance_epoch_floor` is `false` only for a boot-local candidate accepted
/// below the recorded floor (see [`persist_catalog_cache`]'s doc comment) --
/// every other caller passes `true`.
fn cache_catalog_security(
    home: &Path,
    manifest_contents: &str,
    verified: &catalog_security::VerifiedCatalogSignature,
    advance_epoch_floor: bool,
) -> Result<(), CatalogError> {
    catalog_security::cache_catalog_manifest(home, manifest_contents).map_err(|error| {
        CatalogError::CatalogSecurity {
            catalog_source: catalog_security::default_catalog_signature_cache_path(home)
                .display()
                .to_string(),
            message: error.to_string(),
        }
    })?;
    if !advance_epoch_floor {
        return Ok(());
    }
    // Gated by `participates_in_epoch_floor`: a local-dev-key-verified catalog
    // must never advance the shared production anti-rollback floor (see the
    // doc comment on that function for the persistent DoS this closes).
    catalog_security::record_catalog_epoch_for_verified(home, verified).map_err(|error| {
        CatalogError::CatalogSecurity {
            catalog_source: catalog_security::default_catalog_epoch_path(home)
                .display()
                .to_string(),
            message: error.to_string(),
        }
    })
}

fn validate_model_catalog(catalog: &ModelCatalog, source: &str) -> Result<(), CatalogError> {
    if catalog.schema_version != SUPPORTED_CATALOG_SCHEMA_VERSION {
        return Err(CatalogError::UnsupportedSchema {
            found: catalog.schema_version,
        });
    }
    if catalog.models.is_empty() {
        return Err(CatalogError::InvalidCatalog(
            "catalog must contain at least one model".to_string(),
        ));
    }
    for model in &catalog.models {
        if model.id.trim().is_empty() {
            return Err(CatalogError::InvalidCatalog(
                "model id must not be empty".to_string(),
            ));
        }
        validate_catalog_model_kind(model)?;
        validate_catalog_hf_repo(model)?;
        validate_catalog_min_cli_version_format(model)?;
        validate_catalog_min_core_version_format(model)?;
        if model.hf_revision.len() != 40
            || !model
                .hf_revision
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(CatalogError::InvalidCatalog(format!(
                "model '{}' hf_revision must be a 40 hex character commit sha",
                model.id
            )));
        }
        if model.quants.is_empty() {
            return Err(CatalogError::InvalidCatalog(format!(
                "model '{}' must contain at least one quant",
                model.id
            )));
        }
        if !model
            .quants
            .iter()
            .any(|quant| quant.quant == model.recommended_quant)
        {
            return Err(CatalogError::MissingRecommendedQuant {
                model_id: model.id.clone(),
                quant: model.recommended_quant.clone(),
            });
        }
        for quant in &model.quants {
            if quant.quant.trim().is_empty()
                || quant.suffix.trim().is_empty()
                || quant.pull.trim().is_empty()
            {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' contains an empty quant selector",
                    model.id
                )));
            }
            if quant.pull != format!("{}:{}", model.id, quant.suffix) {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' quant '{}' pull must be '<id>:<suffix>'",
                    model.id, quant.quant
                )));
            }
            if quant.filename.contains('/')
                || quant.filename.contains('\\')
                || !quant.filename.ends_with(".oasr")
            {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' quant '{}' filename must be a local .oasr basename",
                    model.id, quant.quant
                )));
            }
            if quant.size_bytes == 0 {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' quant '{}' size_bytes must be greater than zero",
                    model.id, quant.quant
                )));
            }
            if !quant.url.starts_with("https://") {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' quant '{}' URL must use https://",
                    model.id, quant.quant
                )));
            }
            let expected_url = format!(
                "{HUGGING_FACE_BASE_URL}{}/resolve/{}/{}",
                model.hf_repo, model.hf_revision, quant.filename
            );
            if quant.url != expected_url {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' quant '{}' URL must be pinned to hf_repo, hf_revision, and filename",
                    model.id, quant.quant
                )));
            }
            for mirror in &quant.mirrors {
                validate_catalog_mirror_url(model, quant, mirror)?;
            }
            if quant.sha256.len() != 64
                || !quant.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' quant '{}' sha256 must be 64 hex characters",
                    model.id, quant.quant
                )));
            }
        }
    }
    for backend in &catalog.backends {
        validate_catalog_backend(backend, source)?;
    }
    if let Some(approvals) = &catalog.execution_approvals {
        execution_approvals::validate_catalog_execution_approvals(catalog, approvals)?;
    }
    Ok(())
}

/// Validate a downloadable backend pack entry: identity fields present, a
/// MAJOR.MINOR.PATCH gate, exactly one plugin file, and per-file integrity
/// (local basename, https URL, non-zero size, 64-hex sha256). Archive files must
/// declare a safe relative `extract_subdir` (no absolute / `..` traversal); the
/// other roles must not. Mirrors the model-quant checks above.
/// Production catalogs may only point at https payloads. A local-dev
/// `file://` catalog identity may also point at `file://` payloads so a
/// HIP/CUDA candidate pack can be installed offline.
pub(crate) fn backend_file_url_is_allowed(source: &str, url: &str) -> bool {
    url.starts_with("https://") || (source.starts_with("file://") && url.starts_with("file://"))
}

fn validate_catalog_backend(backend: &CatalogBackend, source: &str) -> Result<(), CatalogError> {
    if backend.id.trim().is_empty() {
        return Err(CatalogError::InvalidCatalog(
            "backend id must not be empty".to_string(),
        ));
    }
    if backend.version.trim().is_empty() {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' version must not be empty",
            backend.id
        )));
    }
    if backend.display_name.trim().is_empty() {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' display_name must not be empty",
            backend.id
        )));
    }
    if parse_semver_triplet(&backend.min_cli_version).is_none() {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' min_cli_version must be MAJOR.MINOR.PATCH",
            backend.id
        )));
    }
    validate_catalog_backend_activation(backend)?;
    validate_catalog_backend_targets(backend)?;
    let host_abi = &backend.host_abi;
    if host_abi.schema_version != BACKEND_HOST_ABI_SCHEMA_VERSION {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' host_abi schema {} is not supported by this build",
            backend.id, host_abi.schema_version
        )));
    }
    for (field, value) in [
        ("fingerprint", host_abi.fingerprint.as_str()),
        ("openasr_ffi_sha256", host_abi.openasr_ffi_sha256.as_str()),
        (
            "openasr_extension_sha256",
            host_abi.openasr_extension_sha256.as_str(),
        ),
        (
            "compile_flags_sha256",
            host_abi.compile_flags_sha256.as_str(),
        ),
    ] {
        if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' host_abi.{field} must be 64 hex characters",
                backend.id
            )));
        }
    }
    if !host_abi.has_valid_host_surface() {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' host_abi.ggml_host_surface_sha256 must be 64 lowercase hex characters",
            backend.id
        )));
    }
    if !host_abi.has_valid_provenance() {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' host_abi.ggml_revision and ggml_headers_sha256 must be 40 and 64 lowercase hex characters",
            backend.id
        )));
    }
    if host_abi.target.trim().is_empty()
        || host_abi.crt.trim().is_empty()
        || host_abi.toolchain.trim().is_empty()
        || host_abi.ggml_backend_api_version == 0
    {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' host_abi identity is incomplete",
            backend.id
        )));
    }
    if backend.files.is_empty() {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' must contain at least one file",
            backend.id
        )));
    }
    let plugin_count = backend
        .files
        .iter()
        .filter(|file| file.role == CatalogBackendFileRole::Plugin)
        .count();
    if plugin_count != 1 {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' must declare exactly one plugin file (found {plugin_count})",
            backend.id
        )));
    }
    let mut seen_filenames = std::collections::BTreeSet::new();
    for file in &backend.files {
        if file.filename.trim().is_empty()
            || file.filename.contains('/')
            || file.filename.contains('\\')
        {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' file name '{}' must be a non-empty local basename",
                backend.id, file.filename
            )));
        }
        if !seen_filenames.insert(file.filename.as_str()) {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' declares duplicate file '{}'",
                backend.id, file.filename
            )));
        }
        if !backend_file_url_is_allowed(source, &file.url) {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' file '{}' URL must use https://",
                backend.id, file.filename
            )));
        }
        if file.size_bytes == 0 {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' file '{}' size_bytes must be greater than zero",
                backend.id, file.filename
            )));
        }
        if file.sha256.len() != 64 || !file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' file '{}' sha256 must be 64 hex characters",
                backend.id, file.filename
            )));
        }
        match file.role {
            CatalogBackendFileRole::Archive => {
                let subdir = file.extract_subdir.as_deref().unwrap_or("").trim();
                if subdir.is_empty() {
                    return Err(CatalogError::InvalidCatalog(format!(
                        "backend '{}' archive '{}' must declare extract_subdir",
                        backend.id, file.filename
                    )));
                }
                let unsafe_path = subdir.starts_with('/')
                    || subdir.starts_with('\\')
                    || subdir.contains(':')
                    || subdir
                        .split(['/', '\\'])
                        .any(|component| component.is_empty() || component == "..");
                if unsafe_path {
                    return Err(CatalogError::InvalidCatalog(format!(
                        "backend '{}' archive '{}' extract_subdir must be a safe relative path",
                        backend.id, file.filename
                    )));
                }
                let tree_sha = file.extracted_tree_sha256.as_deref().unwrap_or("");
                if tree_sha.len() != 64 || !tree_sha.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    return Err(CatalogError::InvalidCatalog(format!(
                        "backend '{}' archive '{}' extracted_tree_sha256 must be 64 hex characters",
                        backend.id, file.filename
                    )));
                }
            }
            CatalogBackendFileRole::Plugin | CatalogBackendFileRole::Runtime => {
                if file.extract_subdir.is_some() {
                    return Err(CatalogError::InvalidCatalog(format!(
                        "backend '{}' file '{}' has extract_subdir but is not an archive",
                        backend.id, file.filename
                    )));
                }
                if file.extracted_tree_sha256.is_some() {
                    return Err(CatalogError::InvalidCatalog(format!(
                        "backend '{}' file '{}' has extracted_tree_sha256 but is not an archive",
                        backend.id, file.filename
                    )));
                }
            }
            // Unreachable in the normal `parse_model_catalog` pipeline:
            // `filter_forward_compatible_catalog` drops a backend carrying an
            // unrecognized file role before this validation runs. Kept as a
            // typed error (not a panic) in case a future caller invokes this
            // validation directly on an unfiltered catalog.
            CatalogBackendFileRole::Unknown => {
                return Err(CatalogError::InvalidCatalog(format!(
                    "backend '{}' file '{}' has an unrecognized role",
                    backend.id, file.filename
                )));
            }
        }
    }
    Ok(())
}

fn validate_catalog_backend_activation(backend: &CatalogBackend) -> Result<(), CatalogError> {
    let bindings = [
        (
            "qualification_source_catalog_sha256",
            backend
                .activation
                .qualification_source_catalog_sha256
                .as_deref(),
        ),
        (
            "hardware_evidence_sha256",
            backend.activation.hardware_evidence_sha256.as_deref(),
        ),
        (
            "correctness_matrix_sha256",
            backend.activation.correctness_matrix_sha256.as_deref(),
        ),
        (
            "correctness_receipts_sha256",
            backend.activation.correctness_receipts_sha256.as_deref(),
        ),
    ];
    let present = bindings.iter().filter(|(_, value)| value.is_some()).count();
    let qualified_target = backend.activation.qualified_device_target.as_deref();
    let qualified_driver = backend.activation.qualified_driver_version.as_deref();
    let qualifiers_complete = qualified_target.is_some() && qualified_driver.is_some();
    let qualifiers_absent = qualified_target.is_none() && qualified_driver.is_none();
    match backend.activation.state {
        CatalogBackendActivationState::PublishedInert
        | CatalogBackendActivationState::LocalTrial => {
            if present != 0 || !qualifiers_absent {
                return Err(CatalogError::InvalidCatalog(format!(
                    "backend '{}' is published-inert or local-trial but carries qualification bindings",
                    backend.id
                )));
            }
        }
        CatalogBackendActivationState::Qualified => {
            let hardware_complete = backend
                .activation
                .qualification_source_catalog_sha256
                .is_some()
                && backend.activation.hardware_evidence_sha256.is_some();
            let correctness_absent = backend.activation.correctness_matrix_sha256.is_none()
                && backend.activation.correctness_receipts_sha256.is_none();
            if !hardware_complete || !qualifiers_complete || !correctness_absent {
                return Err(CatalogError::InvalidCatalog(format!(
                    "backend '{}' qualified activation must carry source, hardware, target, and driver bindings only",
                    backend.id
                )));
            }
        }
        CatalogBackendActivationState::Activated => {
            if present != bindings.len() || !qualifiers_complete {
                return Err(CatalogError::InvalidCatalog(format!(
                    "backend '{}' activated bindings are incomplete",
                    backend.id
                )));
            }
        }
        CatalogBackendActivationState::Revoked => {
            let preserved_hardware = backend
                .activation
                .qualification_source_catalog_sha256
                .is_some()
                && backend.activation.hardware_evidence_sha256.is_some()
                && qualifiers_complete
                && backend.activation.correctness_matrix_sha256.is_none()
                && backend.activation.correctness_receipts_sha256.is_none();
            let preserved_activation = present == bindings.len() && qualifiers_complete;
            if (present != 0 || !qualifiers_absent) && !preserved_hardware && !preserved_activation
            {
                return Err(CatalogError::InvalidCatalog(format!(
                    "backend '{}' revoked qualification bindings are partial",
                    backend.id
                )));
            }
        }
        CatalogBackendActivationState::Unknown => {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' has an unsupported activation state",
                backend.id
            )));
        }
    }
    for (field, value) in bindings {
        if let Some(value) = value
            && (value.len() != 64
                || !value
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
        {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' activation.{field} must be lowercase 64-hex",
                backend.id
            )));
        }
    }
    if let (Some(target), Some(driver)) = (qualified_target, qualified_driver) {
        let safe_target = (3..=128).contains(&target.len())
            && target.bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b'_' | b'-' | b'.' | b':')
            });
        let safe_driver = (1..=64).contains(&driver.len())
            && driver
                .split('.')
                .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()));
        let target_matches_vendor = match backend.vendor {
            CatalogBackendVendor::Cuda | CatalogBackendVendor::Hip => {
                backend.targets.as_slice() == [target]
            }
            CatalogBackendVendor::Vulkan => is_canonical_vulkan_qualification_target(target),
            CatalogBackendVendor::Cpu | CatalogBackendVendor::Unknown => false,
        };
        if !safe_target || !safe_driver || !target_matches_vendor {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' has invalid qualified target/driver identity",
                backend.id
            )));
        }
    }
    Ok(())
}

fn validate_catalog_backend_targets(backend: &CatalogBackend) -> Result<(), CatalogError> {
    let canonical_target = match backend.vendor {
        CatalogBackendVendor::Cuda => {
            let [target] = backend.targets.as_slice() else {
                return Err(CatalogError::InvalidCatalog(format!(
                    "backend '{}' must declare exactly one target-scoped CUDA architecture",
                    backend.id
                )));
            };
            let digits = target.strip_prefix("sm_").unwrap_or_default();
            (matches!(digits.len(), 2 | 3) && digits.bytes().all(|byte| byte.is_ascii_digit()))
                .then_some(target)
        }
        CatalogBackendVendor::Hip => {
            let [target] = backend.targets.as_slice() else {
                return Err(CatalogError::InvalidCatalog(format!(
                    "backend '{}' must declare exactly one target-scoped HIP architecture",
                    backend.id
                )));
            };
            let digits = target.strip_prefix("gfx").unwrap_or_default();
            ((3..=5).contains(&digits.len()) && digits.bytes().all(|byte| byte.is_ascii_digit()))
                .then_some(target)
        }
        CatalogBackendVendor::Cpu | CatalogBackendVendor::Vulkan => {
            if backend.targets.is_empty() {
                return Ok(());
            }
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' must not declare CUDA/HIP device targets",
                backend.id
            )));
        }
        CatalogBackendVendor::Unknown => {
            return Err(CatalogError::InvalidCatalog(format!(
                "backend '{}' has an unsupported vendor",
                backend.id
            )));
        }
    };
    if canonical_target.is_none() {
        return Err(CatalogError::InvalidCatalog(format!(
            "backend '{}' has a non-canonical device target",
            backend.id
        )));
    }
    Ok(())
}

fn validate_catalog_model_kind(model: &CatalogModel) -> Result<(), CatalogError> {
    if model.kind != CatalogModelKind::AsrModel && model.speaker_source.is_some() {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' has speaker_source but kind is not asr-model",
            model.id
        )));
    }
    match (model.kind, model.capability.as_ref()) {
        (CatalogModelKind::AsrModel, None) => {
            validate_no_translation_metadata(model)?;
            Ok(())
        }
        (CatalogModelKind::AsrModel, Some(_)) => Err(CatalogError::InvalidCatalog(format!(
            "model '{}' has capability metadata but kind is asr-model",
            model.id
        ))),
        (CatalogModelKind::CapabilityPack, None) => Err(CatalogError::InvalidCatalog(format!(
            "model '{}' is kind capability-pack but has no capability metadata",
            model.id
        ))),
        (CatalogModelKind::CapabilityPack, Some(capability)) => {
            if capability.feature.trim().is_empty() {
                return Err(CatalogError::InvalidCatalog(format!(
                    "model '{}' capability.feature must not be empty",
                    model.id
                )));
            }
            validate_no_translation_metadata(model)?;
            Ok(())
        }
        (CatalogModelKind::TranslationModel, Some(_)) => {
            Err(CatalogError::InvalidCatalog(format!(
                "model '{}' has capability metadata but kind is translation-model",
                model.id
            )))
        }
        (CatalogModelKind::TranslationModel, None) => validate_translation_metadata(model),
        // Unreachable in the normal `parse_model_catalog` pipeline:
        // `filter_forward_compatible_catalog` drops a model with an
        // unrecognized `kind` before this validation runs. Kept as a typed
        // error (not a panic) in case a future caller invokes this
        // validation directly on an unfiltered catalog.
        (CatalogModelKind::Unknown, _) => Err(CatalogError::InvalidCatalog(format!(
            "model '{}' has an unrecognized kind",
            model.id
        ))),
    }
}

fn validate_no_translation_metadata(model: &CatalogModel) -> Result<(), CatalogError> {
    if !model.source_langs.is_empty() || !model.target_langs.is_empty() {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' has translation metadata but kind is not translation-model",
            model.id
        )));
    }
    Ok(())
}

fn validate_translation_metadata(model: &CatalogModel) -> Result<(), CatalogError> {
    validate_catalog_language_list(model, "source_langs", &model.source_langs)?;
    validate_catalog_language_list(model, "target_langs", &model.target_langs)?;
    for source in &model.source_langs {
        if model.target_langs.iter().any(|target| target == source) {
            return Err(CatalogError::InvalidCatalog(format!(
                "model '{}' translation source_langs and target_langs must not overlap",
                model.id
            )));
        }
    }
    for lang in model.source_langs.iter().chain(model.target_langs.iter()) {
        if !model
            .languages
            .iter()
            .any(|catalog_lang| catalog_lang == lang)
        {
            return Err(CatalogError::InvalidCatalog(format!(
                "model '{}' translation language '{lang}' must also appear in languages",
                model.id
            )));
        }
    }
    Ok(())
}

fn validate_catalog_language_list(
    model: &CatalogModel,
    field: &str,
    langs: &[String],
) -> Result<(), CatalogError> {
    if langs.is_empty() {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' translation {field} must not be empty",
            model.id
        )));
    }
    let mut seen = std::collections::BTreeSet::new();
    for lang in langs {
        if !(2..=3).contains(&lang.len()) || !lang.bytes().all(|byte| byte.is_ascii_lowercase()) {
            return Err(CatalogError::InvalidCatalog(format!(
                "model '{}' translation {field} contains invalid language code '{lang}'",
                model.id
            )));
        }
        if !seen.insert(lang) {
            return Err(CatalogError::InvalidCatalog(format!(
                "model '{}' translation {field} contains duplicate language code '{lang}'",
                model.id
            )));
        }
    }
    Ok(())
}

fn validate_catalog_mirror_url(
    model: &CatalogModel,
    quant: &CatalogQuant,
    mirror: &CatalogMirror,
) -> Result<(), CatalogError> {
    if mirror.source.trim().is_empty() {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' quant '{}' mirror source must not be empty",
            model.id, quant.quant
        )));
    }
    if !http::is_allowed_mirror_host(&mirror.url) {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' quant '{}' mirror URL host is not allowed",
            model.id, quant.quant
        )));
    }
    if mirror.source == "modelscope" && !MODELSCOPE_CATALOG_MIRRORS_ENABLED {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' quant '{}' ModelScope mirrors are disabled; use Hugging Face with the hf-mirror download source",
            model.id, quant.quant
        )));
    }
    Ok(())
}

fn validate_catalog_hf_repo(model: &CatalogModel) -> Result<(), CatalogError> {
    let mut parts = model.hf_repo.split('/');
    let owner = parts.next().unwrap_or_default();
    let repo = parts.next().unwrap_or_default();
    if parts.next().is_some() || !is_safe_hf_repo_segment(owner) || !is_safe_hf_repo_segment(repo) {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' hf_repo must use owner/repo with portable characters",
            model.id
        )));
    }
    Ok(())
}

fn is_safe_hf_repo_segment(value: &str) -> bool {
    !value.trim().is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

/// Validate that `min_cli_version` is well-formed (major.minor.patch). The version
/// *comparison* is intentionally NOT enforced here: a model requiring a newer
/// OpenASR than the running build must still load so the model market can list it
/// as "update to use" (see [`CatalogModel::availability`]); it is refused only at
/// pull time (`resolve_catalog_pull_with_profile`), never hidden or fail-the-catalog.
fn validate_catalog_min_cli_version_format(model: &CatalogModel) -> Result<(), CatalogError> {
    if parse_semver_triplet(&model.min_cli_version).is_none() {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' min_cli_version must use major.minor.patch",
            model.id
        )));
    }
    Ok(())
}

/// Validate the optional `min_core_version` gate is well-formed
/// (major.minor.patch) when present. Like `min_cli_version`, the version
/// *comparison* is intentionally NOT enforced here: a model requiring a newer
/// core runtime than the running build must still load so the market can list it
/// as "update to use" (see [`CatalogModel::availability`]); it is refused only at
/// pull time, never hidden or fail-the-catalog. Absent means "no constraint".
fn validate_catalog_min_core_version_format(model: &CatalogModel) -> Result<(), CatalogError> {
    if let Some(min_core_version) = &model.min_core_version
        && parse_semver_triplet(min_core_version).is_none()
    {
        return Err(CatalogError::InvalidCatalog(format!(
            "model '{}' min_core_version must use major.minor.patch",
            model.id
        )));
    }
    Ok(())
}

fn parse_semver_triplet(value: &str) -> Option<(u64, u64, u64)> {
    let core = value
        .trim()
        .split_once('-')
        .map_or(value.trim(), |(core, _)| core);
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn parse_catalog_pull_reference(value: &str) -> Result<(&str, Option<&str>), CatalogError> {
    let mut parts = value.split(':');
    let model_ref = parts.next().unwrap_or_default().trim();
    let quant = parts.next().map(str::trim);
    if model_ref.is_empty() || quant.is_some_and(str::is_empty) || parts.next().is_some() {
        return Err(CatalogError::InvalidPullReference(value.to_string()));
    }
    Ok((model_ref, quant))
}

fn resolve_catalog_model<'a>(
    catalog: &'a ModelCatalog,
    model_ref: &str,
    size: Option<&str>,
) -> Result<&'a CatalogModel, CatalogError> {
    let normalized = model_ref.trim();
    let size = size.map(str::trim).filter(|value| !value.is_empty());
    let series = catalog_series_spec(normalized);
    let effective_size = size.or_else(|| series.map(CatalogSeriesSpec::default_size));
    let matches: Vec<&CatalogModel> = catalog
        .models
        .iter()
        .filter(|model| model.public)
        .filter(|model| effective_size.is_none_or(|requested_size| model.size == requested_size))
        .filter(|model| {
            if let Some(spec) = series {
                spec.contains_family_size(&model.family, &model.size)
            } else {
                model.id == normalized
                    || model.pull_alias.as_deref() == Some(normalized)
                    || model.aliases.iter().any(|alias| alias == normalized)
            }
        })
        .collect();

    match matches.as_slice() {
        [model] => Ok(model),
        [] => Err(CatalogError::UnknownModel {
            reference: normalized.to_string(),
        }),
        many => Err(CatalogError::AmbiguousModelRef {
            reference: normalized.to_string(),
            available: many
                .iter()
                .map(|model| model.pull_recommended.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        }),
    }
}

fn resolve_catalog_quant<'a>(
    model: &'a CatalogModel,
    quant_ref: Option<&str>,
) -> Result<&'a CatalogQuant, CatalogError> {
    let selected = quant_ref.unwrap_or(model.recommended_quant.as_str());
    let selected_canonical = canonical_quant_tag(selected);
    model
        .quants
        .iter()
        .find(|quant| {
            canonical_quant_tag(&quant.quant) == selected_canonical
                || canonical_quant_tag(&quant.suffix) == selected_canonical
                || quant.pull == selected
        })
        .ok_or_else(|| CatalogError::UnknownQuant {
            model_id: model.id.clone(),
            quant: selected_canonical.to_string(),
            available: model
                .quants
                .iter()
                .map(|quant| quant.pull.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        })
}

fn catalog_quant_peak_rss_bytes(quant: &CatalogQuant) -> Option<u64> {
    quant
        .perf
        .as_ref()
        .and_then(|perf| perf.peak_rss_bytes)
        .filter(|value| *value > 0)
}

pub(crate) fn quant_quality_rank(quant: &str) -> u8 {
    match canonical_quant_tag(quant) {
        "f32" => 4,
        "fp16" => 3,
        "q8_0" => 2,
        "q4_k" => 1,
        "q3_k" => 0,
        _ => 0,
    }
}

fn catalog_quant_quality_rank(quant: &CatalogQuant) -> u8 {
    quant_quality_rank(&quant.quant)
}

impl ModelCard {
    pub fn family_name(&self) -> &str {
        self.family.as_deref().unwrap_or(&self.id)
    }

    pub fn variant_tag(&self) -> Option<&str> {
        self.variant.as_ref().map(|variant| variant.tag.as_str())
    }

    pub fn variant_format(&self) -> Option<&str> {
        self.variant.as_ref().map(|variant| variant.format.as_str())
    }

    pub fn variant_quantization(&self) -> Option<&str> {
        self.variant
            .as_ref()
            .and_then(|variant| variant.quantization.as_deref())
    }

    pub fn is_default_variant(&self) -> bool {
        self.default_variant
            .as_deref()
            .zip(self.variant_tag())
            .is_some_and(|(default_variant, tag)| default_variant == tag)
    }
}

pub fn parse_model_ref(value: &str) -> Result<ModelRef, ModelResolutionError> {
    resolution::parse_model_ref(value)
}

pub fn model_refs_match_with_optional_tag_alias(requested: &ModelRef, resolved: &ModelRef) -> bool {
    if requested.family != resolved.family {
        return false;
    }

    match (requested.tag.as_deref(), resolved.tag.as_deref()) {
        (None, None) => true,
        (None, Some(_)) => false,
        (Some(requested_tag), Some(resolved_tag)) => {
            canonical_quant_tag(requested_tag) == canonical_quant_tag(resolved_tag)
        }
        (Some(_), None) => false,
    }
}

pub fn model_reference_matches_resolved_source(requested: &str, resolved_source_id: &str) -> bool {
    let Ok(requested_ref) = parse_model_ref(requested) else {
        return false;
    };
    let Ok(resolved_ref) = parse_model_ref(resolved_source_id) else {
        return false;
    };
    model_refs_match_with_optional_tag_alias(&requested_ref, &resolved_ref)
}

pub fn resolve_registry_model_ref<'a>(
    cards: &'a [ModelCard],
    model_ref: &str,
) -> Result<ResolvedModel<'a>, ModelResolutionError> {
    resolution::resolve_registry_model_ref(cards, model_ref)
}

pub fn resolve_runtime_model_ref<'a>(
    cards: &'a [ModelCard],
    catalog: Option<&ModelCatalog>,
    model_ref: &str,
) -> Result<ResolvedRuntimeModelRef<'a>, RuntimeModelResolutionError> {
    if let Some(catalog) = catalog {
        match resolve_catalog_pull(
            catalog,
            &CatalogPullRequest {
                reference: model_ref.to_string(),
                quant: None,
                size: None,
            },
        ) {
            Ok(resolved) => {
                let card = cards.iter().find(|card| card.id == resolved.model_id);
                let runtime_model_id = runtime_model_id(&resolved.model_id, Some(&resolved.quant));
                return Ok(ResolvedRuntimeModelRef {
                    card,
                    requested: model_ref.to_string(),
                    model_id: resolved.model_id,
                    quant: Some(resolved.quant),
                    runtime_model_id,
                    pull: Some(resolved.pull),
                    source: RuntimeModelRefSource::Catalog,
                });
            }
            Err(catalog_error) => {
                return resolve_registry_model_ref(cards, model_ref)
                    .map(runtime_model_ref_from_registry)
                    .map_err(|_| RuntimeModelResolutionError::Catalog(catalog_error));
            }
        }
    }

    resolve_registry_model_ref(cards, model_ref)
        .map(runtime_model_ref_from_registry)
        .map_err(RuntimeModelResolutionError::Registry)
}

fn runtime_model_ref_from_registry<'a>(resolved: ResolvedModel<'a>) -> ResolvedRuntimeModelRef<'a> {
    let quant = resolved
        .card
        .variant_quantization()
        .map(canonical_quant_tag)
        .map(ToOwned::to_owned);
    let runtime_model_id = runtime_model_id(&resolved.card.id, quant.as_deref());
    ResolvedRuntimeModelRef {
        card: Some(resolved.card),
        requested: resolved.requested,
        model_id: resolved.card.id.clone(),
        quant,
        runtime_model_id,
        pull: None,
        source: RuntimeModelRefSource::Registry,
    }
}

fn runtime_model_id(model_id: &str, quant: Option<&str>) -> String {
    quant.map_or_else(
        || model_id.to_string(),
        |quant| format!("{model_id}:{quant}"),
    )
}

#[cfg(test)]
pub(crate) fn test_model_card(id: &str) -> ModelCard {
    ModelCard {
        id: id.to_string(),
        family: None,
        default_variant: None,
        variant: None,
        display_name: id.to_string(),
        backend: "native".to_string(),
        task: "transcription".to_string(),
        languages: vec!["en".to_string()],
        size: "tiny".to_string(),
        recommended_hardware: "CPU".to_string(),
        license: "MIT".to_string(),
        features: vec!["transcription".to_string()],
        quality_profile: "fastest".to_string(),
        source: "Native ASR Core planning metadata".to_string(),
    }
}

#[cfg(test)]
mod tests;
