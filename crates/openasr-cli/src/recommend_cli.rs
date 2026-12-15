//! Local-only advice. Model selection, installation, device activation and
//! runtime admission remain owned by their existing Core policies.
mod forecast;
mod probe;
mod profile;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, ensure};
use openasr_core::{
    BackendKind, CatalogModel, CatalogModelKind, CatalogPullRequest, CatalogQuant,
    EnumeratedComputeDevice, ExecutionProvider, InstalledPack, LicenseClass, ModelAvailability,
    ModelCatalog, NativeExecutionServices, ResponseFormat, TranscriptionTask, canonical_quant_tag,
    device::execution_policy::{ExecutionPlacement, FileExecutionPreference},
    enumerate_compute_devices_from_ggml, ggml_available_devices, host_available_memory_bytes,
    host_quant_recommendation_profile, host_total_memory_bytes, list_installed_packs, openasr_home,
    parse_model_ref, recommend_catalog_quant, resolve_catalog_pull,
};
use profile::Profile;
use serde::Serialize;
use std::{path::Path, sync::Arc};

#[derive(Debug, Default, clap::Args)]
pub(crate) struct Options {
    /// Limit results to a catalog model or exact model:quant.
    #[arg(long)]
    model: Option<String>,
    /// Filter by a language code in the model catalog, for example zh.
    #[arg(long)]
    language: Option<String>,
    /// Time one installed pack locally with a bundled recording.
    /// Saves device and short-file preferences for this pack only.
    #[arg(long)]
    calibrate: bool,
    /// Print the full device, memory and estimate report.
    #[arg(long)]
    json: bool,
    #[arg(hide = true, long, requires_all = ["model","json","calibrate"])]
    probe_device: Option<usize>,
    #[arg(hide = true, long, requires = "probe_device")]
    probe_restart: bool,
}

fn device_inventory() -> Vec<EnumeratedComputeDevice> {
    enumerate_compute_devices_from_ggml(&ggml_available_devices())
}

fn budget(total_budget: Option<u64>, free: Option<u64>) -> Option<u64> {
    match (total_budget, free) {
        (Some(total), Some(current)) => Some(total.min(current / 10 * 9)),
        (_, None) => None,
        _ => free.map(|bytes| bytes / 10 * 9),
    }
}

fn discrete(device: &EnumeratedComputeDevice) -> bool {
    device.ggml_kind == openasr_core::GgmlBackendKind::Gpu
        && device.provider != ExecutionProvider::Metal
}

fn windows_discrete_vulkan(device: &EnumeratedComputeDevice) -> bool {
    cfg!(windows) && device.provider == ExecutionProvider::Vulkan && discrete(device)
}

fn repeat_start(device: &EnumeratedComputeDevice, route_count: usize) -> bool {
    route_count > 1 && windows_discrete_vulkan(device)
}

fn dedicated_budget(device: &EnumeratedComputeDevice) -> Option<u64> {
    let m = device.memory?;
    let bytes = m.free_bytes.min(m.total_bytes) as u64;
    (bytes > 0).then_some(bytes / 10 * 9)
}

fn backend_override() -> bool {
    std::env::var("OPENASR_GGML_BACKEND")
        .is_ok_and(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"))
}

pub(crate) struct FilePlan(Vec<Arc<FileExecutionPreference>>);

impl FilePlan {
    pub(crate) fn for_files(&self, count: usize) -> Option<Arc<FileExecutionPreference>> {
        // Calibrated widths are powers of two ending in one. Dispatch the
        // smallest residual group first, leaving complete larger groups.
        // This preserves the priced work and input order, including when a
        // memory limit rules out an intermediate width.
        self.0
            .iter()
            .find(|p| {
                p.automatic_jobs
                    .is_none_or(|n| count.is_multiple_of(usize::from(n)))
            })
            .cloned()
    }
}

/// No device discovery or calibration I/O beyond a metadata miss on the
/// ordinary path. A local hint cannot activate a device or select a pack.
pub(crate) fn file_plan(
    services: &NativeExecutionServices,
    run: &crate::PreparedBackendRun,
    options: &crate::TranscribeCommandOptions<'_>,
    files: usize,
    audio_seconds: Option<f64>,
) -> Option<FilePlan> {
    if run.backend_kind != BackendKind::Native
        || audio_seconds.is_some_and(|s| s > openasr_core::NativeBackendBatch::MAX_CLIP_SECONDS)
        || options.model_pack.is_some()
        || options
            .language
            .as_deref()
            .is_some_and(|lang| !lang.eq_ignore_ascii_case("auto"))
        || options.benchmark
        || options.adapter.is_some()
        || options.diarize
        || options.word_timestamps_mode.is_some()
        || options.task == Some(TranscriptionTask::Translate)
        || options.longform != Default::default()
        || options.phrase_bias != Default::default()
        || options
            .formats
            .iter()
            .any(|f| matches!(f, ResponseFormat::Srt | ResponseFormat::Vtt))
        || backend_override()
    {
        return None;
    }
    let home = openasr_home().ok()?;
    let mut data = Profile::read(&home, &run.model_source.model_id)?;
    let devices = device_inventory();
    if !data.valid(devices.len()) {
        return None;
    }
    let catalog = catalog(&home).ok()?;
    let (model, quant) = catalog
        .models
        .iter()
        .filter(|m| eligible(m))
        .find_map(|m| {
            let q = m.quants.iter().find(|q| {
                q.sha256 == data.pack_sha256
                    && data.pull == format!("{}:{}", m.id, canonical_quant_tag(&q.quant))
            })?;
            Some((m, q))
        })?;
    let (routes, limit) = routes_for(services, model, &devices)?;
    if !data.follows_policy(&devices, &routes, limit)
        || (!data.complete && data.trials[0].device != routes[0].0)
    {
        return None;
    }
    let free = host_available_memory_bytes();
    data.restrict_windows(services, model, quant.size_bytes, &devices, free);
    let forecast = forecast::Forecast::load();
    let limits = forecast.limits(
        quant,
        budget(
            host_quant_recommendation_profile().memory_budget_bytes,
            free,
        ),
    );
    let selected = data.best(files, audio_seconds, options.jobs, limits, &devices)?;
    if !data.verified_change(&devices, routes[0], selected, options.jobs) {
        return None;
    }
    let device = devices.get(selected.device)?;
    let trial = data
        .trials
        .iter()
        .find(|t| t.device == selected.device && t.placement == selected.placement)?;
    let choices = trial
        .windows_from(selected, limits, &devices)
        .take(if options.jobs.is_some() {
            1
        } else {
            usize::MAX
        })
        .map(|c| {
            Arc::new(FileExecutionPreference {
                route: device.to_resolved_route().cache_key(),
                placement: selected.placement,
                primary_only: !data.complete,
                pack_sha256: data.pack_sha256.clone(),
                automatic_jobs: options.jobs.is_none().then_some(c.jobs),
            })
        })
        .collect();
    Some(FilePlan(choices))
}

type Route = (usize, ExecutionPlacement);

fn routes_for(
    services: &NativeExecutionServices,
    model: &CatalogModel,
    devices: &[EnumeratedComputeDevice],
) -> Option<(Vec<Route>, usize)> {
    let (plan, limit) = services.preview_file_execution(model, devices)?;
    let mut routes = Vec::new();
    for candidate in plan.candidates() {
        let route = &candidate.device.route;
        let index = devices
            .iter()
            .position(|device| device.to_resolved_route() == *route)?;
        // A public exact device selector uses the first eligible placement.
        if !routes.iter().any(|&(i, _)| i == index) {
            routes.push((index, candidate.placement));
        }
    }
    (!routes.is_empty()).then_some((routes, limit))
}

fn eligible(model: &CatalogModel) -> bool {
    model.public
        && !model.experimental
        && model.kind == CatalogModelKind::AsrModel
        && model.license_class == LicenseClass::Permissive
        && model.availability() == ModelAvailability::Available
}

struct Pack<'a> {
    model: &'a CatalogModel,
    quant: &'a CatalogQuant,
    runtime_id: String,
    installed: Option<&'a InstalledPack>,
    recommended: bool,
    routes: Vec<Route>,
    limit: usize,
}

fn candidates<'a>(
    services: &NativeExecutionServices,
    catalog: &'a ModelCatalog,
    installed: &'a [InstalledPack],
    devices: &[EnumeratedComputeDevice],
    args: &Options,
    memory: Option<u64>,
) -> Result<Vec<Pack<'a>>> {
    let selected = args
        .model
        .as_deref()
        .map(|name| -> Result<_> {
            let query = CatalogPullRequest {
                reference: name.to_owned(),
                size: None,
                quant: None,
            };
            let exact = resolve_catalog_pull(catalog, &query)?;
            let tag = parse_model_ref(name)?.tag.map(|_| exact.sha256);
            Ok((exact.model_id, tag))
        })
        .transpose()?;
    let mut rows = Vec::new();
    for model in &catalog.models {
        if !eligible(model)
            || selected.as_ref().is_some_and(|(id, _)| id != &model.id)
            || args.language.as_deref().is_some_and(|lang| {
                !lang.eq_ignore_ascii_case("auto")
                    && !model
                        .languages
                        .iter()
                        .any(|l| l.eq_ignore_ascii_case(lang.trim()))
            })
        {
            continue;
        }
        let Some((routes, limit)) = routes_for(services, model, devices) else {
            continue;
        };
        let primary = recommend_catalog_quant(
            model,
            openasr_core::CatalogQuantRecommendationProfile {
                memory_budget_bytes: memory,
            },
        )?;
        for quant in &model.quants {
            if selected
                .as_ref()
                .and_then(|(_, digest)| digest.as_ref())
                .is_some_and(|d| d != &quant.sha256)
            {
                continue;
            }
            let installed = installed.iter().find(|p| {
                p.model_id == model.id
                    && canonical_quant_tag(&p.quant) == canonical_quant_tag(&quant.quant)
                    && p.sha256 == quant.sha256
                    && p.size_bytes == quant.size_bytes
            });
            rows.push(Pack {
                model,
                quant,
                installed,
                limit,
                routes: routes.clone(),
                runtime_id: format!("{}:{}", model.id, canonical_quant_tag(&quant.quant)),
                recommended: primary.sha256 == quant.sha256,
            });
        }
    }
    ensure!(
        !rows.is_empty(),
        "No supported public ASR pack matched the model and language on this device"
    );
    Ok(rows)
}

#[derive(Serialize)]
struct Candidate<'a> {
    model_id: &'a str,
    quant: &'a str,
    pull: &'a str,
    size_bytes: u64,
    installed: bool,
    device: usize,
    provider: &'static str,
    #[serde(flatten)]
    estimate: forecast::Estimate,
    first_seconds: Option<f64>,
    restart_seconds: Option<f64>,
    probe_seconds: Option<f64>,
    warm_samples: Option<u8>,
    device_comparison_complete: Option<bool>,
    jobs: u8,
    batch_rtf: Option<f64>,
    batch_peak_rss_bytes: Option<u64>,
    batch_dedicated_commit_bytes: Option<u64>,
    #[serde(skip)]
    rank: (bool, bool, u8, bool, bool, bool, i64, bool),
}

impl Candidate<'_> {
    fn print(&self) {
        println!(
            "{} on {} ({} MiB pack)",
            self.pull,
            self.provider,
            self.size_bytes / 1_048_576
        );
        if let (Some(first), Some(length)) = (self.first_seconds, self.probe_seconds) {
            println!("  First decode {first:.2} s for a {length:.1} s recording");
        }
        if let Some(restart) = self.restart_seconds {
            println!("  First decode in a second process {restart:.2} s");
        }
        if let Some(rtf) = self.estimate.rtf {
            println!("  Warm RTF {rtf:.4} ({})", self.estimate.rtf_source);
        }
        if let Some(bytes) = self.estimate.peak_rss_bytes {
            println!(
                "  Peak process RSS {} MiB ({})",
                bytes / 1_048_576,
                self.estimate.rss_source
            );
        }
        if let Some(bytes) = self.estimate.reference_dedicated_bytes {
            println!(
                "  Dedicated GPU memory {} MiB (reference)",
                bytes / 1_048_576
            );
        }
        if let Some(bytes) = self.estimate.dedicated_commit_bytes {
            println!(
                "  Dedicated allocations tracked by OpenASR {} MiB",
                bytes / 1_048_576
            );
        }
        if self.device_comparison_complete == Some(false) {
            println!("  Partial calibration. Automatic device order unchanged.");
        }
        if let Some(rtf) = self.batch_rtf {
            println!(
                "  Short files: up to {} at a time, measured RTF {rtf:.4}",
                self.jobs
            );
        }
        if !self.installed {
            println!("  openasr pull {}", self.pull);
        } else if self.first_seconds.is_none() {
            println!("  openasr recommend --calibrate --model {}", self.pull);
        }
    }
}

fn calibrate(
    services: &Arc<NativeExecutionServices>,
    home: &Path,
    args: &Options,
    packs: &[Pack<'_>],
    devices: &[EnumeratedComputeDevice],
    (key, fingerprint_seconds): (&str, f64),
    memory: Option<u64>,
) -> Result<String> {
    ensure!(
        !backend_override(),
        "Unset OPENASR_GGML_BACKEND to calibrate automatic selection"
    );
    let pack = packs
        .iter()
        .filter(|p| p.installed.is_some())
        .min_by_key(|p| {
            (
                p.model.id != openasr_core::DEFAULT_MODEL_ID,
                !p.recommended,
                p.quant.size_bytes,
            )
        })
        .context(
            "Calibration requires an installed, catalog-matched public pack. Run openasr list",
        )?;
    ensure!(
        memory.is_some_and(|available| pack.quant.size_bytes < available),
        "Insufficient available host memory for this calibration"
    );
    let fixture = probe::fixture(pack.model)?;
    if let Some(device) = args.probe_device {
        let &(_, placement) = pack
            .routes
            .iter()
            .find(|&&(i, _)| i == device)
            .context("Device is outside this model's Auto policy")?;
        let t = probe::measure(
            services,
            pack,
            devices,
            device,
            placement,
            fixture,
            args.probe_restart,
        )?;
        ensure!(
            openasr_core::device::execution_policy::file_device_fingerprint(devices)
                == openasr_core::device::execution_policy::file_device_fingerprint(
                    &device_inventory()
                ),
            "Device inventory changed during calibration"
        );
        println!("{}", serde_json::to_string(&(key, &pack.quant.sha256, t))?);
        return Ok(pack.runtime_id.clone());
    }
    let mut trials = Vec::new();
    ensure!(
        pack.routes.len() <= profile::MAX_DEVICES,
        "Too many eligible devices to compare"
    );
    for &(index, placement) in &pack.routes {
        let device = &devices[index];
        if probe::target(devices, device).is_err() {
            eprintln!(
                "Skipping {}. Cannot identify a unique device.",
                device.provider
            );
            continue;
        }
        eprintln!(
            "Measuring {} on {} with {}...",
            pack.quant.pull, device.provider, fixture.0
        );
        let secondary_cpu = device.provider == ExecutionProvider::Cpu && !trials.is_empty();
        // Windows Vulkan can pay a large one-off startup cost. Compare
        // subsequent commands using a separate process on the same route.
        let observation = probe::isolated(
            &pack.quant.pull,
            index,
            key,
            &pack.quant.sha256,
            secondary_cpu,
            repeat_start(device, pack.routes.len()),
        )
        .with_context(|| {
            format!(
                "{} calibration failed. Existing preferences are unchanged",
                device.provider
            )
        })?;
        let Some(trial) = observation else {
            ensure!(
                secondary_cpu,
                "{} timed out. Existing preferences are unchanged",
                device.provider
            );
            eprintln!("CPU comparison timed out.");
            break;
        };
        ensure!(
            trial.placement == placement,
            "Placement changed during calibration"
        );
        trials.push(trial);
    }
    let complete = trials.len() == pack.routes.len();
    if !complete {
        if Profile::read(home, &pack.runtime_id).is_some_and(|p| {
            p.complete
                && p.matches(key, devices.len())
                && p.pack_sha256 == pack.quant.sha256
                && p.follows_policy(devices, &pack.routes, pack.limit)
        }) {
            eprintln!("Using the previous complete measurement.");
            return Ok(pack.runtime_id.clone());
        }
        // Retain the first measurable route for estimates. Only the current
        // primary may use its batch window when a comparison was incomplete.
        eprintln!("Keeping automatic device order.");
        trials.truncate(1);
    }
    let data = Profile::new(
        &pack.runtime_id,
        &pack.quant.sha256,
        key.to_owned(),
        fingerprint_seconds,
        trials,
        complete,
    )?;
    ensure!(
        data.matches(key, devices.len()) && data.follows_policy(devices, &pack.routes, pack.limit),
        "Invalid local measurement"
    );
    data.save(home)?;
    Ok(pack.runtime_id.clone())
}

fn catalog(home: &Path) -> Result<ModelCatalog> {
    let local = crate::catalog_cli::load_cli_model_catalog_for_run(home, true)?;
    crate::native_segment_cli::native_catalog_or_embedded(local, home)
}

/// Keep the existing, bounded first download and consent flow. Show what
/// the default pack could cost on the first automatic execution route.
pub(crate) fn show_bootstrap_cost(
    services: &NativeExecutionServices,
    catalog: &ModelCatalog,
    resolved: &openasr_core::ResolvedCatalogPull,
) {
    if backend_override() {
        return;
    }
    let devices = device_inventory();
    let budget = budget(
        host_quant_recommendation_profile().memory_budget_bytes,
        host_available_memory_bytes(),
    );
    let options = Options {
        model: Some(resolved.pull.clone()),
        ..Default::default()
    };
    let Ok(packs) = candidates(services, catalog, &[], &devices, &options, budget) else {
        return;
    };
    let Some(p) = packs.first().filter(|p| p.quant.sha256 == resolved.sha256) else {
        return;
    };
    let index = p.routes[0].0;
    let device = &devices[index];
    let estimate = forecast::Forecast::load().estimate(p.quant, index, device, None, budget);
    if estimate.fits_memory == Some(false) {
        eprintln!(
            "  This pack may exceed available memory. Use openasr recommend to compare smaller packs."
        );
    } else if let Some(peak) = estimate.peak_rss_bytes {
        eprintln!(
            "  {} reference peak RSS on {} is {} MiB. Run openasr recommend --calibrate after installation to test locally.",
            p.quant.pull,
            device.provider,
            peak / 1_048_576
        );
    }
}

pub(crate) fn show_first_choice(services: &Arc<NativeExecutionServices>) {
    if run(services, Options::default()).is_err() {
        println!("Use openasr recommend to check device and model compatibility.");
    }
}

fn rank_candidates<'a>(
    packs: &[Pack<'a>],
    devices: &[EnumeratedComputeDevice],
    forecast: &forecast::Forecast,
    samples: &std::collections::HashMap<String, Profile>,
    memory: Option<u64>,
    first_run: bool,
    calibrated: Option<&str>,
) -> Vec<Candidate<'a>> {
    let mut candidates = Vec::new();
    for p in packs {
        let profile = samples.get(&p.runtime_id);
        let limits = forecast.limits(p.quant, memory);
        let best = profile
            .filter(|v| v.complete)
            .and_then(|v| v.best(1, None, None, limits, devices));
        // Rank packs by the speed of the preferred route. A sibling's
        // warm rate must not overturn a measured first-file decision.
        let tier = |rate: Option<f64>| rate.map_or(1_u8, |r| if r < 1.0 { 2 } else { 0 });
        let mut speed = best.map(|v| tier(Some(v.rtf)));
        for (order, &(index, placement)) in p.routes.iter().enumerate() {
            let device = &devices[index];
            let t = profile.and_then(|d| {
                d.trials
                    .iter()
                    .find(|t| t.device == index && t.placement == placement)
            });
            let estimate = forecast.estimate(p.quant, index, device, t, memory);
            let batch = t
                .filter(|_| order == 0 || profile.is_some_and(|p| p.complete))
                .and_then(|sample| sample.for_invocation(8, None, None, profile?, limits, devices))
                .map(|(choice, _)| choice);
            let jobs = batch.map_or(1, |choice| choice.jobs);
            let rank = (
                calibrated == Some(p.runtime_id.as_str()),
                p.installed.is_some(),
                *speed.get_or_insert_with(|| tier(estimate.rtf)),
                first_run
                    && p.model.id == openasr_core::DEFAULT_MODEL_ID
                    && p.quant.quant == openasr_core::DEFAULT_MODEL_BOOTSTRAP_QUANT,
                p.model.recommended,
                p.recommended,
                p.model.sort_weight,
                best.map_or(order == 0, |choice| choice.device == index),
            );
            candidates.push(Candidate {
                model_id: &p.model.id,
                quant: &p.quant.quant,
                pull: &p.quant.pull,
                installed: p.installed.is_some(),
                size_bytes: p.quant.size_bytes,
                device: index,
                provider: device.provider.as_str(),
                estimate,
                first_seconds: t.map(|v| v.first_seconds),
                restart_seconds: t.and_then(|v| v.restart_seconds),
                probe_seconds: t.map(|v| v.probe_seconds),
                warm_samples: t.map(|v| v.serial_samples),
                device_comparison_complete: profile.map(|p| p.complete),
                jobs,
                batch_rtf: batch.filter(|c| c.jobs > 1).map(|c| c.rtf),
                batch_peak_rss_bytes: batch.filter(|c| c.jobs > 1).and_then(|c| c.rss),
                batch_dedicated_commit_bytes: batch
                    .filter(|c| c.jobs > 1)
                    .and_then(|c| c.dedicated_commit),
                rank,
            });
        }
    }
    candidates.sort_by_key(|c| std::cmp::Reverse((c.estimate.fits_memory == Some(true), c.rank)));
    candidates
}

pub(crate) fn run(services: &Arc<NativeExecutionServices>, args: Options) -> Result<()> {
    let home = openasr_home()?;
    let catalog = catalog(&home)?;
    let installed = list_installed_packs(&home)?;
    let devices = device_inventory();
    let free = host_available_memory_bytes();
    let memory = budget(
        host_quant_recommendation_profile().memory_budget_bytes,
        free,
    );
    let packs = candidates(services, &catalog, &installed, &devices, &args, memory)?;
    let (key, calibrated) = if args.calibrate {
        let start = std::time::Instant::now();
        let key = profile::fingerprint(&devices)?;
        let measurement = (key.as_str(), start.elapsed().as_secs_f64());
        let id = calibrate(
            services,
            &home,
            &args,
            &packs,
            &devices,
            measurement,
            memory,
        )?;
        if args.probe_device.is_some() {
            return Ok(());
        }
        (Some(key), Some(id))
    } else {
        // Reference-only recommendations still work without a stable
        // fingerprint. Never consult local measurements in that case.
        let key = if home.join("calibration").is_dir() {
            profile::fingerprint(&devices).ok()
        } else {
            None
        };
        (key, None)
    };
    let mut forecast = forecast::Forecast::load();
    let mut samples = std::collections::HashMap::new();
    for local in &installed {
        let id = format!("{}:{}", local.model_id, canonical_quant_tag(&local.quant));
        if let Some(key) = key.as_deref()
            && let Some(mut data) = Profile::read(&home, &id)
            && data.pack_sha256 == local.sha256
            && data.matches(key, devices.len())
            && let Some(model) = catalog.models.iter().find(|m| {
                eligible(m)
                    && m.id == local.model_id
                    && m.quants.iter().any(|q| {
                        q.sha256 == data.pack_sha256
                            && canonical_quant_tag(&q.quant) == canonical_quant_tag(&local.quant)
                    })
            })
            && let Some((routes, limit)) = routes_for(services, model, &devices)
            && data.follows_policy(&devices, &routes, limit)
        {
            data.restrict_windows(services, model, local.size_bytes, &devices, free);
            forecast.add_profile(&data, &devices);
            samples.insert(id, data);
        }
    }
    // Keep an empty store aligned with the consent prompt. A known poor
    // fit must still lose to packs that fit and can run in real time.
    let first_run = installed.is_empty() && args.model.is_none();
    let candidates = rank_candidates(
        &packs,
        &devices,
        &forecast,
        &samples,
        memory,
        first_run,
        calibrated.as_deref(),
    );
    let recommendation = candidates
        .first()
        .filter(|c| c.estimate.fits_memory == Some(true) && (calibrated.is_none() || c.rank.0));
    let eight_files = recommendation.and_then(|lead| {
        let model = format!("{}:{}", lead.model_id, canonical_quant_tag(lead.quant));
        let profile = samples.get(&model).filter(|p| p.complete)?;
        let pack = packs.iter().find(|p| p.runtime_id == model)?;
        let best = profile.best(8, None, None, forecast.limits(pack.quant, memory), &devices)?;
        candidates.iter().find(|c| {
            c.pull == lead.pull && c.device == best.device && c.estimate.fits_memory == Some(true)
        })
    });
    if args.json {
        let hardware = devices.iter().enumerate().map(|(i,d)|serde_json::json!({
            "device": i, "provider":d.provider.as_str(),"description":d.description,
            "free_bytes": d.memory.map(|m|m.free_bytes), "total_bytes":d.memory.map(|m|m.total_bytes),
        })).collect::<Vec<_>>();
        println!(
            "{}",
            serde_json::json!({
                "schema_version":1,"calibrated":calibrated,"host_total_bytes":host_total_memory_bytes(),"host_available_bytes":free,
                "host_budget_bytes":memory,"devices":hardware,"recommendation":recommendation,
                "eight_similar_files":eight_files, "candidates":candidates,
            })
        );
    } else if let Some(lead) = recommendation {
        lead.print();
        if let Some(batch) = eight_files.filter(|b| b.device != lead.device) {
            println!(
                "  For eight similar recordings, Auto prefers {} with up to {} at a time.",
                batch.provider, batch.jobs
            );
        }
    } else {
        println!("No reliable fit for current available memory.");
    }
    Ok(())
}
