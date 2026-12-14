//! Only observations from this executable, device inventory and verified
//! pack generation can influence Auto. No path, audio or transcript is saved.
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::Read,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

const VALID_SECONDS: u64 = 30 * 86400;
const MAX_BYTES: u64 = 32 * 1024;
pub(super) const MAX_DEVICES: usize = 8;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trial {
    pub device: usize,
    pub placement: ExecutionPlacement,
    pub first_seconds: f64,
    pub restart_seconds: Option<f64>,
    pub probe_seconds: f64,
    pub serial_rtf: f64,
    pub serial_samples: u8,
    pub serial_peak_rss_bytes: Option<u64>,
    pub serial_dedicated_commit_bytes: Option<u64>,
    pub windows: Vec<Window>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Window {
    pub jobs: u8,
    pub rtf: f64,
    pub peak_rss_bytes: Option<u64>,
    pub dedicated_commit_bytes: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    pub pull: String,
    pub pack_sha256: String,
    pub measured_at: u64,
    pub fingerprint: String,
    pub trials: Vec<Trial>,
    pub complete: bool,
}

#[derive(Debug, Copy, Clone)]
pub(super) struct Choice {
    pub device: usize,
    pub rtf: f64,
    pub jobs: u8,
    pub rss: Option<u64>,
    pub placement: ExecutionPlacement,
    pub dedicated_commit: Option<u64>,
}

fn now() -> Option<u64> {
    Some(SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs())
}

fn hash_executable() -> Result<Sha256> {
    let mut key = Sha256::new();
    std::io::copy(&mut fs::File::open(env::current_exe()?)?, &mut key)?;
    Ok(key)
}

pub(super) fn fingerprint(devices: &[EnumeratedComputeDevice]) -> Result<String> {
    finish_fingerprint(hash_executable()?, devices)
}

// A cache hit needs both a fresh inventory and a full hash of this executable.
// Keep device discovery on the calling thread. The worker reads only the
// executable, and must finish before any saved choice can be applied.
pub(super) fn measured_inventory() -> Option<(Vec<EnumeratedComputeDevice>, String)> {
    std::thread::scope(|scope| {
        let reader = std::thread::Builder::new().spawn_scoped(scope, hash_executable);
        let devices = device_inventory();
        let key = match reader {
            Ok(worker) => worker.join().ok()?.ok()?,
            Err(_) => hash_executable().ok()?,
        };
        let fingerprint = finish_fingerprint(key, &devices).ok()?;
        Some((devices, fingerprint))
    })
}

fn finish_fingerprint(mut key: Sha256, devices: &[EnumeratedComputeDevice]) -> Result<String> {
    #[cfg(target_os = "linux")]
    if devices
        .iter()
        .any(|d| d.provider == ExecutionProvider::Cuda)
    {
        key.update(fs::read("/proc/driver/nvidia/version")?);
    }
    key.update(format!(
        "{:?}",
        (
            env!("CARGO_PKG_VERSION"),
            env::consts::ARCH,
            openasr_core::host_cpu_model(),
            openasr_core::host_os_name_and_version(),
            openasr_core::host_total_memory_bytes(),
            std::thread::available_parallelism()?,
            openasr_core::device::execution_policy::file_device_fingerprint(devices),
        )
    ));
    let mut settings = env::vars_os()
        .filter(|(name, _)| {
            let name = name.to_string_lossy();
            [
                "OPENASR_GGML_",
                "GGML_",
                "HIP_",
                "ROCBLAS_",
                "CUDA_",
                "HSA_",
                "RAYON_",
                "OMP_",
            ]
            .iter()
            .any(|prefix| name.starts_with(prefix))
                || name == "OPENASR_SLICE_PIPELINE_WIDTH"
        })
        .collect::<Vec<_>>();
    settings.sort();
    key.update(format!("{settings:?}"));
    Ok(format!("{:x}", key.finalize()))
}

fn cache_path(home: &Path, pull: &str) -> PathBuf {
    home.join("calibration")
        .join(format!("v1-{:x}.json", Sha256::digest(pull.as_bytes())))
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0 && value <= 3600.0
}

pub(super) fn improves_throughput(candidate: f64, prior: f64) -> bool {
    candidate < prior * 0.90
}

impl Trial {
    fn valid(&self, count: usize) -> bool {
        self.device < count
            && positive(self.first_seconds)
            && self.restart_seconds.is_none_or(positive)
            && positive(self.probe_seconds)
            && self.probe_seconds <= openasr_core::NativeBackendBatch::MAX_CLIP_SECONDS
            && positive(self.serial_rtf)
            && matches!(self.serial_samples, 1 | 3)
            && self.serial_peak_rss_bytes != Some(0)
            && self.serial_dedicated_commit_bytes != Some(0)
            && self.windows.len() <= 3
            && self.windows.iter().enumerate().all(|(i, w)| {
                positive(w.rtf)
                    && w.peak_rss_bytes != Some(0)
                    && w.dedicated_commit_bytes != Some(0)
                    && matches!(w.jobs, 2 | 4 | 8)
                    && self.windows[..i].iter().all(|prev| prev.jobs < w.jobs)
            })
    }

    pub fn choose_available(
        &self,
        files: usize,
        limits: forecast::Limits<'_>,
        devices: &[EnumeratedComputeDevice],
    ) -> Option<Choice> {
        let device = devices.get(self.device)?;
        let fits = |c: Choice| {
            !probe::excessive_growth(self.serial_peak_rss_bytes, c.rss)
                && (!discrete(device)
                    || !probe::excessive_growth(
                        self.serial_dedicated_commit_bytes,
                        c.dedicated_commit,
                    ))
                && limits.fits(
                    device,
                    self.serial_peak_rss_bytes.max(c.rss),
                    self.serial_dedicated_commit_bytes.max(c.dedicated_commit),
                ) == Some(true)
        };
        let mut choice = self.choose(files);
        while !fits(choice) && choice.jobs > 1 {
            choice = self.choose(usize::from(choice.jobs - 1));
        }
        fits(choice).then_some(choice)
    }

    pub fn choose(&self, files: usize) -> Choice {
        let mut best = Choice {
            device: self.device,
            rtf: self.serial_rtf,
            jobs: 1,
            rss: self.serial_peak_rss_bytes,
            placement: self.placement,
            dedicated_commit: self.serial_dedicated_commit_bytes,
        };
        // Require a material and repeatable gain. Prefer fewer jobs when
        // two windows are close. Never infer a speedup for an untested width.
        for w in &self.windows {
            if usize::from(w.jobs) <= files && improves_throughput(w.rtf, best.rtf) {
                best = Choice {
                    device: self.device,
                    rtf: w.rtf,
                    jobs: w.jobs,
                    rss: w.peak_rss_bytes,
                    placement: self.placement,
                    dedicated_commit: w.dedicated_commit_bytes,
                };
            }
        }
        best
    }
}

impl Profile {
    pub fn new(
        pull: &str,
        sha: &str,
        key: String,
        trials: Vec<Trial>,
        complete: bool,
    ) -> Result<Self> {
        ensure!(
            !trials.is_empty() && trials.len() <= MAX_DEVICES,
            "No verified timing samples"
        );
        Ok(Self {
            pull: pull.to_owned(),
            pack_sha256: sha.to_owned(),
            measured_at: now().context("System clock unavailable")?,
            fingerprint: key,
            trials,
            complete,
        })
    }

    pub fn save(&self, home: &Path) -> Result<()> {
        let path = cache_path(home, &self.pull);
        let parent = path.parent().context("No calibration folder")?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.recursive(true).create(parent)?;
        let target = openasr_core::ResolvedOutputTarget::pin_entry(path)?;
        // The cache may replace an ordinary entry or create a missing one.
        // Refuse an existing link. A later swap cannot redirect the pinned write.
        if let Err(error) = target.open_regular_file()
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Err(error.into());
        }
        let json = serde_json::to_string(self)?;
        ensure!(json.len() as u64 <= MAX_BYTES, "Calibration too large");
        target.atomic_write_text(&json)?;
        Ok(())
    }

    pub fn read(home: &Path, pull: &str) -> Option<Self> {
        let path = cache_path(home, pull);
        let file = openasr_core::ResolvedOutputTarget::pin_entry(path)
            .ok()?
            .open_regular_file()
            .ok()?;
        if file.metadata().ok()?.len() > MAX_BYTES {
            return None;
        }
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
        if bytes.len() as u64 > MAX_BYTES {
            return None;
        }
        let p: Profile = serde_json::from_slice(&bytes).ok()?;
        (p.pull == pull
            && now()?.checked_sub(p.measured_at)? < VALID_SECONDS
            && p.pack_sha256.len() == 64
            && p.pack_sha256.bytes().all(|b| b.is_ascii_hexdigit()))
        .then_some(p)
    }

    pub fn matches(&self, key: &str, count: usize) -> bool {
        self.fingerprint == key
            && !self.trials.is_empty()
            && (self.complete || self.trials.len() == 1)
            && self.trials.len() <= MAX_DEVICES
            && self.trials.iter().enumerate().all(|(i, t)| {
                t.valid(count)
                    && self.trials[0].probe_seconds == t.probe_seconds
                    && self.trials[..i].iter().all(|prev| prev.device != t.device)
            })
    }

    /// Recompute coverage from today's Auto policy, even for a cache file
    /// that claims to contain a complete comparison.
    pub fn follows_policy(
        &self,
        devices: &[EnumeratedComputeDevice],
        routes: &[Route],
        limit: usize,
    ) -> bool {
        if self.complete != (self.trials.len() == routes.len()) || self.trials.is_empty() {
            return false;
        }
        self.trials.iter().enumerate().all(|(i, t)| {
            let route = (t.device, t.placement);
            devices.get(t.device).is_some_and(|d| {
                probe::target(devices, d).is_ok()
                    && (t.restart_seconds.is_none() || repeat_start(d, routes.len()))
            }) && if self.complete {
                routes.get(i) == Some(&route)
            } else {
                routes.contains(&route)
            } && t.windows.iter().all(|w| usize::from(w.jobs) <= limit)
        })
    }

    pub fn best(
        &self,
        files: usize,
        audio_seconds: Option<f64>,
        jobs: Option<u8>,
        limits: forecast::Limits<'_>,
        devices: &[EnumeratedComputeDevice],
    ) -> Option<Choice> {
        let probe = self.trials.first()?.probe_seconds;
        // A folder stays lazy. Never read ahead to estimate its total duration.
        let seconds = audio_seconds
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(probe * files as f64);
        let limit = jobs.map_or(files, |n| files.min(usize::from(n)));
        let include_startup = self
            .trials
            .iter()
            .any(|t| devices.get(t.device).is_some_and(discrete));
        self.trials
            .iter()
            .filter_map(|t| {
                let mut choice = t.choose_available(limit, limits, devices)?;
                // A manual limit is passed to the executor unchanged. An
                // untested width cannot claim the gain of a smaller batch.
                if jobs.is_some() && usize::from(choice.jobs) != limit {
                    choice = t.choose_available(1, limits, devices)?;
                }
                // Discrete GPU initialization can dominate a short invocation.
                // On unified memory, first-run timing was less predictive than warm RTF.
                let setup = if include_startup {
                    (t.restart_seconds.unwrap_or(t.first_seconds) - t.serial_rtf * probe).max(0.0)
                } else {
                    0.0
                };
                let elapsed = setup + choice.rtf * seconds;
                Some((choice, elapsed))
            })
            .reduce(|a, b| if b.1 < a.1 * 0.95 { b } else { a })
            .map(|(choice, _)| choice)
    }
}
