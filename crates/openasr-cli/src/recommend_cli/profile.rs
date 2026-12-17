//! Only observations from this executable, device inventory and verified
//! pack generation can influence Auto. No path, audio or transcript is saved.
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env,
    fmt::Write,
    fs,
    io::{BufRead, BufReader, Read},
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
    pub fingerprint_seconds: f64,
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

// Large CUDA executables can dominate short commands on x86 hosts without
// SHA extensions. Reuse the optimized SHA-256 implementation linked for TLS.
pub(super) fn hash_image(reader: impl Read) -> std::io::Result<ring::digest::Context> {
    let mut key = ring::digest::Context::new(&ring::digest::SHA256);
    let mut input = BufReader::with_capacity(64 * 1024, reader);
    loop {
        let chunk = match input.fill_buf() {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if chunk.is_empty() {
            return Ok(key);
        }
        key.update(chunk);
        let n = chunk.len();
        input.consume(n);
    }
}

pub(super) fn fingerprint(devices: &[EnumeratedComputeDevice]) -> Result<String> {
    let mut key = hash_image(fs::File::open(env::current_exe()?)?)?;
    #[cfg(target_os = "linux")]
    if devices
        .iter()
        .any(|d| d.provider == ExecutionProvider::Cuda)
    {
        key.update(&fs::read("/proc/driver/nvidia/version")?);
    }
    key.update(
        format!(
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
        )
        .as_bytes(),
    );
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
    key.update(format!("{settings:?}").as_bytes());
    let mut result = String::with_capacity(64);
    for byte in key.finish().as_ref() {
        write!(result, "{byte:02x}")?;
    }
    Ok(result)
}

fn cache_path(home: &Path, pull: &str) -> PathBuf {
    home.join("calibration").join(format!(
        "v1-{}.json",
        hex::encode(Sha256::digest(pull.as_bytes()))
    ))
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

    fn available(
        &self,
        limits: forecast::Limits<'_>,
        devices: &[EnumeratedComputeDevice],
    ) -> impl Iterator<Item = Choice> {
        let serial = Choice {
            device: self.device,
            rtf: self.serial_rtf,
            jobs: 1,
            rss: self.serial_peak_rss_bytes,
            placement: self.placement,
            dedicated_commit: self.serial_dedicated_commit_bytes,
        };
        let windows = self
            .windows
            .iter()
            .filter(|w| improves_throughput(w.rtf, self.serial_rtf))
            .map(move |w| Choice {
                rtf: w.rtf,
                jobs: w.jobs,
                rss: w.peak_rss_bytes,
                dedicated_commit: w.dedicated_commit_bytes,
                ..serial
            });
        std::iter::once(serial).chain(windows).filter(move |c| {
            let Some(device) = devices.get(self.device) else {
                return false;
            };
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
        })
    }

    pub fn choose_available(
        &self,
        files: usize,
        limits: forecast::Limits<'_>,
        devices: &[EnumeratedComputeDevice],
    ) -> Option<Choice> {
        self.available(limits, devices)
            .filter(|c| usize::from(c.jobs) <= files)
            .min_by(|a, b| a.rtf.total_cmp(&b.rtf))
    }

    /// Walk the smaller admitted windows on this route, ending at serial.
    /// The same sequence prices an incomplete group and dispatches it.
    pub(super) fn windows_from(
        &self,
        first: Choice,
        limits: forecast::Limits<'_>,
        devices: &[EnumeratedComputeDevice],
    ) -> impl Iterator<Item = Choice> {
        std::iter::successors(Some(first), move |c| {
            if c.jobs <= 1 {
                return None;
            }
            self.choose_available(usize::from(c.jobs - 1), limits, devices)
        })
    }

    /// Compare a whole invocation with serial work on the same device.
    /// Never read ahead just to estimate a folder's duration.
    pub(super) fn for_invocation(
        &self,
        files: usize,
        audio_seconds: Option<f64>,
        jobs: Option<u8>,
        profile: &Profile,
        limits: forecast::Limits<'_>,
        devices: &[EnumeratedComputeDevice],
    ) -> Option<(Choice, f64)> {
        let mut choices = self.available(limits, devices);
        let serial_choice = choices.next().filter(|c| c.jobs == 1)?;
        let seconds = audio_seconds
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(self.probe_seconds * files as f64);
        let startup = if profile.include_startup(devices) {
            (self.restart_seconds.unwrap_or(self.first_seconds)
                - self.serial_rtf * self.probe_seconds)
                .max(0.0)
        } else {
            0.0
        };
        // The first trial follows Auto's primary route. Keeping it serial
        // (or honoring a manual width) doesn't need an executable scan.
        // Any route change and any automatic batch pay for one scan in total.
        let primary = profile.trials.first()?;
        let verified = startup + profile.fingerprint_seconds;
        let setup = if (self.device, self.placement) == (primary.device, primary.placement) {
            startup
        } else {
            verified
        };
        let serial = setup + self.serial_rtf * seconds;
        if files <= 1 || jobs == Some(1) {
            return Some((serial_choice, serial));
        }
        if let Some(cap) = jobs {
            // A manual limit reaches the executor unchanged. Price full groups
            // and their final partial group at their own measured widths only.
            let width = files.min(usize::from(cap).max(1));
            let exact = |n| {
                self.available(limits, devices)
                    .find(|c| usize::from(c.jobs) == n)
                    .unwrap_or(serial_choice)
            };
            let first = exact(width);
            let tail = files % width;
            let cost = (files - tail) as f64 * first.rtf + tail as f64 * exact(tail).rtf;
            return Some((first, setup + cost * seconds / files as f64));
        }
        // Compare each measured width with the best *eligible* command.
        // A smaller group can win when warm but miss the command-level gate.
        let mut best = (serial_choice, serial);
        for first in choices.take_while(|c| usize::from(c.jobs) <= files) {
            let mut remaining = files;
            let mut cost = 0.0;
            for c in self.windows_from(first, limits, devices) {
                let tail = remaining % usize::from(c.jobs);
                cost += (remaining - tail) as f64 * c.rtf;
                remaining = tail;
                if remaining == 0 {
                    break;
                }
            }
            let elapsed =
                verified + (cost + remaining as f64 * self.serial_rtf) * seconds / files as f64;
            if improves_throughput(elapsed, best.1) {
                best = (first, elapsed);
            }
        }
        Some(best)
    }
}

impl Profile {
    pub fn new(
        pull: &str,
        sha: &str,
        key: String,
        fingerprint_seconds: f64,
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
            fingerprint_seconds,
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
        self.fingerprint == key && self.valid(count)
    }

    pub(super) fn valid(&self, count: usize) -> bool {
        positive(self.fingerprint_seconds)
            && !self.trials.is_empty()
            && (self.complete || self.trials.len() == 1)
            && self.trials.len() <= MAX_DEVICES
            && self.trials.iter().enumerate().all(|(i, t)| {
                t.valid(count)
                    && self.trials[0].probe_seconds == t.probe_seconds
                    && self.trials[..i].iter().all(|prev| prev.device != t.device)
            })
    }

    /// Limit this invocation only. Keep the on-disk observations for when
    /// memory becomes available again.
    pub(super) fn restrict_windows(
        &mut self,
        services: &NativeExecutionServices,
        model: &CatalogModel,
        pack_bytes: u64,
        devices: &[EnumeratedComputeDevice],
        host_free: Option<u64>,
    ) {
        for t in self.trials.iter_mut().filter(|t| !t.windows.is_empty()) {
            let cap = devices.get(t.device).map_or(1, |device| {
                services.preview_file_capacity(model, pack_bytes, device, host_free)
            });
            t.windows.retain(|w| usize::from(w.jobs) <= cap);
        }
    }

    /// No executable scan is needed to keep ordinary Auto behavior. A hint
    /// that changes the route or automatic width still needs the full key.
    pub(super) fn verified_change(
        &self,
        devices: &[EnumeratedComputeDevice],
        primary: Route,
        selected: Choice,
        jobs: Option<u8>,
    ) -> bool {
        ((selected.device, selected.placement) != primary || (jobs.is_none() && selected.jobs > 1))
            && fingerprint(devices).is_ok_and(|key| key == self.fingerprint)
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

    // Discrete device setup can dominate a short invocation. On unified
    // memory our warm measurements predict the faster route more reliably.
    fn include_startup(&self, devices: &[EnumeratedComputeDevice]) -> bool {
        self.trials
            .iter()
            .any(|t| devices.get(t.device).is_some_and(discrete))
    }

    pub fn best(
        &self,
        files: usize,
        audio_seconds: Option<f64>,
        jobs: Option<u8>,
        limits: forecast::Limits<'_>,
        devices: &[EnumeratedComputeDevice],
    ) -> Option<Choice> {
        self.trials
            .iter()
            .filter_map(|t| t.for_invocation(files, audio_seconds, jobs, self, limits, devices))
            .reduce(|a, b| if b.1 < a.1 * 0.95 { b } else { a })
            .map(|(choice, _)| choice)
    }
}
