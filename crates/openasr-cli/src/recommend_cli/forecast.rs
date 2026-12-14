//! Reference measurements are tied to signed pack content, never aliases.
//! Only exact, current local samples can affect dispatch. Cross-model estimates
//! are for planning downloads and are deliberately kept out of the runtime.
use super::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Reference {
    rtf: f64,
    rss: u64,
    host_reservation: u64,
    dedicated: Option<u64>,
    interpolated: bool,
}

#[derive(Default)]
pub(super) struct Forecast {
    rows: HashMap<(&'static str, &'static str), Reference>,
    scales: HashMap<usize, Vec<f64>>,
}

#[derive(Serialize)]
pub(super) struct Estimate {
    pub rtf: Option<f64>,
    pub rtf_source: &'static str,
    pub peak_rss_bytes: Option<u64>,
    pub rss_source: &'static str,
    pub reference_dedicated_bytes: Option<u64>,
    pub dedicated_commit_bytes: Option<u64>,
    pub fits_memory: Option<bool>,
}

fn platform(provider: ExecutionProvider) -> &'static str {
    if provider == ExecutionProvider::Cpu {
        std::env::consts::OS
    } else {
        provider.as_str()
    }
}

// Fit a local power law between measured Linux CPU points. Do not
// extrapolate past the tested range or scale peak memory by core count.
fn linux_cpu(threads: usize, low: Reference, mid: Reference, high: Reference) -> Reference {
    let (a, b, base) = if threads <= 4 {
        (low, mid, 2)
    } else {
        (mid, high, 4)
    };
    let fraction = (threads.clamp(base, base * 2) as f64 / base as f64).log2();
    Reference {
        rtf: a.rtf * (b.rtf / a.rtf).powf(fraction),
        rss: low.rss.max(mid.rss).max(high.rss),
        host_reservation: low
            .host_reservation
            .max(mid.host_reservation)
            .max(high.host_reservation),
        dedicated: None,
        interpolated: fraction > 0.0 && fraction < 1.0,
    }
}

fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    Some((v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5)
}

/// Apply the same limits to both the displayed estimate and measured routing.
/// A reference can raise the memory requirement for this digest, never grant
/// permission to use a new device or supply a missing local observation.
#[derive(Clone, Copy)]
pub(super) struct Limits<'a> {
    pub host: Option<u64>,
    pub pack_bytes: u64,
    pub digest: &'a str,
    pub forecast: &'a Forecast,
}

impl Limits<'_> {
    fn reference(&self, device: &EnumeratedComputeDevice) -> Option<&Reference> {
        self.forecast
            .rows
            .get(&(platform(device.provider), self.digest))
    }

    fn reference_bytes(self, device: &EnumeratedComputeDevice) -> Option<u64> {
        self.reference(device)?
            .dedicated
            .filter(|_| discrete(device))
    }

    pub fn fits(
        self,
        device: &EnumeratedComputeDevice,
        peak: Option<u64>,
        committed: Option<u64>,
    ) -> Option<bool> {
        // A reserved arena can exceed resident memory before its pages are touched.
        let reservation = self.reference(device).map_or(0, |r| r.host_reservation);
        let host_ok = self
            .host
            .zip(peak)
            .map(|(free, peak)| peak.max(self.pack_bytes).max(reservation) <= free);
        let gpu_ok = if discrete(device) {
            dedicated_budget(device)
                .zip(self.reference_bytes(device).max(committed))
                .map(|(available, need)| need <= available)
        } else {
            Some(true)
        };
        match (host_ok, gpu_ok) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        }
    }
}

impl Forecast {
    pub fn limits<'a>(&'a self, quant: &'a CatalogQuant, host: Option<u64>) -> Limits<'a> {
        Limits {
            host,
            pack_bytes: quant.size_bytes,
            digest: &quant.sha256,
            forecast: self,
        }
    }

    pub fn load() -> Self {
        let mut result = Self::default();
        let mut cpu_packs = Vec::new();
        for line in include_str!("short-audio.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let mut fields = line.split('\t');
            let (Some(group), Some(sha), Some(rate), Some(peak), Some(gpu)) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
            ) else {
                continue;
            };
            let (Ok(rtf), Ok(rss)) = (rate.parse::<f64>(), peak.parse::<u64>()) else {
                continue;
            };
            if group == "linux" {
                cpu_packs.push(sha);
            }
            result.rows.insert(
                (group, sha),
                Reference {
                    rtf,
                    rss,
                    host_reservation: fields
                        .next()
                        .map_or(0, |n| n.parse().expect("host reservation bytes")),
                    dedicated: gpu.parse().ok(),
                    interpolated: false,
                },
            );
        }
        if cfg!(target_os = "linux") {
            let threads = std::thread::available_parallelism().map_or(8, usize::from);
            for sha in cpu_packs {
                if let (Some(&low), Some(&mid), Some(&high)) = (
                    result.rows.get(&("linux-2", sha)),
                    result.rows.get(&("linux-4", sha)),
                    result.rows.get(&("linux", sha)),
                ) {
                    result
                        .rows
                        .insert(("linux", sha), linux_cpu(threads, low, mid, high));
                }
            }
        }
        result
    }

    pub fn add_profile(&mut self, profile: &Profile, devices: &[EnumeratedComputeDevice]) {
        for t in &profile.trials {
            if let Some(data) = self
                .rows
                .get(&(platform(devices[t.device].provider), &profile.pack_sha256))
            {
                let scales = self.scales.entry(t.device).or_default();
                scales.push(t.serial_rtf / data.rtf);
                scales.sort_by(f64::total_cmp);
            }
        }
    }

    pub fn estimate(
        &self,
        quant: &CatalogQuant,
        index: usize,
        device: &EnumeratedComputeDevice,
        measured: Option<&profile::Trial>,
        budget: Option<u64>,
    ) -> Estimate {
        let perf = quant.perf.as_ref();
        let reference = self.rows.get(&(platform(device.provider), &quant.sha256));
        let from_catalog = perf
            .and_then(|p| match device.provider {
                ExecutionProvider::Cpu => p.rtf_cpu,
                ExecutionProvider::Metal => p.rtf_metal,
                _ => None,
            })
            .filter(|r| r.is_finite() && *r > 0.0);
        let (rtf, rtf_source) = if let Some(t) = measured {
            (Some(t.serial_rtf), "measured")
        } else if let Some(data) = reference {
            match self.scales.get(&index).and_then(|v| median(v)) {
                // A speedup on one family only partly transfers to another.
                Some(scale) => (Some(data.rtf * scale.sqrt()), "estimated"),
                None if data.interpolated => (Some(data.rtf), "estimated"),
                None => (Some(data.rtf), "reference"),
            }
        } else if let Some(rate) = from_catalog {
            (Some(rate), "catalog")
        } else {
            (None, "unknown")
        };
        let (peak_rss_bytes, rss_source) =
            if let Some(peak) = measured.and_then(|t| t.serial_peak_rss_bytes) {
                (Some(peak), "measured")
            } else if let Some(r) = reference {
                (Some(r.rss), "reference")
            } else if let Some(peak) = perf.and_then(|p| p.peak_rss_bytes).filter(|&x| x > 0) {
                (Some(peak), "catalog")
            } else {
                (None, "unknown")
            };
        let limits = self.limits(quant, budget);
        let reference_dedicated_bytes = limits.reference_bytes(device);
        let dedicated_commit_bytes = measured.and_then(|t| t.serial_dedicated_commit_bytes);
        let fits_memory = limits.fits(device, peak_rss_bytes, dedicated_commit_bytes);
        Estimate {
            rtf,
            rtf_source,
            peak_rss_bytes,
            rss_source,
            reference_dedicated_bytes,
            dedicated_commit_bytes,
            fits_memory,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_interpolates_rtf_within_tested_bounds_and_keeps_the_peak() {
        let profile = |rtf, rss| Reference {
            rtf,
            rss,
            host_reservation: rss * 2,
            dedicated: None,
            interpolated: false,
        };
        let point = |threads| {
            linux_cpu(
                threads,
                profile(0.4, 10),
                profile(0.2, 30),
                profile(0.1, 20),
            )
        };
        for n in 1usize..=12 {
            let sample = point(n);
            assert_eq!(sample.rss, 30);
            assert_eq!(sample.host_reservation, 60);
            assert_eq!(sample.interpolated, matches!(n, 3 | 5..=7));
            assert!((sample.rtf - 0.8 / n.clamp(2, 8) as f64).abs() < 1e-10);
        }
    }
}
