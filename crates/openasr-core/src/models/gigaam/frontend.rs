//! GigaAM-v4 log-mel features. The pinned reference uses uncentered,
//! unpadded periodic-Hann power spectra and HTK mel filters without area
//! normalization, followed by ln(clamp(energy, 1e-9, 1e9)). The FFT and
//! generated filters need not be bit-identical to torchaudio's implementation.

use crate::models::audio_frontend::mel::{FilterbankConfig, MelPointOrder, MelScale, filterbank};
use crate::models::audio_frontend::{PadMode, StftFramer, hann_window_centered};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryCapacity,
    SystemMemoryOwner,
};
use realfft::num_complex::Complex32;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

const N_FFT: usize = 320;
const HOP: usize = 160;
const MELS: usize = 64;
const BINS: usize = N_FFT / 2 + 1;
type MelBinSpans = [(usize, usize); MELS];
const TABLE_BYTES: usize = (N_FFT + MELS * BINS) * size_of::<f32>() + size_of::<MelBinSpans>();

// Audited for realfft 3.5.1 RealToComplexEven::new and rustfft 6.4.1
// FftPlanner::new, f32 forward only. Re-audit on dependency/geometry changes.
// The real wrapper holds 79 complex twiddles and one 160-point inner FFT:
// * plan.rs design_butterfly_product: scalar GoodThomasAlgorithmSmall(5,32),
//   input_output_map of 2 * 160 usize indices.
// * {sse,neon,wasm_simd}_planner.rs: closest pair (10,16), MixedRadixSmall,
//   160 Complex32 twiddles.
// * avx_planner.rs: Butterfly32Avx then MixedRadix5xnAvx, (32/4)*4
//   vectors of four Complex32. No recursive prime plans in any branch.
const PLAN_BYTES: usize = {
    assert!(N_FFT == 320);
    let scalar = 2 * (N_FFT / 2) * size_of::<usize>();
    let simd = (N_FFT / 2) * size_of::<Complex32>();
    let inner_table = if scalar > simd { scalar } else { simd };
    // At most three inner Arc nodes (product plus two leaves). Each fits
    // eight 256-bit slots: AVX32 has six vectors, a rotation and direction;
    // AVX5 has two vectors plus CommonSimdData. SIMD10/16 each fit twelve
    // 128-bit slots including nested butterflies. Scalar nodes are smaller.
    // One more 256-bit slot per node covers Arc counts and alignment.
    let vector = size_of::<[f32; 8]>();
    let inner_nodes = 3 * (8 + 1) * vector;
    let real_node = size_of::<realfft::RealToComplexEven<f32>>() + 2 * size_of::<usize>();
    real_node + (N_FFT / 4 - 1) * size_of::<Complex32>() + inner_nodes + inner_table
};

// Construction-only heap, released before allocating the Hann/HTK tables.
// Bound the union of planner variants. The three populated std HashMaps
// (real forward, complex forward, recipe) each have <=3 entries: one
// four-bucket table with a word key, fat Arc value and control bytes plus
// one trailing SIMD group. Empty inverse maps allocate no buckets.
const PLANNER_TEMP: usize = {
    let word = size_of::<usize>();
    let caches = 3 * (4 * (3 * word + 1) + size_of::<[u8; 16]>());
    // Three recipe Arcs: two counts, tag, boxed slice and child pointer.
    // PrimeFactors::compute stores only factor 5 (Vec initial capacity 4).
    let recipes = 3 * (2 + 1 + 2 + 1) * word;
    let factors = 3 * 4 * size_of::<(usize, u32)>();
    // SIMD planners sort 13 hand-written + 8 prime lengths. AVX instead
    // boxes a two-map FftCache and pushes a single radix into Vec<u8>.
    let lengths = (13 + 8) * word;
    let avx = 2 * size_of::<std::collections::HashMap<usize, Arc<dyn RealToComplex<f32>>>>() + 8;
    caches + recipes + factors + lengths + avx
};

// Reserve one serial extract_into workspace for the frontend lifetime:
// next tail, windowed frame, spectrum, FFT scratch and power. The caller
// separately owns the previous tail and admits the variable output.
const WORKSPACE: usize = size_of::<PcmTail>()
    + size_of::<[f32; N_FFT]>()
    + size_of::<[Complex32; BINS]>()
    + size_of::<[Complex32; N_FFT]>()
    + size_of::<[f32; BINS]>();
// hz_domain_filterbank builds FFT frequencies and mel/Hz edges before
// extraction starts. Their peak overlaps the tables, not the workspace.
const BUILD_TEMP: usize = (BINS + 2 * (MELS + 2)) * size_of::<f32>();

pub(super) fn admitted_frontend() -> Result<SystemMemoryOwner<GigaamFrontend>, String> {
    let planner_peak = (PLAN_BYTES + PLANNER_TEMP) as u64;
    let quote = SystemMemoryAllocationQuote::new(
        "gigaam.frontend",
        planner_peak.max((PLAN_BYTES + TABLE_BYTES + WORKSPACE.max(BUILD_TEMP)) as u64),
        (PLAN_BYTES + TABLE_BYTES + WORKSPACE) as u64,
    )
    .map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate(quote, || {
        let fft = RealFftPlanner::new().plan_fft_forward(N_FFT);
        if fft.get_scratch_len() > N_FFT {
            return Err("GigaAM FFT exceeds fixed scratch capacity".into());
        }
        let frontend = GigaamFrontend::with_plan(fft);
        let mut tables = SystemMemoryCapacity::default();
        tables.add_usize(PLAN_BYTES, "GigaAM FFT plan")?;
        tables.add_vec(&frontend.filters, "GigaAM filters")?;
        tables.add_usize(size_of::<MelBinSpans>(), "GigaAM mel filter spans")?;
        tables.add_usize(
            frontend.framer.window_capacity() * size_of::<f32>(),
            "GigaAM Hann window",
        )?;
        let mut peak = tables;
        peak.add_usize(WORKSPACE.max(BUILD_TEMP), "GigaAM frontend peak")?;
        tables.add_usize(WORKSPACE, "GigaAM frame workspace")?;
        Ok(SystemMemoryAllocationOutcome::new(
            frontend,
            planner_peak.max(peak.finish()),
            tables.finish(),
        ))
    })
    .map_err(|e| e.to_string())
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum GigaamFrontendError {
    #[error("gigaam frontend stft failed: {0}")]
    Stft(#[from] realfft::FftError),
    #[error("gigaam frontend output buffer has the wrong length")]
    OutputShape,
    #[error("gigaam frontend output length overflow")]
    LengthOverflow,
    #[error("gigaam frontend received non-finite audio")]
    NonFiniteAudio,
    #[error("gigaam frontend produced non-finite mel energy")]
    NonFiniteEnergy,
}

/// Frame-major rows, ready for the graph and streaming packetizer.
#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) struct GigaamFeatures {
    pub data: Vec<f32>,
    pub frames: usize,
}

pub(crate) struct GigaamFrontend {
    framer: StftFramer,
    filters: Vec<f32>,
    active_bins: MelBinSpans,
}

impl GigaamFrontend {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self::with_plan(RealFftPlanner::new().plan_fft_forward(N_FFT))
    }

    fn with_plan(fft: Arc<dyn RealToComplex<f32>>) -> Self {
        let filters = filterbank(FilterbankConfig {
            scale: MelScale::Htk,
            sample_rate_hz: 16_000.0,
            n_fft: N_FFT,
            n_mels: MELS,
            fmin: 0.0,
            fmax: 8_000.0,
            mel_point_order: MelPointOrder::SpanTimesIndexFirst,
        });
        let mut active_bins = [(0, 0); MELS];
        for (filter, span) in filters.chunks_exact(BINS).zip(&mut active_bins) {
            let start = filter.iter().position(|&weight| weight != 0.0);
            let end = filter.iter().rposition(|&weight| weight != 0.0);
            if let (Some(start), Some(end)) = (start, end) {
                *span = (start, end + 1);
            }
        }
        Self {
            // transform_frame never adds padding.
            framer: StftFramer::with_plan(
                N_FFT,
                HOP,
                PadMode::ZeroCenter,
                hann_window_centered(N_FFT, N_FFT),
                fft,
            ),
            filters,
            active_bins,
        }
    }

    fn write_log_mel_row(
        &self,
        power: &[f32; BINS],
        row: &mut [f32],
    ) -> Result<(), GigaamFrontendError> {
        // Reject overflow even outside all filter spans, where the original
        // dense dot product would have evaluated 0 * Inf or 0 * NaN.
        if power.iter().any(|p| !p.is_finite()) {
            return Err(GigaamFrontendError::NonFiniteEnergy);
        }
        for ((value, filter), &(start, end)) in row
            .iter_mut()
            .zip(self.filters.chunks_exact(BINS))
            .zip(&self.active_bins)
        {
            let energy: f32 = power[start..end]
                .iter()
                .zip(&filter[start..end])
                .map(|(p, f)| p * f)
                .sum();
            if !energy.is_finite() {
                return Err(GigaamFrontendError::NonFiniteEnergy);
            }
            *value = energy.clamp(1e-9, 1e9).ln();
        }
        Ok(())
    }

    #[cfg(test)]
    fn extract(&self, samples: &[f32]) -> Result<GigaamFeatures, GigaamFrontendError> {
        PcmTail::new().push(self, samples)
    }
}

/// Complete frames advance by one hop. Keep only the unconsumed suffix,
/// including overlap; flush never fabricates a partial FFT window.
#[derive(Clone)]
pub(crate) struct PcmTail {
    samples: [f32; N_FFT],
    len: usize,
}

impl PcmTail {
    pub(crate) fn new() -> Self {
        Self {
            samples: [0.; N_FFT],
            len: 0,
        }
    }

    /// Exact number of f32 values to admit before extracting this packet.
    pub(crate) fn output_len(&self, samples: usize) -> Result<usize, GigaamFrontendError> {
        let total = self
            .len
            .checked_add(samples)
            .ok_or(GigaamFrontendError::LengthOverflow)?;
        let frames = total.checked_sub(N_FFT).map_or(0, |span| span / HOP + 1);
        frames
            .checked_mul(MELS)
            .ok_or(GigaamFrontendError::LengthOverflow)
    }

    /// Write directly into caller-admitted [frame][mel] storage. The old
    /// tail stays valid until the caller commits the returned next state.
    pub(crate) fn extract_into(
        &self,
        frontend: &GigaamFrontend,
        mut samples: &[f32],
        output: &mut [f32],
    ) -> Result<Self, GigaamFrontendError> {
        if output.len() != self.output_len(samples.len())? {
            return Err(GigaamFrontendError::OutputShape);
        }
        if samples.iter().any(|x| !x.is_finite()) {
            return Err(GigaamFrontendError::NonFiniteAudio);
        }
        let mut next = self.clone();
        let mut bins = [Complex32::default(); BINS];
        let mut scratch = [Complex32::default(); N_FFT];
        for row in output.chunks_exact_mut(MELS) {
            let (fill, rest) = samples.split_at(N_FFT - next.len);
            next.samples[next.len..].copy_from_slice(fill);
            samples = rest;
            let mut frame = next.samples;
            next.samples.copy_within(HOP.., 0);
            next.len = N_FFT - HOP;
            frontend
                .framer
                .transform_frame(&mut frame, &mut bins, &mut scratch)?;
            let power = bins.map(|bin| bin.norm_sqr());
            frontend.write_log_mel_row(&power, row)?;
        }
        let end = next.len + samples.len();
        next.samples[next.len..end].copy_from_slice(samples);
        next.len = end;
        Ok(next)
    }

    #[cfg(test)]
    fn push(
        &mut self,
        frontend: &GigaamFrontend,
        samples: &[f32],
    ) -> Result<GigaamFeatures, GigaamFrontendError> {
        let mut data = vec![0.; self.output_len(samples.len())?];
        *self = self.extract_into(frontend, samples, &mut data)?;
        Ok(GigaamFeatures {
            frames: data.len() / MELS,
            data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::device::execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
    };
    use crate::device::execution_policy::DefaultExecutionPolicyResolver;
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    fn root(headroom: u64) -> (NativeExecutionServices, Arc<DeviceMemoryBrokerSet>) {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: headroom,
        }));
        (
            NativeExecutionServices::new_with_broker(
                Arc::new(DefaultExecutionPolicyResolver),
                broker.clone(),
            )
            .unwrap(),
            broker,
        )
    }

    #[test]
    fn fft_plan_bound_matches_audited_dependencies() {
        let lock = include_str!("../../../../../Cargo.lock");
        for (name, version) in [("realfft", "3.5.1"), ("rustfft", "6.4.1")] {
            let package = format!("name = \"{name}\"");
            let expected = format!("version = \"{version}\"");
            let mut versions = lock.split("[[package]]").filter_map(|entry| {
                let mut lines = entry.trim().lines();
                if lines.next()? == package {
                    lines.next()
                } else {
                    None
                }
            });
            assert_eq!(
                versions.next(),
                Some(expected.as_str()),
                "re-audit {name} plan allocations"
            );
            assert!(
                versions.next().is_none(),
                "multiple {name} versions require re-audit"
            );
        }
    }

    #[test]
    fn admitted_frontend_refuses_releases_and_matches_fresh_plan() {
        let domain = MemoryDomainKey::SystemMemory;
        let (services, broker) = root(u64::MAX);
        let guard = install_native_execution_services(&services);
        assert!(admitted_frontend().is_err());
        assert_eq!(broker.usage(&domain), Default::default());
        drop(guard);

        let input: Vec<_> = (0..1043).map(|i| (i as f32 * 0.071).sin()).collect();
        let expected = GigaamFrontend::new().extract(&input).unwrap();
        let (services, broker) = root(0);
        let _guard = install_native_execution_services(&services);
        let frontend = admitted_frontend().unwrap();
        assert_eq!(
            broker.usage(&domain).committed_bytes,
            (PLAN_BYTES + TABLE_BYTES + WORKSPACE) as u64
        );
        assert_eq!(frontend.extract(&input).unwrap(), expected);
        drop(frontend);
        assert_eq!(broker.usage(&domain), Default::default());
    }

    #[test]
    fn frame_boundaries_and_silence_log_floor() {
        let f = GigaamFrontend::new();
        for (n, frames) in [
            (0, 0),
            (1, 0),
            (319, 0),
            (320, 1),
            (321, 1),
            (479, 1),
            (480, 2),
            (481, 2),
            (639, 2),
            (640, 3),
            (641, 3),
        ] {
            let result = f.extract(&vec![0.0; n]).unwrap();
            assert_eq!(result.frames, frames);
            assert_eq!(result.data.len(), frames * MELS);
            assert!(result.data.iter().all(|x| (*x - 1e-9f32.ln()).abs() < 1e-6));
        }
    }

    #[test]
    fn streaming_packet_splits_match_whole_audio_without_tail_padding() {
        let input: Vec<f32> = (0..1043).map(|i| ((i as f32) * 0.071).sin()).collect();
        let f = GigaamFrontend::new();
        let whole = f.extract(&input).unwrap();
        let mut stream = PcmTail::new();
        let mut packets = Vec::new();
        for chunk in input.chunks(73) {
            packets.push(stream.push(&f, chunk).unwrap());
        }
        assert_eq!(
            packets.iter().map(|p| p.frames).sum::<usize>(),
            whole.frames
        );
        assert!(packets.iter().flat_map(|p| &p.data).eq(&whole.data));
        assert_eq!(stream.push(&f, &[]).unwrap().frames, 0);
    }

    #[test]
    fn rejects_non_finite_inputs_and_preserves_stream_on_failure() {
        let f = GigaamFrontend::new();
        assert!(matches!(
            f.extract(&[f32::NAN]),
            Err(GigaamFrontendError::NonFiniteAudio)
        ));
        assert!(matches!(
            f.extract(&[f32::MAX; N_FFT]),
            Err(GigaamFrontendError::NonFiniteEnergy)
        ));
        let mut stream = PcmTail::new();
        stream.push(&f, &[0.5; 200]).unwrap();
        assert!(stream.output_len(usize::MAX).is_err());
        assert!(
            stream
                .extract_into(&f, &[0.5; 120], &mut [0.; MELS - 1])
                .is_err()
        );
        assert!(stream.push(&f, &[f32::INFINITY]).is_err());
        assert!(stream.push(&f, &[f32::MAX; 120]).is_err());
        assert_eq!(
            stream.push(&f, &[0.5; 120]).unwrap(),
            f.extract(&[0.5; N_FFT]).unwrap()
        );
    }

    #[test]
    fn bounded_mel_dot_products_match_dense_rows_and_reject_overflow() {
        let frontend = GigaamFrontend::new();
        let mut power = std::array::from_fn(|bin| (bin as f32 * 0.17).sin().powi(2));
        let mut output = [0.; MELS];
        frontend.write_log_mel_row(&power, &mut output).unwrap();
        for (&got, filter) in output.iter().zip(frontend.filters.chunks_exact(BINS)) {
            let energy: f32 = power.iter().zip(filter).map(|(p, f)| p * f).sum();
            assert_eq!(got.to_bits(), energy.clamp(1e-9, 1e9).ln().to_bits());
        }
        assert!(frontend.filters.chunks_exact(BINS).all(|row| row[0] == 0.));
        let finite = output;
        for nonfinite in [f32::INFINITY, f32::NAN] {
            power[0] = nonfinite;
            assert!(matches!(
                frontend.write_log_mel_row(&power, &mut output),
                Err(GigaamFrontendError::NonFiniteEnergy)
            ));
            assert_eq!(output, finite);
        }
        assert!(matches!(
            frontend.write_log_mel_row(&[f32::MAX; BINS], &mut output),
            Err(GigaamFrontendError::NonFiniteEnergy)
        ));
    }

    #[test]
    fn filter_weights_match_torchaudio_reference_points() {
        let frontend = GigaamFrontend::new();
        let bins = N_FFT / 2 + 1;
        for (bin, mel, expected) in [(1, 0, 0.22376373), (150, 63, 0.4684737)] {
            let actual = frontend.filters[mel * bins + bin];
            assert!(
                (actual - expected).abs() < 0.0003,
                "bin={bin} mel={mel} actual={actual}"
            );
        }
    }

    #[test]
    fn matches_torchaudio_reference_samples() {
        // torchaudio 2.11, MelSpectrogram with the pinned v4 config.
        let input: Vec<f32> = (0..480).map(|i| ((i as f32) * 0.13).sin()).collect();
        let features = GigaamFrontend::new().extract(&input).unwrap();
        for (mel, expected) in [
            (0, -4.9168954),
            (1, -3.6730292),
            (2, -3.1260765),
            (5, 0.23218742),
            (10, 7.8371882),
            (20, -7.940433),
            (40, -16.576153),
        ] {
            let actual = features.data[mel];
            assert!(
                (actual - expected).abs() < 0.02,
                "mel={mel} actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    fn amplitude_scaling_adds_log_power_ratio() {
        let input: Vec<f32> = (0..N_FFT).map(|i| ((i as f32) * 0.13).sin()).collect();
        let scaled: Vec<f32> = input.iter().map(|x| x * 2.0).collect();
        let f = GigaamFrontend::new();
        let a = f.extract(&input).unwrap();
        let b = f.extract(&scaled).unwrap();
        let mut checked = 0;
        for (&x, &y) in a.data.iter().zip(&b.data) {
            if x > -18.0 && y < 20.0 {
                assert!((y - x - 4.0f32.ln()).abs() < 1e-4);
                checked += 1;
            }
        }
        assert!(checked > 10);
    }
}
