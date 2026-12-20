//! A shared immutable model and per-session acoustic and predictor caches.
use super::{
    architecture::{BLANK, MAX_SYMBOLS},
    framing::{Cadence, Framer, Window},
    frontend::Frontend,
    graph::{self, History},
    predictor::Predictor,
    subsampling::{Filters, Subsampling},
    tokenizer,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphRunner, GgmlLoadedWeightContext,
    GgufRuntimeSourcePreflight, build_runtime_tensor_reader_from_preflight,
};
use crate::models::{
    prepared_runtime_cache::PreparedRuntimeQuoteBuilder,
    system_memory_owner::SystemMemoryAllocationQuote,
};
pub(super) struct Runtime {
    encoder: graph::Encoder,
    runner: GgmlCpuGraphRunner,
    weights: GgmlLoadedWeightContext,
    filters: Filters,
    positions: Vec<Vec<f32>>,
    frontend: Frontend,
    pub(super) tokens: Vec<String>,
    retained: u64,
}
impl Runtime {
    #[cfg(test)]
    pub(super) fn check_backend(&self, requested: GgmlCpuGraphBackend) {
        eprintln!(
            "backend={} scheduler={}",
            self.runner.backend_label(),
            self.runner.uses_scheduler()
        );
        assert_eq!(self.runner.backend_kind(), requested);
    }

    pub(super) fn memory_quote(
        source: &GgufRuntimeSourcePreflight,
    ) -> Result<SystemMemoryAllocationQuote, String> {
        let mut q = PreparedRuntimeQuoteBuilder::new::<Self>(source.runtime_source.content_id());
        // Graph and mapped weights have separate owners. Include projected
        // positions, frontend filters, session history and the decoded vocabulary.
        q.add_owned_elements::<f32>(24 * 1024 * (63 + 120) + 65536, "stream caches")
            .map_err(|e| e.to_string())?;
        let tokens = tokenizer::validate_metadata(source.metadata())?;
        q.add_owned_elements::<String>(tokens.len() as u64, "tokens")
            .map_err(|e| e.to_string())?;
        q.add_owned_bytes(tokens.iter().map(|s| s.len() as u64).sum(), "pieces")
            .map_err(|e| e.to_string())?;
        q.finish().map_err(|e| e.to_string())
    }
    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        Ok(self.retained)
    }
    pub(super) fn new(
        source: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
        threads: Option<usize>,
    ) -> Result<Self, String> {
        super::runtime_contract::validate_runtime_pack_contract(source)?;
        let retained = Self::memory_quote(source)?.retained_bytes;
        let tokens = tokenizer::load_tokens(source.metadata())?;
        let reader =
            build_runtime_tensor_reader_from_preflight(source).map_err(|e| e.to_string())?;
        let filters = Filters::load(&reader)?;
        let mut config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend);
        // The host convolutions run outside GGML. Keep the remaining graph
        // on the selected device, failing on unsupported kernels.
        if backend.is_gpu_class() {
            config.use_scheduler = false;
        }
        config.n_threads = threads.or(config.n_threads);
        config.set_graph_node_capacity(4096);
        let mut runner = GgmlCpuGraphRunner::new(config).map_err(|e| e.to_string())?;
        let weights = runner
            .load_gguf_weight_context_from_preflight(source)
            .map_err(|e| e.to_string())?;
        let positions = graph::positions(&mut runner, &weights).map_err(|e| e.to_string())?;
        let encoder = graph::Encoder::build(&mut runner, &weights).map_err(|e| e.to_string())?;
        Ok(Self {
            encoder,
            runner,
            weights,
            filters,
            positions,
            frontend: Frontend::new(),
            tokens,
            retained,
        })
    }
}
pub(super) struct Stream {
    framer: Option<Framer>,
    sub: Subsampling,
    history: Option<History>,
    predictor: Predictor,
    prompt: usize,
    seen: usize,
    blank_run: Vec<f32>,
    emitted: bool,
    pub(super) ids: Vec<u32>,
    pub(super) frames: Vec<usize>,
    pub(super) probabilities: Vec<f32>,
}
impl Stream {
    pub(super) fn new(language: Option<&str>) -> Result<Self, String> {
        let prompt = tokenizer::prompt_id(language)? as usize;
        Ok(Self {
            prompt,
            framer: Some(Framer::new(Cadence::new(3).ok_or("invalid cadence")?)),
            sub: Subsampling::default(),
            history: None,
            predictor: Predictor::default(),
            seen: 0,
            emitted: false,
            blank_run: Vec::new(),
            ids: vec![],
            frames: vec![],
            probabilities: vec![],
        })
    }
    pub(super) fn push(
        &mut self,
        r: &mut Runtime,
        pcm: &[f32],
        finish: bool,
        canceled: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        let framer = self.framer.take().ok_or("closed Nemotron stream")?;
        if canceled() || pcm.iter().any(|s| !s.is_finite()) {
            return Err("canceled or invalid streaming audio".into());
        }
        let mut emit = |win: Window<'_>| self.window(r, win, canceled);
        let next = framer.push(pcm, &mut emit)?;
        if finish {
            next.finish(emit)?;
        } else {
            self.framer = Some(next);
        }
        Ok(())
    }
    fn window(
        &mut self,
        r: &mut Runtime,
        win: Window<'_>,
        canceled: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        if canceled() {
            return Err("transcription canceled".into());
        }
        let first = win.first;
        // Ignore the overlapping left context when checking for a silent
        // packet. Never restart the predictor on silence alone.
        let active = sustained_signal(&win.pcm[if first { 0 } else { super::framing::HALF_FFT }..]);
        let valid = if first {
            win.frames.div_ceil(8)
        } else {
            win.frames / 8
        };
        if valid == 0 {
            return Ok(());
        }
        let mut mel = r.frontend.extract(win).map_err(|e| format!("{e:?}"))?;
        mel.resize(
            128 * if first { 25 } else { 32 },
            (-24.) * std::f32::consts::LN_2,
        );
        let a = self.sub.apply(&mut r.runner, &r.weights, &r.filters, mel)?;
        let encoded = r
            .encoder
            .encode(
                self.history.get_or_insert_with(History::default),
                &r.positions,
                &a,
                self.prompt,
                self.seen,
            )
            .map_err(|e| e.to_string())?;
        for frame in encoded.chunks_exact(640).take(valid) {
            let mut emitted = false;
            Self::decode_frame(&mut self.predictor, r, frame, canceled, |id, prob| {
                self.ids.push(id);
                self.frames.push(self.seen);
                self.probabilities.push(prob);
                emitted = true;
            })?;
            if emitted {
                self.blank_run.clear();
                self.emitted = true;
            } else if !active {
                self.blank_run.clear();
            } else if self.emitted && self.prompt == 101 {
                // On language changes the predictor can stay blank despite
                // sustained speech. Try only uncommitted encoder frames, with
                // an empty label history. No acoustic frames are recomputed.
                self.blank_run.extend_from_slice(frame);
                const GAPS: usize = 24;
                if self.blank_run.len() == GAPS * 640 {
                    let mut alt = Predictor::default();
                    let mut replay = Vec::new();
                    for (i, stored) in self.blank_run.chunks_exact(640).enumerate() {
                        Self::decode_frame(&mut alt, r, stored, canceled, |id, prob| {
                            replay.push((self.seen + 1 - GAPS + i, id, prob))
                        })?;
                    }
                    self.blank_run.clear();
                    if credible_recovery(&r.tokens, &replay)? {
                        self.predictor = alt;
                        for (index, id, prob) in replay {
                            self.ids.push(id);
                            self.frames.push(index);
                            self.probabilities.push(prob);
                        }
                    }
                }
            }
            self.seen += 1;
        }
        Ok(())
    }
    pub(super) fn clear_uncommitted_frames(&mut self) {
        self.blank_run.clear();
        self.emitted = false;
    }
    fn decode_frame(
        predictor: &mut Predictor,
        r: &mut Runtime,
        frame: &[f32],
        canceled: &dyn Fn() -> bool,
        mut emit: impl FnMut(u32, f32),
    ) -> Result<(), String> {
        for _ in 0..MAX_SYMBOLS {
            if canceled() {
                return Err("transcription canceled".into());
            }
            let (label, prob) = predictor
                .next(&mut r.runner, &r.weights, frame)
                .map_err(|e| e.to_string())?;
            if label == BLANK {
                break;
            }
            predictor
                .update(&mut r.runner, &r.weights, label)
                .map_err(|e| e.to_string())?;
            emit(label as u32, prob);
        }
        Ok(())
    }
}

// Exclude low-level dither and isolated impulses. At least two independent
// 10 ms bins must contain more than a single above-floor sample.
fn sustained_signal(pcm: &[f32]) -> bool {
    pcm.chunks(160)
        .filter(|bin| bin.iter().filter(|v| v.abs() > 0.003).nth(7).is_some())
        .nth(1)
        .is_some()
}
fn credible_recovery(tokens: &[String], replay: &[(usize, u32, f32)]) -> Result<bool, String> {
    let mut visible = 0;
    let mut confident = 0;
    let mut last = None;
    for &(frame, id, probability) in replay {
        if !tokenizer::piece(tokens, id)?
            .chars()
            .any(char::is_alphanumeric)
        {
            continue;
        }
        visible += 1;
        if probability > 0.5 && last != Some(frame) {
            confident += 1;
            last = Some(frame);
        }
    }
    Ok(visible >= 3 && confident >= 2)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovery_rejects_dither_impulses_and_hidden_labels() {
        let mut pcm = vec![0.0005; 5120];
        for v in pcm.iter_mut().step_by(160) {
            *v = 0.9;
        }
        assert!(!sustained_signal(&pcm));
        pcm[..320].fill(0.01);
        assert!(sustained_signal(&pcm));
        let tokens = ["<en-US>", "▁", "!", "▁text", "好"].map(String::from);
        for ids in [[0, 1, 2], [3, 4, 0], [3, 1, 4]] {
            let labels: Vec<_> = ids
                .into_iter()
                .enumerate()
                .map(|(i, id)| (i, id, 0.9))
                .collect();
            assert!(!credible_recovery(&tokens, &labels).unwrap());
        }
        assert!(!credible_recovery(&tokens, &[(1, 3, 0.8), (1, 4, 0.8), (2, 3, 0.1)]).unwrap());
        assert!(credible_recovery(&tokens, &[(1, 3, 0.8), (2, 4, 0.8), (3, 3, 0.1)]).unwrap());
    }
    #[test]
    fn split_discards_only_the_pending_blank_run() {
        let mut stream = Stream::new(None).unwrap();
        stream.blank_run.resize(640, 0.);
        stream.seen = 4;
        stream.emitted = true;
        stream.clear_uncommitted_frames();
        assert!(stream.blank_run.is_empty() && !stream.emitted);
        assert_eq!(stream.seen, 4);
    }
}
