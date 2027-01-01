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
    frame_sync_streaming_driver::{FrameSyncDecodeState, TransducerStep, TransducerStepExecutor},
    prepared_runtime_cache::PreparedRuntimeQuoteBuilder,
    system_memory_owner::SystemMemoryAllocationQuote,
};
const WINDOW_FRAMES: usize = 4;
const RECOVERY_WINDOWS: usize = 6;
const RECOVERY_FRAMES: usize = WINDOW_FRAMES * RECOVERY_WINDOWS;

pub(super) struct Runtime {
    encoder: graph::Encoder,
    runner: GgmlCpuGraphRunner,
    weights: GgmlLoadedWeightContext,
    filters: Filters,
    frontend: Frontend,
    pub(super) tokens: Vec<String>,
    retained: u64,
}
impl Runtime {
    #[cfg(test)]
    pub(super) fn check_encoder_rebind(&mut self) {
        let features: Vec<_> = (0..4352 * WINDOW_FRAMES)
            .map(|i| (i % 251) as f32 / 125. - 1.)
            .collect();
        let encode = |encoder: &mut graph::Encoder| {
            encoder
                .encode(&mut History::default(), &features, 101, 0)
                .unwrap()
        };
        let before = encode(&mut self.encoder);
        // Negative control: a missing refresh must be visible even when
        // the scheduler happens to reuse the previous buffer untouched.
        if self.runner.uses_scheduler() {
            self.encoder.check_position_sensitivity(&before, &encode);
        }
        // Force a transient allocation between identical encoder calls.
        {
            let mut g = self.runner.start_graph();
            let len = 24 * 1024 * 183;
            let input = g.new_tensor_2d_f32(1024, len / 1024, "scratch").unwrap();
            let output = g.relu(input).unwrap();
            let scratch = vec![7.; len];
            let result = graph::run(&mut g, &[(input, &scratch)], &[(output, len)]).unwrap();
            assert!(result[0].iter().all(|&v| v == 7.));
        }
        assert_eq!(before, encode(&mut self.encoder));
    }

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
        Self::quote_with_vocabulary(source, tokenizer::validate_metadata(source.metadata())?)
    }

    fn quote_with_vocabulary(
        source: &GgufRuntimeSourcePreflight,
        tokens: &[String],
    ) -> Result<SystemMemoryAllocationQuote, String> {
        let mut q = PreparedRuntimeQuoteBuilder::new::<Self>(source.runtime_source.content_id());
        // Graph and mapped weights have separate owners. Include projected
        // positions, frontend filters, session history and the decoded vocabulary.
        q.add_owned_elements::<f32>(24 * 1024 * (63 + 120) + 65536, "stream caches")
            .map_err(|e| e.to_string())?;
        // During a speculative restart the old encoder state stays live
        // until the replacement passes the label confidence checks.
        q.add_owned_elements::<f32>(
            24 * 1024 * 120 + RECOVERY_FRAMES as u64 * 4352,
            "acoustic recovery",
        )
        .map_err(|e| e.to_string())?;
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
        let vocabulary = super::runtime_contract::validated_vocabulary(source)?;
        let retained = Self::quote_with_vocabulary(source, vocabulary)?.retained_bytes;
        let tokens = vocabulary.to_vec();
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
        let encoder = graph::Encoder::build(&mut runner, &weights).map_err(|e| e.to_string())?;
        Ok(Self {
            encoder,
            runner,
            weights,
            filters,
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
    decode: FrameSyncDecodeState,
    history_start: usize,
    pending_features: Vec<Vec<f32>>,
    blank_run: Vec<f32>,
    pending_boundary: Option<(usize, f32)>,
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
            decode: FrameSyncDecodeState::default(),
            history_start: 0,
            pending_features: Vec::new(),
            emitted: false,
            blank_run: Vec::new(),
            pending_boundary: None,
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
            self.flush_boundary();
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
                &a,
                self.prompt,
                self.decode.frame - self.history_start,
            )
            .map_err(|e| e.to_string())?;
        let mut labelled = false;
        let mut labels = Vec::new();
        for frame in encoded.chunks_exact(640).take(valid) {
            labels.clear();
            let at = self.decode.frame;
            decode_frame(
                &mut self.decode,
                &mut self.predictor,
                r,
                frame,
                canceled,
                |id, prob| {
                    labels.push((id, prob));
                },
            )?;
            labelled |= !labels.is_empty();
            if self.queue_prediction(at, &labels, active) {
                // On language changes the predictor can stay blank despite
                // sustained speech. Try only uncommitted encoder frames, with
                // an empty label history. No acoustic frames are recomputed.
                self.blank_run.extend_from_slice(frame);
                if self.blank_run.len() == RECOVERY_FRAMES * 640 {
                    let mut alt = Predictor::default();
                    let mut replay = Vec::new();
                    let mut retry = FrameSyncDecodeState::default();
                    for (i, stored) in self.blank_run.chunks_exact(640).enumerate() {
                        decode_frame(&mut retry, &mut alt, r, stored, canceled, |id, prob| {
                            replay.push((at + 1 - RECOVERY_FRAMES + i, id, prob))
                        })?;
                    }
                    labelled |= self.finish_predictor_retry(at, &r.tokens, alt, &replay)?;
                }
            }
        }
        // Never replay across a label, silence, an explicit language hint
        // or a short tail. The cheaper predictor-only attempt runs first.
        if self.emitted && self.prompt == 101 && active && valid == WINDOW_FRAMES && !labelled {
            self.pending_features.push(a);
            if self.pending_features.len() == RECOVERY_WINDOWS {
                let accepted = self.recover_acoustic_context(r, canceled)?;
                self.finish_acoustic_attempt(accepted);
            }
        } else {
            self.pending_features.clear();
        }
        Ok(())
    }

    fn finish_acoustic_attempt(&mut self, accepted: bool) {
        self.pending_features.clear();
        // Predictor retries start at the first blank, which can be in
        // the middle of a window. A rejected acoustic retry must keep
        // any trailing frames already queued for the next predictor retry.
        if accepted {
            self.clear_predictor_retry();
        }
    }

    fn recover_acoustic_context(
        &mut self,
        r: &mut Runtime,
        canceled: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        let start = self.decode.frame - RECOVERY_FRAMES;
        let mut history = History::default();
        let mut predictor = Predictor::default();
        let mut retry = FrameSyncDecodeState::default();
        let mut labels = Vec::new();
        for (index, features) in self.pending_features.iter().enumerate() {
            if canceled() {
                return Err("transcription canceled".into());
            }
            let offset = index * WINDOW_FRAMES;
            let frames = r
                .encoder
                .encode(&mut history, features, self.prompt, offset)
                .map_err(|e| e.to_string())?;
            for (i, frame) in frames.chunks_exact(640).enumerate() {
                decode_frame(
                    &mut retry,
                    &mut predictor,
                    r,
                    frame,
                    canceled,
                    |id, prob| {
                        labels.push((start + offset + i, id, prob));
                    },
                )?;
            }
        }
        let accepted = credible_recovery(&r.tokens, &labels)?;
        if accepted {
            self.history = Some(history);
            self.history_start = start;
            self.predictor = predictor;
            for (index, id, prob) in labels {
                self.ids.push(id);
                self.frames.push(index);
                self.probabilities.push(prob);
            }
        }
        Ok(accepted)
    }
    fn emit(&mut self, frame: usize, id: u32, probability: f32) {
        self.frames.push(frame);
        self.ids.push(id);
        self.probabilities.push(probability);
    }

    fn flush_boundary(&mut self) {
        if let Some((at, probability)) = self.pending_boundary.take() {
            self.emit(at, WORD_BOUNDARY, probability);
        }
    }

    // A lone SentencePiece space is invisible until the next piece. Defer it
    // across packets so a restart can recover speech just before the space
    // without rewriting any committed text or moving token timestamps.
    fn queue_prediction(&mut self, frame: usize, labels: &[(u32, f32)], active: bool) -> bool {
        let eligible = active && self.emitted && self.prompt == 101;
        if eligible {
            if labels.is_empty() {
                return true;
            }
            if let [(WORD_BOUNDARY, prob)] = labels
                && self.pending_boundary.is_none()
                && !self.blank_run.is_empty()
            {
                self.pending_boundary = Some((frame, *prob));
                return true;
            }
        }
        self.flush_boundary();
        self.blank_run.clear();
        self.emitted |= !labels.is_empty();
        for &(id, prob) in labels {
            self.emit(frame, id, prob);
        }
        false
    }

    fn finish_predictor_retry(
        &mut self,
        frame: usize,
        tokens: &[String],
        alt: Predictor,
        replay: &[Label],
    ) -> Result<bool, String> {
        if let Some((at, _)) = self.pending_boundary {
            // Require the same word start within one encoder window and
            // independent evidence of continued speech after the boundary.
            let aligned = matches!(replay, [(first, WORD_BOUNDARY, _), ..] if *first <= at && at - first < WINDOW_FRAMES);
            let after = replay.partition_point(|&(frame, _, _)| frame <= at);
            if !aligned || !credible_recovery(tokens, &replay[after..])? {
                self.flush_boundary();
                // Retain exactly the trailing blanks for the ordinary retry.
                self.blank_run
                    .drain(..(RECOVERY_FRAMES - (frame - at)) * 640);
                return Ok(false);
            }
        } else if !credible_recovery(tokens, replay)? {
            self.blank_run.clear();
            return Ok(false);
        }
        self.clear_predictor_retry();
        self.predictor = alt;
        for &(frame, id, prob) in replay {
            self.emit(frame, id, prob);
        }
        Ok(true)
    }

    fn clear_predictor_retry(&mut self) {
        self.blank_run.clear();
        self.pending_boundary = None;
    }
    pub(super) fn clear_uncommitted_frames(&mut self) {
        self.clear_predictor_retry();
        self.pending_features.clear();
        self.emitted = false;
    }
}

struct FrameDecoder<'a, F> {
    predictor: &'a mut Predictor,
    runtime: &'a mut Runtime,
    encoder_frame: &'a [f32],
    emit: F,
}

impl<F: FnMut(u32, f32)> TransducerStepExecutor for FrameDecoder<'_, F> {
    const POLL_EACH_SYMBOL: bool = true;

    fn step(&mut self, _: usize) -> Result<TransducerStep, String> {
        let (id, probability) = self
            .predictor
            .next(
                &mut self.runtime.runner,
                &self.runtime.weights,
                self.encoder_frame,
            )
            .map_err(|e| e.to_string())?;
        Ok(TransducerStep::rnnt(id as u32, probability, BLANK as u32))
    }

    fn accept_token(
        &mut self,
        _: usize,
        id: u32,
        probability: f32,
        _: usize,
    ) -> Result<(), String> {
        self.predictor
            .update(&mut self.runtime.runner, &self.runtime.weights, id as usize)
            .map_err(|e| e.to_string())?;
        (self.emit)(id, probability);
        Ok(())
    }
}

fn decode_frame(
    state: &mut FrameSyncDecodeState,
    predictor: &mut Predictor,
    runtime: &mut Runtime,
    encoder_frame: &[f32],
    canceled: &dyn Fn() -> bool,
    emit: impl FnMut(u32, f32),
) -> Result<(), String> {
    state
        .decode(
            1,
            MAX_SYMBOLS,
            &mut FrameDecoder {
                predictor,
                runtime,
                encoder_frame,
                emit,
            },
            canceled,
            |_| {},
        )
        .map_err(|e| e.to_string())
}

// Exclude low-level dither and isolated impulses. At least two independent
// 10 ms bins must contain more than a single above-floor sample.
fn sustained_signal(pcm: &[f32]) -> bool {
    pcm.chunks(160)
        .filter(|bin| bin.iter().filter(|v| v.abs() > 0.003).nth(7).is_some())
        .nth(1)
        .is_some()
}
// Token 2 is validated as the standalone word marker at pack admission.
const WORD_BOUNDARY: u32 = 2;
type Label = (usize, u32, f32);
fn credible_recovery(tokens: &[String], replay: &[Label]) -> Result<bool, String> {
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
    fn pending_space() -> Stream {
        let mut s = Stream::new(None).unwrap();
        assert!(!s.queue_prediction(0, &[(3, 0.9)], true));
        s.blank_run.resize(10 * 640, 1.);
        assert!(s.queue_prediction(11, &[(WORD_BOUNDARY, 0.6)], true));
        assert_eq!(s.ids, [3]);
        s.blank_run.resize(RECOVERY_FRAMES * 640, 2.);
        s
    }

    #[test]
    fn retry_keeps_original_frames_across_output_drains() {
        let tokens = ["<unk>", "!", "▁", "a"].map(String::from);
        for drain in [false, true] {
            let mut s = pending_space();
            if drain {
                s.ids.clear();
                s.frames.clear();
                s.probabilities.clear();
            }
            let mut replay = [9, 9, 12, 15, 18].map(|f| (f, 3, 0.9));
            replay[0].1 = WORD_BOUNDARY;
            assert!(
                s.finish_predictor_retry(RECOVERY_FRAMES, &tokens, Predictor::default(), &replay)
                    .unwrap()
            );
            s.flush_boundary();
            let start = usize::from(!drain);
            assert_eq!(&s.ids[start..], &[2, 3, 3, 3, 3]);
            assert_eq!(&s.frames[start..], &[9, 9, 12, 15, 18]);
            assert_eq!(&s.probabilities[start..], &[0.9; 5]);
            assert!(s.blank_run.is_empty());
        }
    }

    #[test]
    fn rejected_boundary_retry_preserves_space_and_blank_suffix() {
        let tokens = ["<unk>", "!", "▁", "a"].map(String::from);
        for (start, id, frames) in [
            (1, 2, [2, 3, 4]),
            (9, 2, [9, 10, 11]),
            (7, 2, [12, 13, 14]),
            (12, 2, [13, 14, 15]),
            (11, 3, [12, 13, 14]),
        ] {
            let mut s = pending_space();
            let mut replay = vec![(start, id, 0.8)];
            replay.extend(frames.map(|f| (f, 3, 0.9)));
            assert!(
                !s.finish_predictor_retry(RECOVERY_FRAMES, &tokens, Predictor::default(), &replay)
                    .unwrap()
            );
            assert_eq!(s.blank_run, vec![2.; 13 * 640]);
            assert_eq!(s.ids, [3, WORD_BOUNDARY]);
            assert_eq!(s.frames, [0, 11]);
            assert_eq!(s.probabilities, [0.9, 0.6]);
            assert!(s.pending_boundary.is_none());
        }
    }

    #[test]
    fn deferred_space_flushes_before_speech_or_silence_but_not_after_split() {
        let mut s = pending_space();
        assert!(!s.queue_prediction(RECOVERY_FRAMES, &[(3, 0.7)], true));
        assert_eq!(s.ids, [3, 2, 3]);
        assert_eq!(s.frames, [0, 11, 24]);
        let mut s = pending_space();
        assert!(!s.queue_prediction(RECOVERY_FRAMES, &[], false));
        assert_eq!(s.ids, [3, 2]);
        assert!(s.blank_run.is_empty());
        let mut s = pending_space();
        s.clear_uncommitted_frames();
        s.flush_boundary();
        assert_eq!(s.ids, [3]);
        let mut s = Stream::new(Some("en")).unwrap();
        s.emitted = true;
        s.blank_run.resize(640, 0.);
        assert!(!s.queue_prediction(0, &[(WORD_BOUNDARY, 0.8)], true));
        assert_eq!(s.ids, [WORD_BOUNDARY]);
    }

    #[test]
    fn rejected_restart_keeps_unaligned_predictor_tail() {
        for tail in 1..WINDOW_FRAMES {
            let mut stream = Stream::new(None).unwrap();
            stream.blank_run.resize(tail * 640, 1.);
            stream.pending_features.resize(RECOVERY_WINDOWS, vec![]);
            stream.finish_acoustic_attempt(false);
            assert!(stream.pending_features.is_empty());
            assert_eq!(stream.blank_run.len(), tail * 640);
            stream.finish_acoustic_attempt(true);
            assert!(stream.blank_run.is_empty());
        }
    }
    #[test]
    fn split_discards_only_the_pending_blank_run() {
        let mut stream = Stream::new(None).unwrap();
        stream.blank_run.resize(640, 0.);
        stream.pending_features.push(vec![0.; 4352 * WINDOW_FRAMES]);
        stream.decode.frame = 4;
        stream.history_start = 2;
        stream.emitted = true;
        stream.clear_uncommitted_frames();
        assert!(stream.blank_run.is_empty() && !stream.emitted);
        assert!(stream.pending_features.is_empty());
        assert_eq!(stream.history_start, 2);
        assert_eq!(stream.decode.frame, 4);
    }
}
