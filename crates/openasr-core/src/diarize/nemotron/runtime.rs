use super::features::Features;
use super::graph::Encoder;
use crate::ggml_runtime::{
    AutoGpuPolicy, GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner,
    GgmlCpuGraphThreadingWorkload, GgmlCpuTensor, GgmlLoadedWeightContext,
    GgmlPersistentGraphSession, GgufRuntimeSourcePreflight,
    build_runtime_tensor_reader_from_preflight,
};

const GRAPH_SIZE: usize = 8192;
type Tensor = GgmlCpuTensor<'static>;
type Block = (Vec<f32>, Vec<f32>, Vec<f32>);

pub(crate) struct Runtime {
    graph: Option<Step>,
    weights: GgmlLoadedWeightContext,
    runner: GgmlCpuGraphRunner,
    features: Features,
    workers: usize,
    configured_workers: Option<usize>,
    silence: Vec<f32>,
}

pub(super) fn worker_count(default: usize, limit: Option<u16>) -> usize {
    limit.map(usize::from).unwrap_or(default).clamp(1, default)
}

struct Step {
    shape: (usize, usize),
    session: GgmlPersistentGraphSession,
    mel: Tensor,
    history: Option<Tensor>,
    embeddings: Tensor,
    probabilities: Tensor,
}

impl Step {
    fn new(
        runner: &mut GgmlCpuGraphRunner,
        weights: &GgmlLoadedWeightContext,
        n: usize,
        past: usize,
    ) -> Result<Self, GgmlCpuGraphError> {
        let mut session = runner.start_persistent_graph_session(
            GgmlCpuGraphConfig::metadata_context_bytes(GRAPH_SIZE),
        )?;
        let g = session.builder();
        let mel = g.new_tensor_2d_f32(1024, n, "nemotron_mel")?;
        g.set_input(mel)?;
        let history = if past > 0 {
            let h = g.new_tensor_2d_f32(512, past, "nemotron_history")?;
            g.set_input(h)?;
            Some(h)
        } else {
            None
        };
        let positions = g.new_tensor_1d_i32(n + past, "nemotron_positions")?;
        g.set_input(positions)?;
        let (embeddings, probabilities) =
            Encoder { g, weights }.build(mel, history, positions, n + past)?;
        g.set_output(embeddings)?;
        g.set_output(probabilities)?;
        g.prepare_outputs_for_upload(&[embeddings, probabilities])?;
        let ids: Vec<_> = (0..(n + past) as i32).collect();
        g.set_i32_slice(positions, &ids, "nemotron_positions")?;
        Ok(Self {
            shape: (n, past),
            session,
            mel,
            history,
            embeddings,
            probabilities,
        })
    }

    fn run(
        &mut self,
        mel: &[f32],
        history: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), GgmlCpuGraphError> {
        let (n, past) = self.shape;
        let g = self.session.builder();
        g.set_f32_slice(self.mel, mel, "nemotron_mel")?;
        if let Some(t) = self.history {
            g.set_f32_slice(t, history, "nemotron_history")?;
        }
        let mut out = g
            .compute_outputs_f32(&[
                (self.embeddings, n * 512),
                (self.probabilities, (n + past) * 64),
            ])?
            .into_iter();
        Ok((
            out.next().expect("embedding output"),
            out.next().expect("probability output"),
        ))
    }
}

impl Runtime {
    #[cfg(test)]
    pub(super) fn backend_label(&self) -> String {
        self.runner.backend_label()
    }

    pub(super) fn new(
        preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, String> {
        let reader =
            build_runtime_tensor_reader_from_preflight(preflight).map_err(|e| e.to_string())?;
        let read = |name: &str| {
            let t = reader
                .tensor_index()
                .get(name)
                .ok_or_else(|| format!("missing {name}"))?;
            reader
                .host_tensor_f32_copy_dequantized_by_name(name, &t.dims)
                .map_err(|e| e.to_string())
        };
        let features = Features::new(&read("preprocessor.fb")?)?;
        let silence = read("learnable_sil_emb")?;
        if silence.len() != 512 || silence.iter().any(|x| !x.is_finite()) {
            return Err("invalid silence embedding".into());
        }
        let mut config = GgmlCpuGraphConfig::gated_runtime_default(AutoGpuPolicy::AllBackends);
        config.graph_size = GRAPH_SIZE;
        config.context_bytes = GgmlCpuGraphConfig::metadata_context_bytes(GRAPH_SIZE);
        // On Apple Silicon the CPU scheduler can route large projections to
        // Accelerate. Keep GPU placements direct so a missing kernel fails closed.
        config.use_scheduler = cfg!(target_os = "macos")
            && backend == GgmlCpuGraphBackend::Cpu
            && GgmlCpuGraphConfig::cpu_accelerator_enabled_for_backend(backend);
        config.backend = backend;
        config.n_threads = GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            backend,
            GgmlCpuGraphThreadingWorkload::EncoderPrelude,
        );
        let workers = config.n_threads.unwrap_or(1);
        let runner = GgmlCpuGraphRunner::new(config).map_err(|e| e.to_string())?;
        let weights = runner
            .load_gguf_weight_context_from_preflight(preflight)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            graph: None,
            weights,
            runner,
            workers,
            configured_workers: Some(workers),
            features,
            silence,
        })
    }

    pub(super) fn infer(
        &mut self,
        pcm: &[f32],
        start: usize,
        frames: usize,
        history: &[f32],
        thread_limit: Option<u16>,
    ) -> Result<Block, String> {
        let past = history.len() / 512;
        if !(1..=380).contains(&frames) || past > 304 || !history.len().is_multiple_of(512) {
            return Err("invalid offline block".into());
        }
        // The actor can serve different requests between two adjacent chunks.
        // Never use the previous request's cap as the default for a new call.
        let workers = worker_count(self.workers, thread_limit);
        if self.configured_workers != Some(workers) {
            self.configured_workers = None;
            self.runner
                .reconfigure_cpu_thread_count(workers)
                .map_err(|e| e.to_string())?;
            self.configured_workers = Some(workers);
        }
        let mel = self.features.block(pcm, start * 8, frames * 8, workers)?;
        if self
            .graph
            .as_ref()
            .is_none_or(|step| step.shape != (frames, past) || step.session.is_poisoned())
        {
            self.graph = None;
            self.graph = Some(
                Step::new(&mut self.runner, &self.weights, frames, past)
                    .map_err(|e| e.to_string())?,
            );
        }
        let (embeddings, probs) = self
            .graph
            .as_mut()
            .expect("initialized graph")
            .run(&mel, history)
            .map_err(|e| e.to_string())?;
        if embeddings.iter().chain(&probs).any(|x| !x.is_finite()) {
            return Err("non-finite Sortformer output".into());
        }
        Ok((embeddings, probs, self.silence.clone()))
    }
}
