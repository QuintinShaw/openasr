//! Canary-180M-Flash has a biased, unscaled FastConformer followed by a
//! 512 -> 1024 projection. Keep the projection on the encoder backend.

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphError, GgufRuntimeSourcePreflight, WeightSlot,
};
use crate::models::fastconformer::graph::build_err;
use crate::models::fastconformer::{
    self, FastConformerContractGeometry, FastConformerEncoderCore, FastConformerGraphError,
    FastConformerStackConfig,
};

use super::encoder_weights::CanaryEncoderWeights;
use super::graph_config::canary_encoder_graph_config;
use super::runtime_contract::{CanaryExecutionMetadata, canary_encoder_geometry};

#[derive(Debug, thiserror::Error)]
pub(super) enum CanaryEncoderError {
    #[error("canary encoder graph failed at '{step}': {source}")]
    Graph {
        step: &'static str,
        source: GgmlCpuGraphError,
    },
    #[error("canary encoder shape error: {0}")]
    Shape(String),
}

impl FastConformerGraphError for CanaryEncoderError {
    fn graph_build_failed(step: &'static str, source: GgmlCpuGraphError) -> Self {
        Self::Graph { step, source }
    }

    fn shape(reason: String) -> Self {
        Self::Shape(reason)
    }
}

pub(super) struct CanaryEncoderOutput {
    pub(super) frame_count: usize,
    pub(super) hidden_size: usize,
    pub(super) rows: Vec<f32>,
}

pub(super) struct CanaryEncoderGraphRuntime {
    geometry: FastConformerContractGeometry,
    decoder_width: usize,
    core: FastConformerEncoderCore,
    projection: WeightSlot,
    bias: WeightSlot,
}

impl CanaryEncoderGraphRuntime {
    pub(super) fn new(
        weights: &CanaryEncoderWeights,
        metadata: CanaryExecutionMetadata,
        preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, CanaryEncoderError> {
        let geometry = canary_encoder_geometry(&metadata);
        let (core, (projection, bias)) = FastConformerEncoderCore::build::<CanaryEncoderError, _>(
            canary_encoder_graph_config(backend),
            0,
            geometry.hidden_size,
            preflight,
            &weights.subsampling,
            &weights.layers,
            |_, loaded| {
                Ok((
                    fastconformer::bind_loaded(loaded, "enc.proj.weight")?,
                    fastconformer::bind_loaded(loaded, "enc.proj.bias")?,
                ))
            },
            |_, _| Ok(()),
        )?;
        Ok(Self {
            geometry,
            decoder_width: metadata.d_model,
            core,
            projection,
            bias,
        })
    }

    pub(super) fn retains_source_mapping(&self) -> bool {
        self.core
            .loaded_weights
            .as_ref()
            .is_some_and(|weights| weights.resident_host_import_capability().is_some())
    }

    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        crate::models::parakeet_runtime_memory::graph_retained_bytes(&self.core)
    }

    pub(super) fn encode(
        &mut self,
        mel: &[f32],
        frames: usize,
    ) -> Result<CanaryEncoderOutput, CanaryEncoderError> {
        self.run_stack(mel, frames, None)
    }

    // Alignment runs can stop at any native block boundary without changing
    // the shared graph or retaining intermediate outputs on real requests.
    fn run_stack(
        &mut self,
        mel: &[f32],
        frames: usize,
        native_prefix: Option<usize>,
    ) -> Result<CanaryEncoderOutput, CanaryEncoderError> {
        let g = self.geometry;
        if frames.checked_mul(g.n_mels) != Some(mel.len()) {
            return Err(CanaryEncoderError::Shape("invalid mel extent".into()));
        }
        let depth = native_prefix.unwrap_or(g.n_layers);
        let layers = self
            .core
            .layers
            .get(..depth)
            .ok_or_else(|| CanaryEncoderError::Shape("missing FastConformer block".into()))?;
        let mut graph = self.core.runner.start_graph();
        let stack = fastconformer::build_conformer_stack::<CanaryEncoderError>(
            &mut graph,
            &self.core.arena,
            self.core.relative_position_inverse_timescales,
            &self.core.sub,
            layers,
            FastConformerStackConfig {
                hidden_size: g.hidden_size,
                n_heads: g.n_heads,
                head_dim: g.head_dim,
                conv_kernel: g.conv_kernel,
                subsampling_channels: g.subsampling_channels,
                scale_input: false,
                allow_f16_glu: false,
            },
            g.n_mels,
            g.n_mels,
            frames,
            "canary_mel",
            "canary_rel_pos",
        )?;
        let (output, hidden_size) = if native_prefix.is_some() {
            (stack.state, g.hidden_size)
        } else {
            let projected = graph
                .mul_mat(self.projection.graph(&self.core.arena), stack.state)
                .map_err(build_err("enc.proj.weight"))?;
            let output = graph
                .add(projected, self.bias.graph(&self.core.arena))
                .map_err(build_err("enc.proj.bias"))?;
            (output, self.decoder_width)
        };
        graph.set_output(output).map_err(build_err("set_output"))?;
        graph
            .prepare_one_shot_outputs_for_upload(&[output])
            .map_err(build_err("prepare_outputs"))?;
        fastconformer::upload_graph_f32(&mut graph, stack.mel_t, mel, "upload_mel")?;
        if !layers.is_empty() {
            fastconformer::upload_graph_f32(
                &mut graph,
                stack.positions_t,
                &stack.positions,
                "upload_positions",
            )?;
        }
        let frame_count = stack.subsampled_frames;
        let len = frame_count
            .checked_mul(hidden_size)
            .ok_or_else(|| CanaryEncoderError::Shape("encoder output extent overflow".into()))?;
        let rows = graph
            .compute_output_f32(output, len)
            .map_err(build_err("compute_encoder"))?;
        Ok(CanaryEncoderOutput {
            frame_count,
            hidden_size,
            rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::build_runtime_tensor_reader_from_preflight;
    use crate::models::canary::encoder_weights::load_canary_encoder_weights;
    use crate::models::canary::frontend::CanaryFrontend;
    use crate::models::canary::runtime_contract::parse_canary_execution_metadata;
    use crate::models::pack_verifier::{PackCandidate, PackVerifier};
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires OPENASR_CANARY_REAL_PACK, OPENASR_CANARY_REAL_WAV and OPENASR_CANARY_ALIGN_DIR"]
    fn real_pack_encoder_alignment_dump() {
        let path = |key| PathBuf::from(std::env::var_os(key).expect("missing alignment input"));
        let pack = path("OPENASR_CANARY_REAL_PACK");
        let wav = path("OPENASR_CANARY_REAL_WAV");
        let dir = path("OPENASR_CANARY_ALIGN_DIR");
        let verified = PackVerifier
            .verify_candidate(PackCandidate::new(&pack))
            .unwrap();
        let preflight = verified.preflight();
        let metadata = parse_canary_execution_metadata(preflight.metadata()).unwrap();
        let reader = build_runtime_tensor_reader_from_preflight(preflight).unwrap();
        let weights = load_canary_encoder_weights(&reader, &metadata).unwrap();
        let mut runtime =
            CanaryEncoderGraphRuntime::new(&weights, metadata, preflight, GgmlCpuGraphBackend::Cpu)
                .unwrap();
        let samples =
            crate::api::audio_io::load_wav_16khz_mono_f32_v0(wav, "canary", "clip").unwrap();
        let features = CanaryFrontend::new(&reader)
            .unwrap()
            .features_from_samples(&samples)
            .unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        let dump = |name: &str, values: &[f32]| {
            assert!(values.iter().all(|v| v.is_finite()), "{name}");
            let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
        };
        dump("enc.mel.in", &features.data);
        assert_eq!(runtime.geometry.n_layers, 17);
        for (depth, name) in [
            (0, "enc.pre_encode.out"),
            (1, "enc.block.0.out"),
            (9, "enc.block.8.out"),
            (17, "enc.block.16.out"),
        ] {
            let output = runtime
                .run_stack(&features.data, features.n_frames, Some(depth))
                .unwrap();
            assert_eq!(output.hidden_size, 512);
            assert_eq!(output.frame_count, features.n_frames.div_ceil(8));
            dump(name, &output.rows);
            if depth == 17 {
                // This checkpoint has no encoder-level norm after block 16.
                dump("enc.native", &output.rows);
            }
        }
        let output = runtime.encode(&features.data, features.n_frames).unwrap();
        assert_eq!(output.hidden_size, 1024);
        assert_eq!(output.frame_count, features.n_frames.div_ceil(8));
        dump("enc.final", &output.rows);
    }
}
