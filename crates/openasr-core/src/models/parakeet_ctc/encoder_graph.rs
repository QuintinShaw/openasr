//! parakeet-ctc encoder graph (goal-1 S3c): the shared FastConformer
//! subsampling + conformer stack (`models::fastconformer`) with a CTC-head
//! tail, producing `[vocab, frames]` logits.
//!
//! The subsampling op sequence is a verbatim clone of cohere `encode()` (same
//! NeMo dw_striding: regular conv0+ReLU, depthwise conv2, pointwise conv3+ReLU,
//! depthwise conv5, pointwise conv6+ReLU), so the #1 frame-count risk is borrowed
//! from a proven impl. The conformer layers reuse `nn::encoder::conformer_block`
//! and the rel-pos table is generated on the selected backend from a resident
//! inverse-timescale tensor plus per-request position indices;
//! the shared arena/subsampling/conformer-loop skeleton is
//! `models::fastconformer`, which `parakeet_tdt` builds on identically save
//! for its tail (joint encoder projection instead of a CTC head).

#![allow(dead_code)]

use super::encoder_weights::ParakeetEncoderWeights;
use super::graph_config::parakeet_ctc_encoder_graph_config;
use super::runtime_contract::ParakeetCtcExecutionMetadata;
use crate::ggml_runtime::{GgmlCpuGraphError, GgufRuntimeSourcePreflight};
use crate::models::fastconformer::{
    FastConformerGraphError, FastConformerStackConfig,
    parakeet::{Parakeet, ParakeetEncoder},
    parakeet_frontend::ParakeetMelFeatures,
};

#[derive(Debug, thiserror::Error)]
pub(crate) enum ParakeetEncoderError {
    #[error("parakeet-ctc encoder graph build failed at '{step}': {source}")]
    GraphBuildFailed {
        step: &'static str,
        source: GgmlCpuGraphError,
    },
    #[error("parakeet-ctc encoder graph execution failed: {reason}")]
    GraphExecutionFailed { reason: String },
    #[error("parakeet-ctc encoder shape error: {reason}")]
    Shape { reason: String },
}

impl FastConformerGraphError for ParakeetEncoderError {
    fn graph_build_failed(step: &'static str, source: GgmlCpuGraphError) -> Self {
        Self::GraphBuildFailed { step, source }
    }
    fn shape(reason: String) -> Self {
        Self::Shape { reason }
    }
}

/// Encoder output: per-frame CTC logits. `logits[frame * vocab_size + v]` is the
/// logit for token `v` at output frame `frame` (ggml frame-major buffer).
#[derive(Debug, Clone)]
pub(crate) struct ParakeetCtcEncoderOutput {
    pub frame_count: usize,
    pub vocab_size: usize,
    pub logits: Vec<f32>,
}

pub(crate) struct ParakeetCtcEncoderGraph {
    metadata: ParakeetCtcExecutionMetadata,
    encoder: ParakeetEncoder,
}

impl ParakeetCtcEncoderGraph {
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        crate::models::parakeet_runtime_memory::graph_retained_bytes(&self.encoder.core)
    }

    pub(crate) fn new(
        weights: &ParakeetEncoderWeights,
        metadata: ParakeetCtcExecutionMetadata,
        runtime_preflight: &GgufRuntimeSourcePreflight,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self, ParakeetEncoderError> {
        let config = parakeet_ctc_encoder_graph_config(backend);
        let encoder = ParakeetEncoder::build::<ParakeetEncoderError>(
            config,
            metadata.hidden_size,
            runtime_preflight,
            weights,
            Parakeet::Ctc,
        )?;
        Ok(Self { metadata, encoder })
    }

    pub(crate) fn encode(
        &mut self,
        mel: &ParakeetMelFeatures,
    ) -> Result<ParakeetCtcEncoderOutput, ParakeetEncoderError> {
        let metadata = self.metadata;
        let (frame_count, logits) = self.encoder.encode(
            mel,
            FastConformerStackConfig {
                hidden_size: metadata.hidden_size,
                n_heads: metadata.n_heads,
                head_dim: metadata.head_dim,
                conv_kernel: metadata.conv_kernel,
                subsampling_channels: metadata.subsampling_channels,
                scale_input: true,
                allow_f16_glu: false,
            },
            metadata.n_mels,
            metadata.vocab_size,
            |reason| ParakeetEncoderError::GraphExecutionFailed { reason },
        )?;
        Ok(ParakeetCtcEncoderOutput {
            frame_count,
            vocab_size: metadata.vocab_size,
            logits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{
        build_runtime_tensor_reader_from_preflight, load_runtime_source_metadata_and_tensor_index,
    };
    use crate::models::fastconformer::graph::conv_out_dim;
    use crate::models::parakeet_ctc::encoder_weights::load_parakeet_ctc_encoder_weights;
    use crate::models::parakeet_ctc::runtime_contract::parse_parakeet_ctc_execution_metadata;
    use std::path::Path;

    /// S3c gate: build the full encoder graph from the real pack + run it on a
    /// dummy mel; assert finite [vocab, frames] logits with no ggml shape error
    /// (validates subsampling frame-count + conformer + head wiring). WER
    /// correctness is the S4 gate. Skipped when the pack is absent.
    #[test]
    fn encoder_graph_smoke_produces_finite_logits_when_pack_present() {
        let candidates = [Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/models/parakeet-ctc-0.6b/openasr/parakeet-ctc-0.6b-fp16.oasr")];
        let Some(path) = candidates.into_iter().find(|p| p.exists()) else {
            eprintln!("skipping: parakeet-ctc-0.6b pack not present");
            return;
        };
        let preflight =
            load_runtime_source_metadata_and_tensor_index(&path).expect("runtime preflight");
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).expect("reader");
        let gguf_metadata = preflight.metadata.as_ref();
        let metadata = parse_parakeet_ctc_execution_metadata(gguf_metadata).expect("metadata");
        let weights = load_parakeet_ctc_encoder_weights(&reader, &metadata).expect("weights");

        let mut graph = ParakeetCtcEncoderGraph::new(
            &weights,
            metadata,
            &preflight,
            crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        )
        .expect("graph");
        let n_frames = 128usize;
        let mel = ParakeetMelFeatures {
            data: (0..metadata.n_mels * n_frames)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
                .collect(),
            n_frames,
            n_mels: metadata.n_mels,
        };
        let out = graph.encode(&mel).expect("encode");
        let expected_frames = conv_out_dim(conv_out_dim(conv_out_dim(n_frames)));
        assert_eq!(out.frame_count, expected_frames);
        assert_eq!(out.vocab_size, metadata.vocab_size);
        assert_eq!(out.logits.len(), metadata.vocab_size * expected_frames);
        assert!(
            out.logits.iter().all(|v| v.is_finite()),
            "logits must be finite"
        );
    }

    #[test]
    fn encode_rejects_mel_n_mels_that_drifts_from_metadata() {
        let candidates = [Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/models/parakeet-ctc-0.6b/openasr/parakeet-ctc-0.6b-fp16.oasr")];
        let Some(path) = candidates.into_iter().find(|p| p.exists()) else {
            eprintln!("skipping: parakeet-ctc-0.6b pack not present");
            return;
        };
        let preflight =
            load_runtime_source_metadata_and_tensor_index(&path).expect("runtime preflight");
        let reader = build_runtime_tensor_reader_from_preflight(&preflight).expect("reader");
        let gguf_metadata = preflight.metadata.as_ref();
        let metadata = parse_parakeet_ctc_execution_metadata(gguf_metadata).expect("metadata");
        let weights = load_parakeet_ctc_encoder_weights(&reader, &metadata).expect("weights");

        let mut graph = ParakeetCtcEncoderGraph::new(
            &weights,
            metadata,
            &preflight,
            crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        )
        .expect("graph");
        let n_frames = 128usize;
        let wrong_n_mels = metadata.n_mels.saturating_add(1).max(1);
        let mel = ParakeetMelFeatures {
            data: vec![0.0; wrong_n_mels * n_frames],
            n_frames,
            n_mels: wrong_n_mels,
        };
        let err = graph
            .encode(&mel)
            .expect_err("encode must reject mel.n_mels that drifts from metadata");
        match err {
            ParakeetEncoderError::Shape { reason } => {
                assert!(
                    reason.contains(&wrong_n_mels.to_string())
                        && reason.contains(&metadata.n_mels.to_string()),
                    "shape error must report both values, got {reason:?}"
                );
            }
            other => panic!("expected Shape error, got {other:?}"),
        }
    }
}
