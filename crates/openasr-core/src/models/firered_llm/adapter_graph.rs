//! The FireRedASR2-LLM Adapter: 2x frame-stacking + `Linear -> ReLU -> Linear`
//! (upstream `fireredasr2/models/module/adapter.py`, 32 lines, fully
//! transcribed here), run as a small ggml graph.
//!
//! This used to be a plain host-side computation (see git history): the two
//! weight matrices are small (~22M params total, ~88MB f32), so a hand-rolled
//! `mul_mat` graph looked like unneeded plumbing for a one-shot-per-utterance
//! op. Measurement on real packs proved that wrong -- the host path called
//! `host_tensor_f32_copy_dequantized_by_name`, fully dequantizing both weight
//! matrices to f32 on every `execute` (88MB, scalar Rust), then ran the
//! ~2.76B multiply-adds (137 output frames x (3584x2048 + 3584x3584) for the
//! q4_k pack's dims) through a hand-written scalar double loop with no SIMD.
//! That measured at 2868ms -- 18.4% of the whole q4_k/Metal `execute` call,
//! more than the entire 16-layer Conformer encoder (1420ms) it follows. A
//! ggml graph instead keeps the weights quantized (`ggml_mul_mat` dequantizes
//! on the fly, fused into the SIMD/Accelerate-backed kernel) and runs the
//! whole forward as two `mul_mat`s.
//!
//! Frame-stacking is free here: the encoder's output rows are token-major
//! `[frame][hidden]` contiguous f32, i.e. exactly ggml's `ne0=hidden,
//! ne1=frame_count` convention (hidden fastest-varying/contiguous). Since
//! `downsample_rate` adjacent frames' hidden vectors are already back-to-back
//! in memory, `ggml_reshape_2d` into `ne0=hidden*downsample_rate,
//! ne1=frame_count/downsample_rate` produces exactly the "concatenate
//! `downsample_rate` adjacent frames into one wider row" the upstream
//! `adapter.py::forward` does -- no permute/cont required. The on-disk weight
//! tensors are already stored `[input_width, output_width]` (ggml's
//! `mul_mat` lhs convention), so they're used directly via
//! `GgmlLoadedTensor::as_graph_tensor`, matching every other projection in
//! this crate (e.g. the shared FireRed encoder's Conformer projections).
//!
//! Runs on its own small [`GgmlCpuGraphRunner`] + [`GgmlLoadedWeightContext`],
//! loaded from the same [`crate::GgufRuntimeSourcePreflight`] the encoder
//! stage was built from (no second `File::open`/mmap/parse of the `.oasr` GGUF),
//! reusing the encoder's exact backend/thread policy
//! ([`firered_encoder_graph_config`]) since the adapter is the very next
//! stage in the same pipeline and should follow the same Auto-Metal/CPU
//! choice the encoder made.

use thiserror::Error;

use crate::ggml_runtime::{
    GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlLoadedTensor, GgmlLoadedWeightBindingIdentity,
    GgmlLoadedWeightContext,
};
use crate::models::runtime_receipts::RuntimeOwnerGuard;
use crate::nn::firered_encoder_support::graph::start_firered_component_receipt;
use crate::nn::firered_encoder_support::graph_config::firered_encoder_graph_config;

use super::tensor_names::{
    ADAPTER_LINEAR1_BIAS, ADAPTER_LINEAR1_WEIGHT, ADAPTER_LINEAR2_BIAS, ADAPTER_LINEAR2_WEIGHT,
};

const ADAPTER_ENC_ROWS_TENSOR_NAME: &str = "firered_llm_adapter_enc_rows";

#[derive(Debug, Error)]
pub(crate) enum FireRedLlmAdapterError {
    #[error("firered-llm adapter runtime failed at '{step}': {source}")]
    GraphBuildFailed {
        step: &'static str,
        #[source]
        source: GgmlCpuGraphError,
    },
    #[error("firered-llm adapter is missing tensor '{name}'")]
    MissingTensor { name: &'static str },
    #[error(
        "firered-llm adapter encoder rows shape is invalid: frame_count={frame_count} encoder_d_model={encoder_d_model} values_len={values_len}"
    )]
    InvalidEncoderRowsShape {
        frame_count: usize,
        encoder_d_model: usize,
        values_len: usize,
    },
    #[error(
        "firered-llm adapter has zero output frames (frame_count={frame_count} < downsample_rate={downsample_rate})"
    )]
    NoOutputFrames {
        frame_count: usize,
        downsample_rate: usize,
    },
    #[error("firered-llm adapter graph execution failed: {reason}")]
    GraphExecutionFailed { reason: String },
    #[error("firered-llm adapter output contains non-finite values")]
    NonFiniteValues,
    #[error("firered-llm adapter shape overflowed")]
    ShapeOverflow,
}

fn map_err(step: &'static str, source: GgmlCpuGraphError) -> FireRedLlmAdapterError {
    FireRedLlmAdapterError::GraphBuildFailed { step, source }
}

fn tensor(
    loaded: &GgmlLoadedWeightContext,
    name: &'static str,
) -> Result<GgmlLoadedTensor, FireRedLlmAdapterError> {
    loaded
        .tensor(name)
        .ok_or(FireRedLlmAdapterError::MissingTensor { name })
}

/// Owns the adapter's own small ggml runner + mmap'd weight context across
/// calls, mirroring `FireRedEncoderGraphRuntime`'s shape (own runtime, single-
/// shot graph per call -- the adapter runs exactly once per utterance so
/// there is no incremental state to persist across calls).
pub(crate) struct FireRedLlmAdapterGraphRuntime {
    runner: GgmlCpuGraphRunner,
    _loaded: GgmlLoadedWeightContext,
    linear1_weight: GgmlLoadedTensor,
    linear1_bias: GgmlLoadedTensor,
    linear2_weight: GgmlLoadedTensor,
    linear2_bias: GgmlLoadedTensor,
    /// Dropped after the native runner and loaded binding.
    _receipt_owner: Option<RuntimeOwnerGuard>,
}

impl FireRedLlmAdapterGraphRuntime {
    pub(crate) const fn retained_system_memory_bytes(&self) -> u64 {
        // Native runner/context allocations are admitted by the backend. The
        // Rust owner retains only four Copy tensor descriptors.
        0
    }

    pub(crate) fn graph_lane(&self) -> (crate::ggml_runtime::GgmlCpuGraphBackend, bool) {
        (self.runner.backend_kind(), self.runner.uses_scheduler())
    }

    pub(crate) fn loaded_weight_binding_identity(&self) -> GgmlLoadedWeightBindingIdentity {
        self.runner.loaded_weight_binding_identity(&self._loaded)
    }

    pub(crate) fn release_transient_compute_memory(
        &mut self,
    ) -> Result<(), FireRedLlmAdapterError> {
        self.runner
            .release_transient_scheduler_working_set()
            .map_err(|source| map_err("release_transient_scheduler_working_set", source))
    }

    pub(crate) fn new_from_preflight(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self, FireRedLlmAdapterError> {
        let runner = GgmlCpuGraphRunner::new(firered_encoder_graph_config(backend))
            .map_err(|source| map_err("runner_init", source))?;
        let loaded = runner
            .load_gguf_weight_context_from_preflight(preflight)
            .map_err(|source| map_err("load_gguf_weight_context", source))?;
        let linear1_weight = tensor(&loaded, ADAPTER_LINEAR1_WEIGHT)?;
        let linear1_bias = tensor(&loaded, ADAPTER_LINEAR1_BIAS)?;
        let linear2_weight = tensor(&loaded, ADAPTER_LINEAR2_WEIGHT)?;
        let linear2_bias = tensor(&loaded, ADAPTER_LINEAR2_BIAS)?;
        let receipt_owner = start_firered_component_receipt(
            "firered-llm-adapter",
            preflight.runtime_source.content_id(),
            backend,
        );
        Ok(Self {
            runner,
            _loaded: loaded,
            linear1_weight,
            linear1_bias,
            linear2_weight,
            linear2_bias,
            _receipt_owner: receipt_owner,
        })
    }

    /// Run the Adapter over a full utterance's encoder output. Upstream
    /// (`adapter.py::forward`): drop the trailing `seq_len % downsample_rate`
    /// frames, reshape adjacent `downsample_rate` frames into one wider row,
    /// `linear1 -> relu -> linear2`. Returns (token-major output rows,
    /// `output_frame_count`); `output_frame_count = frame_count /
    /// downsample_rate` (integer division, matching upstream's truncation,
    /// not rounding).
    pub(crate) fn run(
        &mut self,
        encoder_rows: &[f32],
        frame_count: usize,
        encoder_d_model: usize,
        downsample_rate: usize,
        llm_dim: usize,
    ) -> Result<(Vec<f32>, usize), FireRedLlmAdapterError> {
        let expected_len = frame_count.checked_mul(encoder_d_model).ok_or(
            FireRedLlmAdapterError::InvalidEncoderRowsShape {
                frame_count,
                encoder_d_model,
                values_len: encoder_rows.len(),
            },
        )?;
        if encoder_rows.len() != expected_len {
            return Err(FireRedLlmAdapterError::InvalidEncoderRowsShape {
                frame_count,
                encoder_d_model,
                values_len: encoder_rows.len(),
            });
        }
        if encoder_rows.iter().any(|value| !value.is_finite()) {
            return Err(FireRedLlmAdapterError::NonFiniteValues);
        }

        let downsample_rate = downsample_rate.max(1);
        let output_frame_count = frame_count / downsample_rate;
        if output_frame_count == 0 {
            return Err(FireRedLlmAdapterError::NoOutputFrames {
                frame_count,
                downsample_rate,
            });
        }
        let stacked_width = encoder_d_model
            .checked_mul(downsample_rate)
            .ok_or(FireRedLlmAdapterError::ShapeOverflow)?;
        // Truncate trailing `frame_count % downsample_rate` frames by only
        // uploading the frames that form a complete stacked group -- matches
        // upstream's `seq_len // downsample_rate * downsample_rate` slice.
        let valid_frame_count = output_frame_count
            .checked_mul(downsample_rate)
            .ok_or(FireRedLlmAdapterError::ShapeOverflow)?;
        let valid_len = valid_frame_count
            .checked_mul(encoder_d_model)
            .ok_or(FireRedLlmAdapterError::ShapeOverflow)?;

        let mut graph = self.runner.start_graph();
        let enc_rows = graph
            .new_tensor_2d_f32(
                encoder_d_model,
                valid_frame_count,
                ADAPTER_ENC_ROWS_TENSOR_NAME,
            )
            .map_err(|source| map_err("ggml_new_tensor_2d(enc_rows)", source))?;
        graph
            .set_input(enc_rows)
            .map_err(|source| map_err("ggml_set_input(enc_rows)", source))?;

        let stacked = graph
            .reshape_2d(enc_rows, stacked_width, output_frame_count)
            .map_err(|source| map_err("ggml_reshape_2d(adapter_stack)", source))?;

        let mut hidden = graph
            .mul_mat(self.linear1_weight.as_graph_tensor(), stacked)
            .map_err(|source| map_err("ggml_mul_mat(adapter_linear1)", source))?;
        hidden = graph
            .add(hidden, self.linear1_bias.as_graph_tensor())
            .map_err(|source| map_err("ggml_add(adapter_linear1_bias)", source))?;
        hidden = graph
            .relu(hidden)
            .map_err(|source| map_err("ggml_relu(adapter)", source))?;

        let mut output = graph
            .mul_mat(self.linear2_weight.as_graph_tensor(), hidden)
            .map_err(|source| map_err("ggml_mul_mat(adapter_linear2)", source))?;
        output = graph
            .add(output, self.linear2_bias.as_graph_tensor())
            .map_err(|source| map_err("ggml_add(adapter_linear2_bias)", source))?;

        graph
            .set_output(output)
            .map_err(|source| map_err("ggml_set_output(adapter)", source))?;
        graph
            .prepare_outputs_for_upload(&[output])
            .map_err(|source| map_err("ggml_prepare_outputs(adapter)", source))?;
        graph
            .set_f32_slice(
                enc_rows,
                &encoder_rows[..valid_len],
                ADAPTER_ENC_ROWS_TENSOR_NAME,
            )
            .map_err(|source| map_err("ggml_set_f32_slice(enc_rows)", source))?;

        let expected_output_len = output_frame_count
            .checked_mul(llm_dim)
            .ok_or(FireRedLlmAdapterError::ShapeOverflow)?;
        let rows = graph
            .compute_output_f32(output, expected_output_len)
            .map_err(|error| FireRedLlmAdapterError::GraphExecutionFailed {
                reason: error.to_string(),
            })?;
        if rows.iter().any(|value| !value.is_finite()) {
            return Err(FireRedLlmAdapterError::NonFiniteValues);
        }

        Ok((rows, output_frame_count))
    }
}
