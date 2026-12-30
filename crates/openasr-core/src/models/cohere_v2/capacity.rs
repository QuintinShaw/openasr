use super::graph::MAX_POSITIONS;
use super::runtime_contract::{CohereV2ExecutionMetadata, parse_cohere_v2_execution_metadata};
use crate::audio::nemo_filterbank::encoder_frame_count;
use crate::capacity::topology::{
    DecoderStateDemandScope, DecoderStatePlan, DecoderStateTopology, InvocationEnvelope,
    InvocationShapeInput, PositionBoundProof, StateBytes, StateDemand, StateKind, TopologyError,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderStatePlanningError, GgmlAsrDecoderStatePlanningInput,
    GgmlAsrDecoderStateStreamContract,
};
use crate::models::seq2seq_decoder_state::Seq2SeqStateIds;

pub(super) const IDS: Seq2SeqStateIds = Seq2SeqStateIds {
    self_attention: "cohere_v2.decoder.self_kv",
    cross_attention: "cohere_v2.decoder.cross_kv",
};
pub(super) const STREAMS: &[GgmlAsrDecoderStateStreamContract] = &[
    GgmlAsrDecoderStateStreamContract::new(IDS.self_attention, StateKind::SelfAttentionKv),
    GgmlAsrDecoderStateStreamContract::new(IDS.cross_attention, StateKind::CrossAttentionKv),
];
const FAMILY: &str = "cohere-transcribe-v2";

#[derive(Clone, Copy, PartialEq)]
pub(super) struct CacheShape {
    pub(super) model: CohereV2ExecutionMetadata,
    pub(super) max_frames: usize,
    pub(super) element_bytes: usize,
}

impl CacheShape {
    /// Choose the layout before admission. The final group can contain one
    /// slice even when the worker pool is wider, so it must retain the same
    /// element width as the request's quote.
    pub(super) fn new(
        model: CohereV2ExecutionMetadata,
        max_frames: usize,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
        request: &crate::models::ggml_asr_executor::GgmlAsrExecutionOptions,
    ) -> Self {
        let half = backend == crate::ggml_runtime::GgmlCpuGraphBackend::Metal
            || request.concurrent_slice_width > 1;
        let element_bytes = if half {
            size_of::<u16>()
        } else {
            size_of::<f32>()
        };
        Self {
            model,
            max_frames,
            element_bytes,
        }
    }
}

impl DecoderStateTopology for CacheShape {
    fn demands(
        &self,
        scope: DecoderStateDemandScope<InvocationShapeInput, InvocationEnvelope>,
    ) -> Result<Vec<StateDemand>, TopologyError> {
        let input = match scope {
            DecoderStateDemandScope::ExactInvocation(i) => i,
            DecoderStateDemandScope::StableEnvelope(e) => e.maximum_invocation(),
        };
        let m = self.model;
        let frames = encoder_frame_count(
            m.n_fft,
            m.hop_length,
            m.sample_rate_hz,
            input.samples(),
            input.sample_rate_hz().get(),
        )?;
        let demand = |id, kind, span, limit, heads| {
            let bytes = [
                m.decoder_layers,
                2,
                span,
                m.decoder_head_dim,
                heads,
                input.sequences().get() as usize,
                self.element_bytes,
            ]
            .into_iter()
            .try_fold(1u64, |v, n| v.checked_mul(n as u64))
            .ok_or(TopologyError::ArithmeticOverflow {
                operation: "Cohere v2 KV arena size",
            })?;
            StateDemand::new(
                id,
                kind,
                span,
                limit,
                StateBytes {
                    host: 0,
                    resident: bytes,
                },
                PositionBoundProof::Exact,
            )
        };
        Ok(vec![
            demand(
                IDS.self_attention,
                StateKind::SelfAttentionKv,
                MAX_POSITIONS,
                MAX_POSITIONS,
                m.decoder_kv_heads,
            )?,
            demand(
                IDS.cross_attention,
                StateKind::CrossAttentionKv,
                frames,
                self.max_frames,
                m.decoder_heads,
            )?,
        ])
    }
}

pub(super) fn plan(
    input: &GgmlAsrDecoderStatePlanningInput<'_>,
) -> Result<DecoderStatePlan, GgmlAsrDecoderStatePlanningError> {
    let m = parse_cohere_v2_execution_metadata(input.preflight.metadata()).map_err(|e| {
        GgmlAsrDecoderStatePlanningError::MetadataUnavailable {
            family: FAMILY,
            reason: e.to_string(),
        }
    })?;
    let error = |source| GgmlAsrDecoderStatePlanningError::Topology {
        family: FAMILY,
        source,
    };
    let max_frames = encoder_frame_count(
        m.n_fft,
        m.hop_length,
        m.sample_rate_hz,
        input.envelope.max_samples(),
        input.envelope.sample_rate_hz().get(),
    )
    .map_err(error)?;
    DecoderStatePlan::build(
        &CacheShape::new(m, max_frames, input.backend, input.request_options),
        input.invocation,
        input.envelope,
    )
    .map_err(error)
}
