use super::{
    graph,
    prepared_runtime::PreparedRuntime,
    weight_owner::{CohereV2WeightOwner, CohereV2WeightOwnerPool},
};
use crate::api::backend::{Segment, Transcription};
use crate::ggml_runtime::{GgmlCpuGraphRunner, GgmlLoadedWeightContext};
use crate::models::cohere::frontend;
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
};
use crate::models::ggml_asr_executor::*;
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ, build_seq2seq_streaming_session,
};
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::prepared_runtime_cache::{PreparedRuntimeCache, PreparedRuntimeQuoteContext};
use crate::models::seq2seq_greedy_decode::*;
use crate::{GgmlFamilyAdapterDescriptor, NativeAsrSession};

pub(crate) const EXECUTOR_ID: &str = "cohere-transcribe-v2.ggml.executor.v1";
pub(crate) const ADAPTER_ID: &str = "cohere-transcribe-v2.ggml.v1";

#[derive(Clone, Default)]
pub(crate) struct CohereV2Executor {
    prepared: PreparedRuntimeCache<PreparedRuntime>,
    weight_owners: CohereV2WeightOwnerPool,
}

struct Decoder<'a> {
    runner: &'a mut GgmlCpuGraphRunner,
    weights: &'a GgmlLoadedWeightContext,
    cache: graph::AttentionCache,
    evidence: Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>,
}

impl Seq2SeqGreedyDecodeStepExecutor for Decoder<'_> {
    fn needs_token_probabilities(&self) -> bool {
        false
    }

    fn take_compute_evidence(&mut self) -> Option<crate::ggml_runtime::GgmlSelectionEvidenceRef> {
        self.evidence.take()
    }

    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let new_ids = input
            .generated_tokens
            .last()
            .map_or(input.initial_prompt_tokens, std::slice::from_ref);
        let tokens = new_ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
        let (logits, evidence) = graph::decode(self.runner, self.weights, &mut self.cache, &tokens)
            .map_err(|e| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: e.to_string(),
            })?;
        self.evidence = evidence;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits,
            greedy_token_hint: None,
        })
    }
}

fn verbatim_decode_config(
    language: Option<&str>,
    supported: &[&str],
    token_id: impl Fn(&str) -> Option<u32>,
) -> Result<BuiltinSeq2SeqDecodePolicyConfigInput, String> {
    let language_slot = language.unwrap_or("unklang");
    if language.is_some_and(|code| !supported.contains(&code)) {
        return Err(format!(
            "unsupported Cohere v2 transcription language '{language_slot}'"
        ));
    }
    let lookup = |s: &str| {
        token_id(s)
            .filter(|&id| id < 16384)
            .ok_or_else(|| format!("missing or out-of-range Cohere v2 prompt token '{s}'"))
    };
    let prompt = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|verbatim|>",
        &format!("<|{language_slot}|>"),
    ]
    .map(lookup)
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    Ok(BuiltinSeq2SeqDecodePolicyConfigInput {
        eot_token_id: lookup("<|endoftext|>")?,
        vocab_size: 16384,
        max_generated_tokens: graph::MAX_POSITIONS - prompt.len(),
        initial_prompt_tokens: prompt,
    })
}

fn transcribe(
    cache: &PreparedRuntimeCache<PreparedRuntime>,
    weight_owners: &CohereV2WeightOwnerPool,
    req: &GgmlAsrExecutionViewRequest<'_>,
) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
    let fail = |reason: String| {
        GgmlAsrExecutionError::executor_failed(EXECUTOR_ID, req.selected_family.adapter_id, reason)
    };
    let preflight = req.runtime_source_preflight();
    let lane: ExecutionLaneKey = current_execution_lane_key(req.resolved_runtime.backend());
    if !req
        .selected_family
        .execution_capabilities
        .supports(lane.provider(), lane.placement())
    {
        return Err(fail(format!(
            "unsupported Cohere v2 execution lane: {:?} {:?}",
            lane.provider(),
            lane.placement()
        )));
    }
    let prepared = cache.get_or_try_insert_with(
        preflight.runtime_source(),
        PreparedRuntimeQuoteContext {
            model_architecture: req.selected_family.model_architecture,
            metadata: preflight.metadata(),
            tensor_index: preflight.tensor_index(),
            backend: lane.backend(),
        },
        || PreparedRuntime::load(preflight).map_err(&fail),
        || fail("Cohere v2 prepared runtime cache unavailable".into()),
        |error| fail(error.to_string()),
    )?;
    let metadata = &prepared.metadata;
    let tokenizer = &prepared.tokenizer;
    let mel = frontend::cohere_transcribe_features_from_prepared_audio(
        &req.prepared_audio,
        &prepared.frontend,
    )
    .map_err(|e| fail(e.to_string()))?;
    let language = req
        .request_options
        .language
        .as_deref()
        .filter(|l| !l.eq_ignore_ascii_case("auto"))
        .map(str::to_lowercase);
    let supported = crate::arch::OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(req.selected_family.model_architecture)
        .ok_or_else(|| fail("missing Cohere v2 descriptor".to_owned()))?
        .identity
        .recognized_languages;
    let conf = verbatim_decode_config(language.as_deref(), supported, |piece| {
        tokenizer.token_id_by_content(piece)
    })
    .map_err(&fail)?;
    let state = crate::models::seq2seq_decoder_state::Seq2SeqDecoderState::from_request_state(
        &req.decoder_state,
        super::capacity::IDS,
    )
    .map_err(|e| fail(e.to_string()))?;
    let phrase_bias = req.request_options.phrase_bias.clone();
    let owner = weight_owners.checkout(preflight, lane)?;
    let metadata = *metadata;
    let decode_policy_id = req.selected_family.decode_policy_id;
    let adapter_id = req.selected_family.adapter_id;
    let control = std::sync::Arc::clone(&req.execution_context.control);
    let decode_work_progress = req
        .execution_context
        .decode_work_progress_observer()
        .cloned();
    let unstable_decode_text = req
        .execution_context
        .unstable_decode_text_observer()
        .cloned();
    let audio_duration_seconds =
        req.prepared_audio.samples_f32.len() as f32 / metadata.sample_rate_hz as f32;

    // The actor is intentionally handed only this utterance's values. It owns
    // the runner and loaded weights, while every graph, KV cache, decoder and
    // evidence reference below is constructed and dropped for this call.
    owner
        .call_mut_fallible(move |owner| {
            transcribe_with_weight_owner(
                owner,
                mel,
                metadata,
                &prepared.tokenizer,
                conf,
                phrase_bias.as_ref(),
                state,
                decode_policy_id,
                adapter_id,
                language,
                audio_duration_seconds,
                control,
                decode_work_progress,
                unstable_decode_text,
            )
        })
        .map_err(|error| fail(error.to_string()))?
}

#[allow(clippy::too_many_arguments)]
fn transcribe_with_weight_owner(
    owner: &mut CohereV2WeightOwner,
    mel: frontend::CohereTranscribeMelFeatures,
    metadata: super::runtime_contract::CohereV2ExecutionMetadata,
    tokenizer: &crate::models::cohere::tokenizer::CohereTranscribeTokenizer,
    conf: BuiltinSeq2SeqDecodePolicyConfigInput,
    phrase_bias: Option<&crate::PhraseBiasConfig>,
    state: crate::models::seq2seq_decoder_state::Seq2SeqDecoderState,
    decode_policy_id: &'static str,
    adapter_id: &'static str,
    language: Option<String>,
    audio_duration_seconds: f32,
    control: std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<crate::api::backend::UnstableDecodeTextObserver>,
) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
    let fail =
        |reason: String| GgmlAsrExecutionError::executor_failed(EXECUTOR_ID, adapter_id, reason);
    let graph_error =
        |error| GgmlAsrExecutionError::from_ggml_cpu_graph_error(EXECUTOR_ID, adapter_id, error);
    let CohereV2WeightOwner { runner, weights } = owner;
    weights.record_receipt_reuse();
    let encoded = graph::encode(
        runner,
        weights,
        &mel.data,
        mel.n_frames,
        metadata.encoder_d_model,
        metadata.encoder_layers,
        metadata.fused_projections,
    )
    .map_err(graph_error)?;
    if state.cross_attention.logical_positions != encoded.len() / metadata.decoder_d_model
        || state.self_attention.resident_positions != graph::MAX_POSITIONS
    {
        return Err(fail(
            "Cohere v2 decoded state and planned frame counts disagree".into(),
        ));
    }
    let cache = graph::AttentionCache::prepare(
        runner,
        weights,
        &encoded,
        metadata.decoder_layers,
        state.cross_attention.resident_positions,
        metadata.fused_projections,
        metadata.fused_decoder_attention,
    )
    .map_err(graph_error)?;
    let mut decoder = Decoder {
        runner,
        weights,
        cache,
        evidence: None,
    };
    let result = run_builtin_seq2seq_decode_policy(
        decode_policy_id,
        &conf,
        tokenizer,
        phrase_bias,
        &mut decoder,
        &|ids| {
            tokenizer.decode_text_token_ids(ids).map_err(|e| {
                Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                    reason: e.to_string(),
                }
            })
        },
        |e| e,
        |e| e,
        |e| Seq2SeqGreedyDecodeError::DecoderStepFailed {
            reason: e.to_string(),
        },
        &control,
        decode_work_progress.as_ref(),
        unstable_decode_text.as_ref(),
    )
    .map_err(|e| fail(e.to_string()))?;
    let text = result.text.trim().to_owned();
    let segments = if text.is_empty() {
        Vec::new()
    } else {
        vec![Segment {
            start: 0.0,
            end: audio_duration_seconds,
            text: text.clone(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: Vec::new(),
        }]
    };
    Ok(GgmlAsrExecutionResult {
        transcription: Transcription {
            text,
            language,
            segments,
            ..Transcription::default()
        },
        carry_context: None,
        decode_truncation: result.stop_reason.into_decode_truncation(None),
    })
}

impl GgmlAsrViewExecutor for CohereV2Executor {
    fn executor_id(&self) -> &'static str {
        EXECUTOR_ID
    }
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.prepared.evict_content_id(pack_content_id);
        self.weight_owners.evict_content_id(pack_content_id);
    }
    fn unload_idle_state(&self) {
        self.prepared.clear();
        self.weight_owners.clear();
    }
    fn supports_phrase_bias(&self) -> bool {
        true
    }
    fn decoder_state_contract(
        &self,
        _family: &GgmlFamilyAdapterDescriptor,
    ) -> Result<GgmlAsrDecoderStateContract, GgmlAsrExecutionError> {
        Ok(GgmlAsrDecoderStateContract::planned(
            super::capacity::plan,
            super::capacity::STREAMS,
        ))
    }
    fn execute_view(
        &self,
        req: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        transcribe(&self.prepared, &self.weight_owners, req)
    }
}

impl GgmlAsrStreamingExecutor for CohereV2Executor {
    fn executor_id(&self) -> &'static str {
        EXECUTOR_ID
    }
    fn unload_idle_state(&self) {
        self.prepared.clear();
        self.weight_owners.clear();
    }
    fn start_streaming_session(
        &self,
        req: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            EXECUTOR_ID,
            ADAPTER_ID,
            "cohere-transcribe-v2",
            req,
            STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ,
            GgmlAsrViewExecutor::execute_view,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // IDs from the two official checkpoints' verbatim decoder prompts.
    fn official_token(piece: &str) -> Option<u32> {
        Some(match piece {
            "▁" => 13764,
            "<|startofcontext|>" => 7,
            "<|startoftranscript|>" => 4,
            "<|pnc|>" => 5,
            "<|verbatim|>" => 221,
            "<|unklang|>" => 21,
            "<|zh|>" => 50,
            "<|en|>" => 62,
            "<|endoftext|>" => 3,
            _ => return None,
        })
    }

    #[test]
    fn official_prompts_use_v2_order_and_auto_language_slot() {
        for (language, last) in [(None, 21), (Some("en"), 62), (Some("zh"), 50)] {
            let config = verbatim_decode_config(language, &["en", "zh"], official_token).unwrap();
            assert_eq!(config.initial_prompt_tokens, [13764, 7, 4, 5, 221, last]);
            assert_eq!(config.eot_token_id, 3);
        }
        assert!(verbatim_decode_config(Some("unklang"), &["en", "zh"], official_token).is_err());
        assert!(
            verbatim_decode_config(None, &["en", "zh"], |piece| if piece == "<|verbatim|>" {
                None
            } else {
                official_token(piece)
            })
            .is_err()
        );
    }
}
