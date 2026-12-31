use std::sync::Arc;
use thiserror::Error;

use super::audio_encoder::{
    Qwen3AsrAudioEncoderWeights, load_qwen3_audio_encoder_weights_from_reader,
};
use super::frontend::{Qwen3AsrMelFrontendPlan, load_qwen3_mel_frontend_plan_from_reader};
use super::runtime_contract::{Qwen3AsrExecutionMetadata, validate_qwen3_runtime_preflight};
use super::tokenizer::Qwen3AsrTokenizer;
use crate::QWEN3_ASR_GGML_ARCHITECTURE_ID;
use crate::ggml_runtime::GgufRuntimeSourcePreflight;
use crate::models::mapped_token_embedding::MappedTokenEmbeddingTable;
use crate::models::model_executor::SourceBinding;
use crate::models::native_execution_services::session::LoadedModel;
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::models::tokenizer_component_registry::materialize_builtin_tokenizer_for_architecture;
use crate::nn::causal_lm::{
    DEFAULT_RMS_NORM_EPSILON, LlmLogitsHead, QwenDecoderTail, QwenDecoderTailLoadError,
    QwenWholeDecoderPlan, load_qwen_decoder_tail_from_contract,
};

pub(crate) type Qwen3AsrPreparedRuntime = LoadedModel<Qwen3AsrWeights>;

#[derive(Debug, Clone)]
pub(crate) struct Qwen3AsrWeights {
    pub metadata: Qwen3AsrExecutionMetadata,
    pub tokenizer: Option<Qwen3AsrTokenizer>,
    pub mel_frontend_plan: Qwen3AsrMelFrontendPlan,
    pub audio_encoder_weights: Qwen3AsrAudioEncoderWeights,
    pub token_embedding_table: Arc<MappedTokenEmbeddingTable>,
    pub logits_head: Arc<LlmLogitsHead>,
    pub decoder_plan: Arc<QwenWholeDecoderPlan>,
    _source_binding: SourceBinding,
}

impl HostNeutralPreparedRuntime for Qwen3AsrPreparedRuntime {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        pack_content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let execution = super::runtime_contract::parse_qwen3_execution_metadata(context.metadata)
            .map_err(|error| {
            SystemMemoryOwnerError::capacity_failure("prepared_runtime_quote", error.to_string())
        })?;
        let mut quote = crate::models::prepared_runtime_cache::PreparedRuntimeQuoteBuilder::new::<
            Self,
        >(pack_content_id);
        quote.add_owned_bytes(
            Self::binding_bytes(context.metadata, context.tensor_index, pack_content_id).map_err(
                |reason| SystemMemoryOwnerError::capacity_failure("qwen binding", reason),
            )?,
            "qwen model binding",
        )?;
        quote.add_tokenizer_metadata(context.metadata, true)?;
        let decoder_contract =
            super::runtime_contract::qwen3_asr_decoder_contract(context.tensor_index, execution)
                .map_err(|error| {
                    SystemMemoryOwnerError::capacity_failure(
                        "prepared_runtime_quote",
                        error.to_string(),
                    )
                })?;
        let decoder_tensor_names = decoder_contract
            .runtime_tensor_descriptors()
            .map_err(|reason| {
                SystemMemoryOwnerError::capacity_failure("prepared_runtime_quote", reason)
            })?
            .into_iter()
            .map(|descriptor| descriptor.tensor_name)
            .collect::<std::collections::HashSet<_>>();
        let tail = decoder_contract.tail();
        for tensor in context.tensor_index.tensors() {
            if tensor.name == tail.token_embd || tail.output_weight == Some(tensor.name.as_str()) {
                continue;
            }
            if decoder_tensor_names.contains(&tensor.name) {
                quote.add_tensor_metadata(context.tensor_index, &tensor.name)?;
                continue;
            }
            quote.add_tensor_f32_or_raw_upper_bound(context.tensor_index, &tensor.name)?;
            quote.add_tensor_metadata(context.tensor_index, &tensor.name)?;
        }
        crate::nn::causal_lm::add_qwen_decoder_prepared_runtime_quote(
            &mut quote,
            context,
            &decoder_contract,
        )?;
        quote.finish()
    }
}

impl SystemMemoryMaterialization for Qwen3AsrPreparedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add(
            Self::binding_bytes(
                self.preflight.metadata(),
                self.preflight.tensor_index(),
                self.preflight.runtime_source().content_id(),
            )?,
            "qwen model binding",
        )?;
        bytes.add(
            self.mel_frontend_plan.retained_system_memory_bytes()?,
            "qwen prepared frontend",
        )?;
        if let Some(tokenizer) = &self.tokenizer {
            bytes.add(
                tokenizer.retained_system_memory_bytes()?,
                "qwen prepared tokenizer",
            )?;
        }
        bytes.add(
            self.audio_encoder_weights.retained_system_memory_bytes()?,
            "qwen prepared audio weights",
        )?;
        bytes.add(
            self.token_embedding_table.retained_system_memory_bytes()?,
            "qwen prepared token embedding",
        )?;
        bytes.add(
            self.logits_head.retained_system_memory_bytes()?,
            "qwen prepared logits",
        )?;
        bytes.add(
            self.decoder_plan.retained_system_memory_bytes()?,
            "qwen prepared decoder plan",
        )?;
        Ok(bytes.finish())
    }
}

#[derive(Debug, Error)]
pub(crate) enum Qwen3AsrPreparedRuntimeError {
    #[error("qwen3-asr runtime contract check failed: {reason}")]
    RuntimeContractViolation { reason: String },
    #[error("qwen3-asr model mapping admission failed: {reason}")]
    MappingAdmissionFailed { reason: String },
    #[error("qwen3-asr runtime metadata read failed: {reason}")]
    RuntimeMetadataReadFailed { reason: String },
    #[error("qwen3-asr mel frontend failed: {reason}")]
    MelFrontendFailed { reason: String },
    #[error("qwen3-asr audio encoder failed: {reason}")]
    AudioEncoderFailed { reason: String },
    #[error("qwen3-asr token embedding prefill failed: {reason}")]
    TokenEmbeddingPrefillFailed { reason: String },
    #[error("qwen3-asr llm logits head failed: {reason}")]
    LlmLogitsHeadFailed { reason: String },
    #[error("qwen3-asr llm transformer decode step failed: {reason}")]
    LlmTransformerDecodeStepFailed { reason: String },
}

pub(crate) fn build_qwen_prepared_runtime(
    preflight: &GgufRuntimeSourcePreflight,
    backend: crate::ggml_runtime::GgmlCpuGraphBackend,
) -> Result<Qwen3AsrPreparedRuntime, Qwen3AsrPreparedRuntimeError> {
    let (metadata, decoder_contract) =
        validate_qwen3_runtime_preflight(preflight).map_err(|error| {
            Qwen3AsrPreparedRuntimeError::RuntimeContractViolation {
                reason: error.to_string(),
            }
        })?;
    let source_binding = SourceBinding::load(preflight, "qwen model binding")
        .map_err(|reason| Qwen3AsrPreparedRuntimeError::MappingAdmissionFailed { reason })?;
    let tensor_reader = build_runtime_tensor_reader_from_preflight(preflight).map_err(|error| {
        Qwen3AsrPreparedRuntimeError::RuntimeMetadataReadFailed {
            reason: error.to_string(),
        }
    })?;
    let tokenizer = materialize_builtin_tokenizer_for_architecture(
        QWEN3_ASR_GGML_ARCHITECTURE_ID,
        preflight.metadata(),
    )
    .ok()
    .and_then(|tokenizer| tokenizer.into_qwen3_asr());
    let mel_frontend_plan = load_qwen3_mel_frontend_plan_from_reader(&tensor_reader, metadata)
        .map_err(|error| Qwen3AsrPreparedRuntimeError::MelFrontendFailed {
            reason: error.to_string(),
        })?;
    let audio_encoder_weights =
        load_qwen3_audio_encoder_weights_from_reader(&tensor_reader, metadata).map_err(
            |error| Qwen3AsrPreparedRuntimeError::AudioEncoderFailed {
                reason: error.to_string(),
            },
        )?;
    // The first request to load the shared model supplies its resolved backend.
    let QwenDecoderTail {
        logits_head,
        token_embedding: token_embedding_table,
    } = load_qwen_decoder_tail_from_contract(
        &tensor_reader,
        &decoder_contract,
        DEFAULT_RMS_NORM_EPSILON,
        backend,
    )
    .map_err(map_decoder_tail_error)?;
    let decoder_plan = QwenWholeDecoderPlan::for_qwen_family(&tensor_reader, &decoder_contract)
        .map_err(
            |error| Qwen3AsrPreparedRuntimeError::LlmTransformerDecodeStepFailed {
                reason: error.to_string(),
            },
        )?;
    if decoder_plan.layer_count() == 0 {
        return Err(Qwen3AsrPreparedRuntimeError::RuntimeContractViolation {
            reason: "qwen3-asr runtime exposes zero llm layers; at least 1 is required".to_string(),
        });
    }
    Ok(LoadedModel {
        preflight: preflight.clone(),
        weights: Qwen3AsrWeights {
            metadata,
            tokenizer,
            mel_frontend_plan,
            audio_encoder_weights,
            token_embedding_table: Arc::new(token_embedding_table),
            logits_head: Arc::new(logits_head),
            decoder_plan: Arc::new(decoder_plan),
            _source_binding: source_binding,
        },
    })
}

fn map_decoder_tail_error(error: QwenDecoderTailLoadError) -> Qwen3AsrPreparedRuntimeError {
    let reason = error.to_string();
    match error {
        QwenDecoderTailLoadError::TokenEmbedding(_) => {
            Qwen3AsrPreparedRuntimeError::TokenEmbeddingPrefillFailed { reason }
        }
        QwenDecoderTailLoadError::LogitsHead(_) => {
            Qwen3AsrPreparedRuntimeError::LlmLogitsHeadFailed { reason }
        }
        QwenDecoderTailLoadError::Contract { .. } => {
            Qwen3AsrPreparedRuntimeError::RuntimeContractViolation { reason }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qwen_descriptor_selects_the_typed_pack_and_runtime_contracts() {
        use crate::arch::{OpenAsrArchitectureRegistry, OpenAsrPreparedRuntimeStrategy};
        let registry = OpenAsrArchitectureRegistry::with_builtins();
        let descriptor = registry
            .find_by_model_architecture(QWEN3_ASR_GGML_ARCHITECTURE_ID)
            .unwrap();
        assert_eq!(
            descriptor.pack_contract.audio_frontend_id,
            crate::QWEN3_ASR_AUDIO_FRONTEND_ID
        );
        assert_eq!(
            descriptor.pack_contract.runtime_tensor_contract_id,
            crate::arch::QWEN3_ASR_RUNTIME_TENSOR_CONTRACT_ID
        );
        assert_eq!(
            descriptor.pack_contract.tokenizer_id,
            crate::arch::QWEN3_ASR_TOKENIZER_ID
        );
        assert_eq!(
            descriptor.execution_contract.prepared_runtime,
            OpenAsrPreparedRuntimeStrategy::SharedQwen3AsrV1
        );
        assert_eq!(
            descriptor.execution_contract.executor_component_id,
            crate::arch::QWEN3_ASR_EXECUTOR_COMPONENT_ID
        );
        for other in registry.descriptors() {
            if other.identity.model_architecture != QWEN3_ASR_GGML_ARCHITECTURE_ID {
                assert_ne!(
                    other.execution_contract.prepared_runtime,
                    OpenAsrPreparedRuntimeStrategy::SharedQwen3AsrV1
                );
                assert_ne!(
                    other.pack_contract.runtime_tensor_contract_id,
                    descriptor.pack_contract.runtime_tensor_contract_id
                );
            }
        }
    }

    #[test]
    fn qwen_prepared_runtime_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Qwen3AsrPreparedRuntime>();
    }
}
