use super::runtime_contract::{CohereV2ExecutionMetadata, parse_cohere_v2_execution_metadata};
use crate::ggml_runtime::{GgufRuntimeSourcePreflight, build_runtime_tensor_reader_from_preflight};
use crate::models::cohere::{
    frontend::{CohereTranscribeFrontendPlan, load_frontend_plan},
    tokenizer::CohereTranscribeTokenizer,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryCapacity, SystemMemoryOwnerError,
};

/// Only host-side state belongs in the content-keyed prepared cache. The graph
/// runner loads model weights through the shared physical-lane weight owner.
#[derive(Debug, Clone)]
pub(super) struct PreparedRuntime {
    pub(super) metadata: CohereV2ExecutionMetadata,
    pub(super) frontend: CohereTranscribeFrontendPlan,
    pub(super) tokenizer: CohereTranscribeTokenizer,
}

impl PreparedRuntime {
    pub(super) fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let metadata =
            parse_cohere_v2_execution_metadata(preflight.metadata()).map_err(|e| e.to_string())?;
        let reader =
            build_runtime_tensor_reader_from_preflight(preflight).map_err(|e| e.to_string())?;
        let frontend = load_frontend_plan(
            &reader,
            metadata.n_fft,
            metadata.hop_length,
            metadata.win_length,
            metadata.sample_rate_hz,
            metadata.n_mels,
        )
        .map_err(|e| e.to_string())?;
        let tokenizer = CohereTranscribeTokenizer::from_gguf_metadata(preflight.metadata())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            metadata,
            frontend,
            tokenizer,
        })
    }
}

impl SystemMemoryMaterialization for PreparedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add(
            self.frontend.retained_system_memory_bytes()?,
            "Cohere v2 frontend",
        )?;
        bytes.add(
            self.tokenizer.retained_system_memory_bytes()?,
            "Cohere v2 tokenizer",
        )?;
        Ok(bytes.finish())
    }
}

impl HostNeutralPreparedRuntime for PreparedRuntime {
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(content_id);
        quote.add_tokenizer_metadata(context.metadata, true)?;
        quote.add_tensor_f32(context.tensor_index, "fe.mel_fb")?;
        quote.add_tensor_f32(context.tensor_index, "fe.window")?;
        quote.finish()
    }
}
