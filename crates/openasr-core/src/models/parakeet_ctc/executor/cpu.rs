#[cfg(test)]
mod tests;

use super::*;
use crate::models::sealed_cpu_session::{CpuSession, CpuSessionLabels, SealedCpuCache};

pub(super) struct Labels;

impl CpuSessionLabels for Labels {
    const ARCHITECTURE: &'static str = PARAKEET_CTC_GGML_ARCHITECTURE_ID;
    const MODEL: &'static str = "parakeet-ctc-model";
    const RESIDENCY: &'static str = "parakeet_ctc_residency";
    const OWNER: &'static str = "openasr-parakeet-ctc-cpu";
}

pub(super) type CpuCache = SealedCpuCache<Labels, ParakeetCtcPreparedRuntime>;

pub(super) fn checkout(
    cache: &CpuCache,
    request: &GgmlAsrExecutionViewRequest<'_>,
) -> Result<Option<CpuSession<Labels, ParakeetCtcPreparedRuntime>>, String> {
    cache.with_checkout_model(request, |ticket, model| {
        let backend = request.resolved_runtime.backend();
        let proof = model.preflight();
        let config = super::super::graph_config::parakeet_ctc_encoder_graph_config(backend);
        let metadata =
            parse_parakeet_ctc_execution_metadata(&proof.metadata).map_err(|e| e.to_string())?;
        let (quote, plan) = parakeet_ctc_runtime_system_memory_quote(
            &proof.metadata,
            &proof.tensor_index,
            metadata,
            proof.runtime_source.content_id(),
        )
        .map_err(|e| e.to_string())?;
        let peak = quote.peak_bytes;
        cache.checkout_session(
            request,
            ticket,
            &model,
            config,
            || Ok(quote),
            move |proof| {
                let reader =
                    build_runtime_tensor_reader_from_preflight(proof).map_err(|e| e.to_string())?;
                let (runtime, actual, retained) =
                    build_runtime(proof, &reader, metadata, backend, plan)?;
                if actual > peak {
                    return Err(SystemMemoryOwnerError::capacity_failure(
                        "parakeet_ctc_cpu",
                        "measured build exceeded reservation",
                    )
                    .to_string());
                }
                Ok((runtime, retained))
            },
        )
    })
}
