#[cfg(test)]
mod tests;

use super::*;
use crate::ggml_runtime::GgmlCpuGraphConfig;
use crate::models::sealed_cpu_session::{CpuSession, CpuSessionLabels, SealedCpuCache};

pub(super) struct Labels;

impl CpuSessionLabels for Labels {
    const ARCHITECTURE: &'static str = crate::arch::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID;
    const MODEL: &'static str = "nemotron-streaming-model";
    const RESIDENCY: &'static str = "nemotron_streaming_residency";
    const OWNER: &'static str = "openasr-nemotron-streaming-cpu";
}

pub(super) type CpuCache = SealedCpuCache<Labels, Runtime>;

pub(super) fn checkout(
    cache: &CpuCache,
    request: &GgmlAsrExecutionViewRequest<'_>,
) -> Result<Option<CpuSession<Labels, Runtime>>, String> {
    cache.with_checkout_model(request, |ticket, model| {
        let backend = request.resolved_runtime.backend();
        let config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend);
        cache.checkout_session(
            request,
            ticket,
            &model,
            config,
            || Runtime::memory_quote(model.preflight()),
            move |proof| {
                let runtime = Runtime::new(proof, backend, None)?;
                let retained = runtime.retained_system_memory_bytes()?;
                Ok((runtime, retained))
            },
        )
    })
}
