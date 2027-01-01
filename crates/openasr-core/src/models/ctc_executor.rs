//! Common ownership and stage dispatch for snapshot CTC families.

use std::sync::Arc;

use crate::RequestExecutionContext;
use crate::ggml_runtime::GgmlCpuGraphConfig;
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::model_executor::{ModelExecutor, ModelStages, ViewCpu};
use crate::models::native_execution_services::session::{
    LoadedModel, SessionPoolLimits, SessionRequest,
};
use crate::models::prepared_runtime_cache::HostNeutralPreparedRuntime;

pub(crate) trait CtcStages: ModelStages + Copy {
    type Features: Send + 'static;
    type Encoded: Send + 'static;
    type Output: Send + 'static;

    fn from_view(request: &GgmlAsrExecutionViewRequest<'_>) -> Result<Self, Self::Error>;
    fn graph_configs(self) -> [GgmlCpuGraphConfig; 2];
    fn frontend(
        self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<Self::Features, Self::Error>;
    fn encode(
        self,
        encoder: &mut Self::Encoder,
        model: &Self::ModelData,
        features: Self::Features,
        context: &RequestExecutionContext,
    ) -> Result<Self::Encoded, Self::Error>;
    fn decode(
        self,
        decoder: &mut Self::Decoder,
        model: &Self::ModelData,
        encoded: Self::Encoded,
        context: &RequestExecutionContext,
    ) -> Result<Self::Output, Self::Error>;
}

pub(crate) fn new_ctc_executor<S: CtcStages>(
    name: &'static str,
    max_sessions: usize,
) -> Arc<ModelExecutor<S>>
where
    LoadedModel<S::ModelData>: HostNeutralPreparedRuntime,
{
    let budget = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
    Arc::new(ModelExecutor::new(
        name,
        SessionPoolLimits::new(4, budget, max_sessions),
    ))
}

pub(crate) fn execute_ctc_view<S: CtcStages>(
    executor: &ModelExecutor<S>,
    request: &GgmlAsrExecutionViewRequest<'_>,
    streaming: bool,
) -> Result<S::Output, S::Error>
where
    LoadedModel<S::ModelData>: HostNeutralPreparedRuntime,
{
    let stages = S::from_view(request)?;
    let [encoder, decoder] = stages.graph_configs();
    let resolved = request.resolved_runtime;
    let cpu = if streaming {
        ViewCpu::Live(SessionRequest::cpu_live_stages(
            resolved.backend(),
            encoder,
            decoder,
            resolved.reuse_mode(),
        ))
    } else {
        ViewCpu::File([encoder, decoder])
    };
    let encode_context = Arc::clone(&request.execution_context);
    let decode_context = Arc::clone(&request.execution_context);
    executor.execute(
        request,
        stages,
        cpu,
        false,
        || stages.frontend(request),
        move |encoder, model, features| stages.encode(encoder, model, features, &encode_context),
        move |decoder, model, encoded| stages.decode(decoder, model, encoded, &decode_context),
    )
}
