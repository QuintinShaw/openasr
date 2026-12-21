//! One request owns the Sortformer history. The shared actor owns model state
//! only, so a candidate retry can replay the exact same chunk and history.
use std::sync::Arc;

use crate::{
    NativeExecutionServices, PcmSlice,
    api::backend::BackendError,
    device::{
        execution_policy::{ExecutionCandidate, ExecutionIntent},
        execution_route::ExecutionProvider,
    },
    ggml_runtime::GgufRuntimeSourcePreflight,
    models::{
        admitted_pinned_runtime_actor_pool::{PinnedRuntimeActor, PinnedRuntimeActorError},
        native_execution_services::{CandidateActivationQuoteSource, current_runtime_receipts},
        policy_resolved_aux_runtime::{
            AuxiliaryPinnedRuntimeCacheKey, PolicyResolvedAuxRuntime,
            resolve_auxiliary_execution_plan, resolved_runtime_for_auxiliary_candidate,
        },
        system_memory_owner::{
            SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
            SystemMemoryAllocationTransactionError, SystemMemoryOwner,
        },
    },
};

use super::{pack, runtime::Runtime};

const REPRESENTATION: &str = "nemotron-3-diarization.ggml.v1";
// FFT plan, filter banks and silence state. The GGML runner accounts separately
// for loaded weights and graph buffers on the candidate's actual device.
const HOST_STATE: u64 = 1 << 20;
const HOST_SCRATCH: u64 = 4 << 20;

type Actor = PinnedRuntimeActor<Runtime>;
type ChunkOutput = (Vec<f32>, Vec<f32>, Vec<f32>);

// Choose once for the session. Replay on a different candidate must
// never reinterpret history compressed with another window. CUDA and HIP need
// the full history to keep speaker attribution stable after long pauses.
fn compact_history(providers: impl Iterator<Item = ExecutionProvider>) -> bool {
    let mut providers = providers.peekable();
    providers.peek().is_some()
        && providers
            .all(|provider| matches!(provider, ExecutionProvider::Cpu | ExecutionProvider::Metal))
}

pub(super) struct Policy {
    pub(super) compact_streaming_history: bool,
    runtime: PolicyResolvedAuxRuntime<Actor, String>,
    _scratch: SystemMemoryOwner<()>,
}

fn failure(error: impl std::fmt::Display) -> BackendError {
    // GGML may abort mid-chunk. Preserve the typed cancellation signal after
    // the failed actor has been retired, before the next timeline checkpoint.
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return BackendError::TranscriptionCanceled;
    }
    BackendError::ExternalDiarizationFailed {
        reason: format!("Nemotron speaker separation: {error}"),
    }
}

pub(super) fn load(
    services: Arc<NativeExecutionServices>,
    intent: ExecutionIntent,
) -> Result<Policy, BackendError> {
    let (preflight, content_id) = pack::prepare().map_err(failure)?;
    let plan = resolve_auxiliary_execution_plan(&services, pack::ARCH, &intent).map_err(failure)?;
    let compact_streaming_history =
        compact_history(plan.candidates().iter().map(|c| c.device.route.provider));
    let peak = preflight
        .runtime_source
        .immutable_snapshot_construction_peak_bytes(HOST_STATE)
        .map_err(failure)?;
    let quote = SystemMemoryAllocationQuote::new(
        format!("aux.{}.{content_id}.host-state", pack::ARCH),
        peak,
        HOST_STATE,
    )
    .map_err(failure)?;
    let activation = CandidateActivationQuoteSource::Declared(quote.clone());
    let pool = Arc::clone(&services);
    let builder = Arc::new(move |candidate: &ExecutionCandidate| {
        load_actor(&pool, &preflight, &content_id, candidate, quote.clone())
    });
    let scratch = SystemMemoryOwner::try_reserve_invocation(
        "nemotron-3-diarization.chunk-scratch",
        HOST_SCRATCH,
    )
    .map_err(failure)?;
    let runtime = PolicyResolvedAuxRuntime::try_new(
        services,
        plan,
        "nemotron-3-diarization-stage-v1",
        builder,
        activation,
    )
    .map_err(failure)?;
    Ok(Policy {
        compact_streaming_history,
        runtime,
        _scratch: scratch,
    })
}

impl Policy {
    pub(super) fn infer(
        &mut self,
        pcm: PcmSlice,
        start: usize,
        frames: usize,
        history: Vec<f32>,
        thread_limit: Option<u16>,
    ) -> Result<ChunkOutput, BackendError> {
        // The actor closure must own its inputs. Arc shares the same immutable
        // history through candidate retries without copying its tensor.
        let history = Arc::new(history);
        self.runtime
            .invoke_replay_safe_with_refresh(|actor, refresh| {
                run_chunk(actor, refresh, |actor| {
                    let pcm = pcm.clone();
                    let history = Arc::clone(&history);
                    actor.call_mut_fallible(move |runtime| {
                        runtime.infer(pcm.as_slice(), start, frames, &history, thread_limit)
                    })
                })
            })
            .map_err(failure)
    }
}

fn load_actor(
    services: &NativeExecutionServices,
    preflight: &GgufRuntimeSourcePreflight,
    content_id: &str,
    candidate: &ExecutionCandidate,
    quote: SystemMemoryAllocationQuote,
) -> Result<Actor, String> {
    let backend = resolved_runtime_for_auxiliary_candidate(candidate).backend();
    let key = AuxiliaryPinnedRuntimeCacheKey::for_current_lane::<Runtime>(
        pack::ARCH,
        content_id,
        REPRESENTATION,
        backend,
    );
    let descriptor = current_runtime_receipts().and_then(|collector| {
        let lane = collector.lane_projection(
            candidate.device.route.provider,
            &candidate.device.route.stable_id,
            candidate.placement,
            backend,
        )?;
        collector.owner_descriptor(
            "nemotron-3-diarization.actor-runtime",
            Some(content_id),
            Some(REPRESENTATION),
            Some(lane),
        )
    });
    let preflight = preflight.clone();
    let content_id = content_id.to_owned();
    services
        .nemotron_segmenter_actors()
        .get_or_try_insert_with_owner_receipt(
            key,
            descriptor,
            || Ok((quote.retained_bytes, quote)),
            move |quote| {
                let peak = quote.peak_bytes;
                // Construct the immutable source only after admission. A file
                // replacement between prepare and construction cannot change lanes.
                SystemMemoryOwner::try_allocate_transaction(quote, || {
                    let snapshot = pack::snapshot(&preflight, &content_id)?;
                    let runtime = Runtime::new(&snapshot, backend)?;
                    Ok(SystemMemoryAllocationOutcome::new(
                        runtime, peak, HOST_STATE,
                    ))
                })
                .map_err(|error| match error {
                    SystemMemoryAllocationTransactionError::Allocation(error) => error,
                    SystemMemoryAllocationTransactionError::Capacity(error) => error.to_string(),
                })
            },
            |e| e.to_string(),
        )
}

// Another request may have retired the shared worker on cancellation.
// Retry only a lost handle, never a model error or our own cancellation.
// No speaker state is committed until this chunk returns successfully.
fn run_chunk<R, T>(
    actor: &mut PinnedRuntimeActor<R>,
    refresh: &dyn Fn() -> Result<PinnedRuntimeActor<R>, String>,
    call: impl Fn(&PinnedRuntimeActor<R>) -> Result<Result<T, String>, PinnedRuntimeActorError>,
) -> Result<T, String> {
    match call(actor) {
        Err(PinnedRuntimeActorError::WorkerTerminated)
            if !crate::ggml_runtime::thread_job_cancel_requested() =>
        {
            *actor = refresh()?;
            call(actor).map_err(|e| e.to_string())?
        }
        result => result.map_err(|e| e.to_string())?,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::admitted_pinned_runtime_actor_pool::{
        AdmittedPinnedRuntimeActorPool, AdmittedPinnedRuntimeActorPoolLimits,
    };

    #[test]
    fn history_geometry_is_safe_for_all_replay_candidates() {
        use ExecutionProvider::*;
        assert!(compact_history([Cpu].into_iter()));
        assert!(compact_history([Metal, Cpu].into_iter()));
        assert!(!compact_history([Cuda, Cpu].into_iter()));
        assert!(!compact_history([Hip, Cpu].into_iter()));
        assert!(!compact_history([Cpu, Cuda].into_iter()));
        assert!(!compact_history([Unknown].into_iter()));
    }

    #[test]
    fn cancelled_peer_does_not_end_the_surviving_speaker_session() {
        let pool = AdmittedPinnedRuntimeActorPool::new(
            "speaker-cancel-test",
            AdmittedPinnedRuntimeActorPoolLimits::new(1, 64),
        );
        let acquire = || {
            pool.get_or_try_insert_with(
                "weights",
                || Ok::<_, String>((16, ())),
                |()| {
                    Ok(SystemMemoryOwner::with_committed_requested_bytes_for_test(
                        0u32, 16,
                    ))
                },
                |e| e.to_string(),
            )
        };
        let a = acquire().unwrap();
        let mut b = acquire().unwrap();
        assert_eq!(
            a.call_mut_fallible(|_| Err::<(), _>("cancelled")).unwrap(),
            Err("cancelled")
        );
        let increment = |actor: &PinnedRuntimeActor<u32>| {
            actor.call_mut_fallible(|n| {
                *n += 1;
                Ok(*n)
            })
        };
        assert_eq!(run_chunk(&mut b, &acquire, increment).unwrap(), 1);
        assert_eq!(
            run_chunk(&mut b, &|| panic!("unexpected rebuild"), increment).unwrap(),
            2
        );
    }
}
