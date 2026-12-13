//! Join ready slices from a single longform request on the pinned weight owner.
//! The first encoder is the admission window. Never wait to fill a batch.
use super::super::runtime_contract::CohereV2ExecutionMetadata;
use super::{
    ADAPTER_ID, CohereV2WeightOwner, CohereV2WeightOwnerPool, EXECUTOR_ID, SliceAudio, graph,
    graph_error, prepare_decoder,
};
use crate::api::backend::TranscriptionControl;
use crate::models::admitted_pinned_runtime_actor_pool::call_checked_out_actor_mut_fallible_async;
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, NativeExecutionContext, install_native_execution_context,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::seq2seq_greedy_decode::*;
use std::sync::{
    Arc, Mutex, Weak,
    mpsc::{Receiver, SyncSender, sync_channel},
};

#[derive(Clone, Default)]
pub(super) struct PendingSlices(Arc<Mutex<Vec<Weak<Batch>>>>);

struct Batch {
    pack: PackContentKey,
    lane: ExecutionLaneKey,
    control: Arc<TranscriptionControl>,
    context: NativeExecutionContext,
    metadata: CohereV2ExecutionMetadata,
    resident: usize,
    peers: Mutex<Option<Vec<Slice>>>,
}

struct Slice {
    audio: SliceAudio,
    context: NativeExecutionContext,
    port: Port,
}

struct Port {
    input: Receiver<Vec<i32>>,
    output: SyncSender<Vec<f32>>,
}

struct LocalDecoder {
    input: SyncSender<Vec<i32>>,
    output: Receiver<Vec<f32>>,
}

fn fail(message: impl ToString) -> GgmlAsrExecutionError {
    GgmlAsrExecutionError::executor_failed(EXECUTOR_ID, ADAPTER_ID, message.to_string())
}

impl Seq2SeqGreedyDecodeStepExecutor for LocalDecoder {
    fn needs_token_probabilities(&self) -> bool {
        false
    }

    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let tokens = input
            .generated_tokens
            .last()
            .map_or(input.initial_prompt_tokens, std::slice::from_ref);
        let lost = || Seq2SeqGreedyDecodeError::DecoderStepFailed {
            reason: "Cohere v2 shared decoder stopped".into(),
        };
        self.input
            .send(tokens.iter().map(|&t| t as i32).collect())
            .map_err(|_| lost())?;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits: self.output.recv().map_err(|_| lost())?,
            greedy_token_hint: None,
        })
    }
}

impl PendingSlices {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute(
        &self,
        req: &GgmlAsrExecutionViewRequest<'_>,
        lane: ExecutionLaneKey,
        context: NativeExecutionContext,
        metadata: CohereV2ExecutionMetadata,
        audio: SliceAudio,
        pool: &CohereV2WeightOwnerPool,
        decode: impl FnOnce(
            &mut dyn Seq2SeqGreedyDecodeStepExecutor,
        ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let preflight = req.runtime_source_preflight();
        let pack = PackContentKey::for_runtime_source(preflight.runtime_source());
        let control = &req.execution_context.control;
        let width = req
            .request_options
            .concurrent_slice_width
            .min(graph::MAX_LANES);
        let resident = audio.state.cross_attention.resident_positions;
        let (input, tokens) = sync_channel(1);
        let (logits, output) = sync_channel(1);
        let mut local = LocalDecoder { input, output };
        let slice = Slice {
            audio,
            context: context.clone(),
            port: Port {
                input: tokens,
                output: logits,
            },
        };

        let mut pending = self
            .0
            .lock()
            .map_err(|_| fail("shared decoder queue unavailable"))?;
        pending.retain(|p| p.strong_count() != 0);
        let mut follower = Some(slice);
        for batch in pending.iter().filter_map(Weak::upgrade) {
            if batch.pack == pack
                && batch.lane == lane
                && Arc::ptr_eq(control, &batch.control)
                && batch.metadata == metadata
                && batch.resident == resident
                && batch.context.shares_execution_lane_with(&context)
                && let Some(peers) = batch
                    .peers
                    .lock()
                    .map_err(|_| fail("shared decoder unavailable"))?
                    .as_mut()
                && peers.len() + 1 < width
            {
                peers.push(follower.take().expect("one slice"));
                break;
            }
        }
        let Some(first) = follower else {
            drop(pending);
            return decode(&mut local);
        };
        let batch = Arc::new(Batch {
            pack,
            lane: lane.clone(),
            control: Arc::clone(control),
            context,
            metadata,
            resident,
            peers: Mutex::new(Some(Vec::new())),
        });
        pending.push(Arc::downgrade(&batch));
        drop(pending);

        let checkout = pool.checkout(preflight, lane)?;
        let task = call_checked_out_actor_mut_fallible_async(checkout, move |owner| {
            batch.run(owner, first)
        })
        .map_err(fail)?;
        let result = decode(&mut local);
        // End of stream is per-slice. Close the input before joining, including
        // on cancellation, so the actor can finish any remaining slices.
        drop(local);
        task.join().map_err(fail)??;
        result
    }
}

impl Batch {
    fn run(
        &self,
        owner: &mut CohereV2WeightOwner,
        first: Slice,
    ) -> Result<(), GgmlAsrExecutionError> {
        let mut encoded = vec![first.audio.encode(owner, self.metadata)?];
        let peers = self
            .peers
            .lock()
            .map_err(|_| fail("shared decoder unavailable"))?
            .take()
            .ok_or_else(|| fail("shared decoder already started"))?;
        let mut ports = vec![first.port];
        let mut contexts = vec![first.context];
        for peer in peers {
            let _guard = install_native_execution_context(peer.context.clone());
            encoded.push(peer.audio.encode(owner, self.metadata)?);
            ports.push(peer.port);
            contexts.push(peer.context);
        }
        let shared = NativeExecutionContext::shared_lane(&contexts)
            .map_err(fail)?
            .ok_or_else(|| fail("empty shared decoder"))?;
        let _guard = install_native_execution_context(shared);
        let mut cache = prepare_decoder(owner, &encoded, self.metadata, self.resident)?;
        drop(encoded);
        crate::stage_timing::log_detail_event(
            "native_transcribe",
            format_args!("stage=cohere_v2_decode_batch lanes={}", ports.len()),
        );
        if ports.len() == 1 {
            let port = &ports[0];
            while let Ok(tokens) = port.input.recv() {
                let (logits, evidence) =
                    graph::decode(&mut owner.runner, &owner.weights, &mut cache, &tokens)
                        .map_err(graph_error)?;
                if evidence.is_some() {
                    return Err(fail("per-slice evidence is not shareable"));
                }
                if port.output.send(logits).is_err() {
                    break;
                }
            }
            return Ok(());
        }
        loop {
            let inputs: Vec<_> = ports.iter().map(|p| p.input.recv().ok()).collect();
            let Some(n) = inputs.iter().flatten().next().map(Vec::len) else {
                return Ok(());
            };
            if n == 0 || inputs.iter().flatten().any(|ids| ids.len() != n) {
                return Err(fail("incompatible decoder input lengths"));
            }
            let mut logits = Vec::new();
            for i in 0..n {
                // A closed port is never reused. Its padding writes only to
                // the finished lane and no logits are sent to that caller.
                let column: Vec<_> = inputs
                    .iter()
                    .map(|ids| ids.as_ref().map_or(0, |ids| ids[i]))
                    .collect();
                logits =
                    graph::decode_batch(&mut owner.runner, &owner.weights, &mut cache, &column)
                        .map_err(graph_error)?;
            }
            for ((port, ids), row) in ports.iter().zip(&inputs).zip(logits.chunks_exact(16384)) {
                if ids.is_some() {
                    let _ = port.output.send(row.to_vec());
                }
            }
        }
    }
}
