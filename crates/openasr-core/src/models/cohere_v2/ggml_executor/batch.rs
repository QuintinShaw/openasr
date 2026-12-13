//! Join ready slices from a single longform request on the pinned weight owner.
//! The first encoder is the admission window. Never wait to fill a batch.
use super::super::{capacity::CacheShape, runtime_contract::VOCAB_SIZE};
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
    shape: CacheShape,
    peers: Mutex<Option<Vec<Slice>>>,
}

struct Slice {
    audio: SliceAudio,
    context: NativeExecutionContext,
    port: Port,
}

struct Port {
    input: Receiver<Vec<i32>>,
    output: SyncSender<graph::StepLogits>,
}

struct LocalDecoder {
    input: SyncSender<Vec<i32>>,
    output: Receiver<graph::StepLogits>,
    evidence: Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>,
}

fn fail(message: impl ToString) -> GgmlAsrExecutionError {
    GgmlAsrExecutionError::executor_failed(EXECUTOR_ID, ADAPTER_ID, message.to_string())
}

impl Seq2SeqGreedyDecodeStepExecutor for LocalDecoder {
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
        let (logits, evidence) = self.output.recv().map_err(|_| lost())?;
        self.evidence = evidence;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits,
            greedy_token_hint: None,
        })
    }
}

impl LocalDecoder {
    fn pair() -> (Self, Port) {
        let (input, tokens) = sync_channel(1);
        let (logits, output) = sync_channel(1);
        (
            Self {
                input,
                output,
                evidence: None,
            },
            Port {
                input: tokens,
                output: logits,
            },
        )
    }

    // The actor may still be decoding a peer when this slice ends. Close
    // our port before joining, including when a caller's observer unwinds.
    // Only then can the checkout return or the attempt roll back.
    fn with_owner<T, E>(
        mut self,
        decode: impl FnOnce(&mut Self) -> Result<T, E>,
        join: impl FnOnce() -> Result<(), E>,
    ) -> Result<T, E> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode(&mut self)));
        drop(self);
        let owner_result = join();
        match result {
            Ok(decoded) => owner_result.and(decoded),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

impl PendingSlices {
    pub(super) fn execute(
        &self,
        req: &GgmlAsrExecutionViewRequest<'_>,
        lane: ExecutionLaneKey,
        context: NativeExecutionContext,
        audio: SliceAudio,
        pool: &CohereV2WeightOwnerPool,
        decode: impl FnOnce(
            &mut dyn Seq2SeqGreedyDecodeStepExecutor,
        ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let preflight = req.runtime_source_preflight();
        let shape = audio.shape;
        let pack = PackContentKey::for_runtime_source(preflight.runtime_source());
        let control = &req.execution_context.control;
        let width = req
            .request_options
            .concurrent_slice_width
            .min(graph::MAX_LANES);
        let (mut local, port) = LocalDecoder::pair();
        let slice = Slice {
            audio,
            context: context.clone(),
            port,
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
                && batch.shape == shape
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
            shape,
            peers: Mutex::new(Some(Vec::new())),
        });
        pending.push(Arc::downgrade(&batch));
        drop(pending);

        let checkout = pool.checkout(preflight, lane)?;
        let task = call_checked_out_actor_mut_fallible_async(checkout, move |owner| {
            batch.run(owner, first)
        })
        .map_err(fail)?;
        local.with_owner(|decoder| decode(decoder), || task.join().map_err(fail)?)
    }
}

impl Batch {
    fn run(
        &self,
        owner: &mut CohereV2WeightOwner,
        first: Slice,
    ) -> Result<(), GgmlAsrExecutionError> {
        let mut encoded = vec![first.audio.encode(owner)?];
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
            encoded.push(peer.audio.encode(owner)?);
            ports.push(peer.port);
            contexts.push(peer.context);
        }
        let shared = NativeExecutionContext::shared_lane(&contexts)
            .map_err(fail)?
            .ok_or_else(|| fail("empty shared decoder"))?;
        let _guard = install_native_execution_context(shared);
        let mut cache = prepare_decoder(owner, &encoded, self.shape)?;
        drop(encoded);
        crate::stage_timing::log_detail_event(
            "native_transcribe",
            format_args!("stage=cohere_v2_decode_batch lanes={}", ports.len()),
        );
        if ports.len() == 1 {
            let port = &ports[0];
            while let Ok(tokens) = port.input.recv() {
                let row = graph::decode(&mut owner.runner, &owner.weights, &mut cache, &tokens)
                    .map_err(graph_error)?;
                if port.output.send(row).is_err() {
                    break;
                }
            }
            return Ok(());
        }
        drive_batch(&ports, |column| {
            graph::decode_batch(&mut owner.runner, &owner.weights, &mut cache, column)
                .map_err(graph_error)
        })
    }
}

fn drive_batch(
    ports: &[Port],
    mut step: impl FnMut(&[i32]) -> Result<graph::BatchLogits, GgmlAsrExecutionError>,
) -> Result<(), GgmlAsrExecutionError> {
    let mut column = vec![0; ports.len()];
    loop {
        let inputs: Vec<_> = ports.iter().map(|p| p.input.recv().ok()).collect();
        let Some(n) = inputs.iter().flatten().next().map(Vec::len) else {
            return Ok(());
        };
        if n == 0 || inputs.iter().flatten().any(|ids| ids.len() != n) {
            return Err(fail("incompatible decoder input lengths"));
        }
        let mut output = (Vec::new(), None);
        for i in 0..n {
            // Closed ports stay closed. Their padding can only affect their own KV.
            for (token, ids) in column.iter_mut().zip(&inputs) {
                *token = ids.as_ref().map_or(0, |ids| ids[i]);
            }
            output = step(&column)?;
        }
        let (logits, evidence) = output;
        if logits.len() != ports.len() * VOCAB_SIZE
            || evidence
                .as_ref()
                .is_some_and(|rows| rows.len() != ports.len())
        {
            return Err(fail("invalid shared decoder output"));
        }
        // Index by physical row, including closed ports. Compacting the
        // witnesses would assign the next live slice its neighbor's proof.
        for (lane, ((port, ids), row)) in ports
            .iter()
            .zip(&inputs)
            .zip(logits.chunks_exact(VOCAB_SIZE))
            .enumerate()
        {
            if ids.is_some() {
                let witness = evidence.as_ref().map(|rows| rows[lane]);
                let _ = port.output.send((row.to_vec(), witness));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::TryRecvError;

    #[test]
    fn batch_keeps_prompts_and_finished_lanes_separate() {
        let (a, pa) = LocalDecoder::pair();
        let (b, pb) = LocalDecoder::pair();
        let worker = std::thread::spawn(move || {
            let mut columns = Vec::new();
            drive_batch(&[pa, pb], |tokens| {
                columns.push(tokens.to_vec());
                Ok((
                    tokens
                        .iter()
                        .flat_map(|&id| std::iter::repeat_n(id as f32, VOCAB_SIZE))
                        .collect(),
                    None,
                ))
            })
            .unwrap();
            columns
        });
        a.input.send(vec![3, 4]).unwrap();
        b.input.send(vec![7, 9]).unwrap();
        assert_eq!(a.output.recv().unwrap(), (vec![4.0; VOCAB_SIZE], None));
        assert_eq!(b.output.recv().unwrap(), (vec![9.0; VOCAB_SIZE], None));
        drop(a);
        b.input.send(vec![11]).unwrap();
        assert_eq!(b.output.recv().unwrap(), (vec![11.0; VOCAB_SIZE], None));
        drop(b);
        assert_eq!(worker.join().unwrap(), [[3, 7], [4, 9], [0, 11]]);
    }

    #[test]
    fn a_closed_neighbor_cannot_steal_the_live_rows_compute_witness() {
        use crate::ggml_runtime::{
            GgmlCpuGraphConfig, GgmlCpuGraphRunner, GgmlGraphLifecycleCollector,
        };

        let (first, pa) = LocalDecoder::pair();
        let (mut live, pb) = LocalDecoder::pair();
        drop(first);
        let worker = std::thread::spawn(move || {
            let collector = GgmlGraphLifecycleCollector::new();
            let _guard = collector.install();
            let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
            drive_batch(&[pa, pb], |tokens| {
                assert_eq!(tokens, &[0, 9]);
                let mut g = runner.start_graph();
                let input = g.new_tensor_2d_f32(VOCAB_SIZE, 2, "rows").unwrap();
                g.set_input(input).unwrap();
                let logits = g.add(input, input).unwrap();
                g.set_output(logits).unwrap();
                g.prepare_one_shot_outputs_for_upload(&[logits]).unwrap();
                let mut values = vec![0.; 2 * VOCAB_SIZE];
                values[VOCAB_SIZE..].fill(4.);
                g.set_f32_slice(input, &values, "rows").unwrap();
                Ok(
                    g.compute_output_f32_rows_with_evidence(logits, VOCAB_SIZE, 2)
                        .unwrap()
                        .into_parts(),
                )
            })
            .unwrap();
        });
        let output = live
            .decode_step_logits(Seq2SeqGreedyDecodeStepInput {
                initial_prompt_tokens: &[9],
                generated_tokens: &[],
                step_index: 0,
            })
            .unwrap();
        assert_eq!(output.logits, vec![8.; VOCAB_SIZE]);
        let (_, _, _, _, index, count) = live.take_compute_evidence().unwrap().identity_tuple();
        assert_eq!((index, count), (1, 2));
        assert!(live.take_compute_evidence().is_none());
        drop(live);
        worker.join().unwrap();
    }

    #[test]
    fn invalid_input_or_failed_graph_closes_every_peer_before_sending_rows() {
        for case in 0..5 {
            let (a, pa) = LocalDecoder::pair();
            let (b, pb) = LocalDecoder::pair();
            a.input.send(vec![1]).unwrap();
            b.input
                .send(match case {
                    0 => vec![],
                    1 => vec![1, 2],
                    _ => vec![1],
                })
                .unwrap();
            let result = drive_batch(&[pa, pb], |_| match case {
                2 => Err(fail("failed graph")),
                3 => Ok((vec![0.0; VOCAB_SIZE], None)),
                4 => Ok((vec![0.0; VOCAB_SIZE * 2], Some(vec![]))),
                _ => panic!("invalid inputs reached graph"),
            });
            assert!(result.is_err());
            for output in [a.output, b.output] {
                assert_eq!(output.try_recv(), Err(TryRecvError::Disconnected));
            }
        }
    }

    #[test]
    fn leader_unwind_closes_its_port_and_finishes_the_owner_before_resuming() {
        let (caller, port) = LocalDecoder::pair();
        let joined = std::cell::Cell::new(false);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<(), &str> = caller.with_owner(
                |_| panic!("observer"),
                || {
                    assert_eq!(port.input.try_recv(), Err(TryRecvError::Disconnected));
                    joined.set(true);
                    Err("actor failed too")
                },
            );
        }))
        .unwrap_err();
        assert!(joined.get());
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"observer"));
    }
}
