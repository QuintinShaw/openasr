//! Optional, recording-local Nemotron 3 file and streaming diarization (16 kHz mono).
//! The shared runtime owns no speaker state. A recording owns its history,
//! pending turns and time offset even when another request uses the same actor.
mod cache;
mod features;
mod graph;
pub(crate) mod pack;
mod policy;
pub(crate) mod runtime;
pub(crate) mod streaming;
#[cfg(test)]
mod tests;

use super::contract::{SpeakerId, SpeakerTimeline, SpeakerTurn, TimeRange};
use crate::{
    NativeExecutionServices, PcmSlice,
    api::backend::{BackendError, WorkProgressObserver},
    device::execution_policy::ExecutionIntent,
    models::system_memory_owner::SystemMemoryOwner,
};
use cache::{CHUNK, History, RIGHT};
use std::sync::Arc;

/// Whether a local candidate is present. Verification occurs on selection.
pub fn pack_installed() -> bool {
    pack::nemotron_pack_installed()
}

#[derive(Default)]
struct Timeline {
    offset: usize,
    pending: [Option<(usize, bool)>; 8],
    turns: Vec<SpeakerTurn>,
}

impl Timeline {
    fn frame(&mut self, probs: &[f32]) {
        let overlap = probs.iter().filter(|&&p| p > 0.5).count() > 1;
        for (channel, (&p, open)) in probs.iter().zip(&mut self.pending).enumerate() {
            let active = p > 0.5;
            if let Some((start, was_overlap)) = *open
                && (!active || overlap != was_overlap)
            {
                self.turns.push(SpeakerTurn {
                    range: TimeRange::new(start as f64 / 100., self.offset as f64 / 100.),
                    speaker: SpeakerId(channel as u32),
                    overlap: was_overlap,
                });
                *open = None;
            }
            if active && open.is_none() {
                *open = Some((self.offset, overlap));
            }
        }
        self.offset += 1;
    }

    fn finish(mut self) -> SpeakerTimeline {
        self.frame(&[0.; 8]);
        self.turns.sort_unstable_by(|a, b| {
            a.range
                .start_s
                .total_cmp(&b.range.start_s)
                .then(a.speaker.0.cmp(&b.speaker.0))
        });
        SpeakerTimeline {
            turns: self.turns,
            centroids: vec![],
        }
    }
}

// Reserve for actual growth plus one worst-case chunk and the final flush.
// Retain the old lease during reallocation. This avoids charging hours of
// silence as if every channel changed activity every ten milliseconds.
#[derive(Default)]
pub(crate) struct TurnBudget(Option<SystemMemoryOwner<()>>);

impl TurnBudget {
    fn grow(
        &mut self,
        turns: &mut Vec<SpeakerTurn>,
        additional: usize,
    ) -> Result<(), BackendError> {
        let failure = |reason| BackendError::NativeFailClosed { reason };
        let needed = turns
            .len()
            .checked_add(additional)
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(|| failure("speaker timeline capacity overflow".to_owned()))?;
        if needed <= turns.capacity() {
            return Ok(());
        }
        let bytes = needed
            .checked_mul(std::mem::size_of::<SpeakerTurn>())
            .ok_or_else(|| failure("speaker timeline byte count overflow".to_owned()))?;
        let lease =
            SystemMemoryOwner::try_reserve_invocation("nemotron.diarization.turns", bytes as u64)
                .map_err(|e| failure(e.to_string()))?;
        turns
            .try_reserve_exact(needed - turns.len())
            .map_err(|e| failure(e.to_string()))?;
        self.0 = Some(lease);
        Ok(())
    }
}

fn run<E>(
    valid: usize,
    mut reserve: impl FnMut(&mut Vec<SpeakerTurn>, usize) -> Result<(), E>,
    mut step: impl FnMut(usize, usize, Vec<f32>) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), E>,
    mut observe: impl FnMut(&[f32], usize) -> Result<(), E>,
) -> Result<SpeakerTimeline, E> {
    let total = valid.div_ceil(8);
    let mut history = History::default();
    let mut timeline = Timeline::default();
    for start in (0..total).step_by(CHUNK) {
        let n = (total - start).min(CHUNK + RIGHT);
        let done = (start + CHUNK).min(total);
        let offset = history.embeddings.len() / 512 * 64;
        let (fresh, probs, silence) = step(start, n, history.embeddings.clone())?;
        let committed = &probs[offset..offset + (done * 8 - start * 8).min(valid - start * 8) * 8];
        reserve(&mut timeline.turns, committed.len() + 8)?;
        for frame in committed.chunks_exact(8) {
            timeline.frame(frame);
        }
        observe(committed, timeline.offset)?;
        if done < total {
            history.advance(&fresh, &probs, &silence);
        }
    }
    Ok(timeline.finish())
}

pub(crate) fn diarize(
    samples: PcmSlice,
    services: Arc<NativeExecutionServices>,
    intent: ExecutionIntent,
    thread_limit: Option<u16>,
    canceled: &dyn Fn() -> bool,
    progress: &WorkProgressObserver,
) -> Result<(SpeakerTimeline, TurnBudget), BackendError> {
    let checkpoint = || {
        if canceled() {
            Err(BackendError::TranscriptionCanceled)
        } else {
            Ok(())
        }
    };
    checkpoint()?;
    let valid = samples.as_slice().len() / 160;
    let mut budget = TurnBudget::default();
    // Runtime separately admits its FFT workspace, graph and weights.
    let _scratch =
        SystemMemoryOwner::try_reserve_invocation("nemotron.diarization.scratch", 8 << 20)
            .map_err(|e| BackendError::NativeFailClosed {
                reason: e.to_string(),
            })?;
    let mut policy = policy::load(services, intent)?;
    progress.report(0, valid);
    let timeline = run(
        valid,
        |turns, n| budget.grow(turns, n),
        |start, n, history| {
            checkpoint()?;
            policy.infer(samples.clone(), start, n, history, thread_limit)
        },
        |_, done| {
            checkpoint()?;
            progress.report(done, valid);
            Ok(())
        },
    )?;
    Ok((timeline, budget))
}
