//! Sample-exact boundary shared by native sessions and parity checks.
use super::super::graph_host::admit_graph_host_copy;
use super::super::runtime_owner::RuntimeCheckout;
use super::super::runtime_stream::PcmStream;
use super::super::stream_limit::StreamBatchLimit;
use super::super::tokenizer::Tokenizer;
use super::{
    Clock, DualHeads, HeadOutput, Published, check_cancellation, cursors, load_tokenizers,
};
use crate::models::pack_verifier::VerifiedPack;
use crate::models::system_memory_owner::SystemMemoryOwner;

pub(in crate::models::gigaam) struct NativeStream {
    actor: RuntimeCheckout,
    state: Option<(PcmStream<Tokenizer>, DualHeads<Published>)>,
    timestamps: bool,
    limit: StreamBatchLimit,
}

impl NativeStream {
    pub(in crate::models::gigaam) fn new(
        pack: &VerifiedPack,
        actor: RuntimeCheckout,
        limit: StreamBatchLimit,
        timestamps: bool,
    ) -> Result<Self, String> {
        let mut stream = Self {
            actor,
            state: None,
            timestamps,
            limit,
        };
        stream.reset(pack)?;
        Ok(stream)
    }

    pub(super) fn reset(&mut self, pack: &VerifiedPack) -> Result<(), String> {
        self.state = None;
        let pack = pack.clone();
        let limit = self.limit;
        let stream = self
            .actor
            .call_mut_fallible(move |runtime| {
                PcmStream::new(runtime, limit, load_tokenizers(&pack)?)
            })
            .map_err(|e| e.to_string())??;
        check_cancellation()?;
        self.state = Some((stream, cursors()));
        Ok(())
    }

    /// Returns append-only deltas from both heads, including the final tail.
    pub(in crate::models::gigaam) fn push_pcm(
        &mut self,
        samples: &[f32],
        final_packet: bool,
    ) -> Result<DualHeads<HeadOutput>, String> {
        self.advance(samples.len(), final_packet, || {
            if samples.is_empty() {
                Ok(SystemMemoryOwner::without_allocation(Vec::new()))
            } else {
                admit_graph_host_copy(samples)
            }
        })
    }

    pub(super) fn advance(
        &mut self,
        count: usize,
        final_packet: bool,
        pcm: impl FnOnce() -> Result<SystemMemoryOwner<Vec<f32>>, String>,
    ) -> Result<DualHeads<HeadOutput>, String> {
        let (stream, mut published) = self.state.take().ok_or("inactive GigaAM stream")?;
        check_cancellation()?;
        if count > self.limit.max_samples() {
            return Err("GigaAM audio packet exceeds invocation envelope".into());
        }
        let samples = pcm()?;
        if samples.len() != count {
            return Err("GigaAM PCM conversion changed packet length".into());
        }
        let timestamps = self.timestamps;
        let (state, delta) = self
            .actor
            .call_mut_fallible(move |runtime| {
                let (next, delta) =
                    stream.advance(runtime, &samples, final_packet, |logs, samples| {
                        published.project(
                            logs,
                            Clock::Streaming { samples },
                            timestamps,
                            final_packet,
                        )
                    })?;
                Ok::<_, String>((next.map(|stream| (stream, published)), delta))
            })
            .map_err(|e| e.to_string())??;
        check_cancellation()?;
        self.state = state;
        Ok(delta)
    }
}
