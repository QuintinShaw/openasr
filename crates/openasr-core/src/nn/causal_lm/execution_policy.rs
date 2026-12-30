//! Single-sequence Qwen graph shapes. Backend and capability evidence come
//! from the admitted decoder; this policy does not authorize reuse or GQA.

use std::ops::Range;

use super::prefill::even_prefill_chunk_len;
use super::{CpuPrefill, Qwen3AsrLlmWholeDecoderGraphExecutor};
use crate::ggml_runtime::GgmlCpuGraphBackend as Backend;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QwenSerialPrefill {
    Resident,
    Whole,
    Chunked { limit: usize, even: bool },
}

impl QwenSerialPrefill {
    fn resolve(
        reusable: bool,
        backend: Backend,
        host_width: Option<usize>,
        split_cpu: bool,
        rumble: bool,
        even: bool,
    ) -> Self {
        match (reusable, host_width) {
            (true, _) => Self::Resident,
            (false, None) => Self::Whole,
            (false, Some(width)) => Self::Chunked {
                limit: if rumble {
                    if backend == Backend::Gpu { width } else { 128 }
                } else if split_cpu {
                    32
                } else {
                    width
                },
                even,
            },
        }
    }

    pub(crate) fn for_decoder(
        decoder: &Qwen3AsrLlmWholeDecoderGraphExecutor,
        tokens: usize,
        split_cpu: bool,
        rumble: bool,
    ) -> Self {
        Self::resolve(
            decoder.supports_graph_reuse(),
            decoder.runner.backend_kind(),
            decoder.safe_host_cache_prefill_chunk_size_for(tokens),
            split_cpu,
            rumble,
            decoder.prefill_chunks_require_even_width(),
        )
    }

    pub(crate) fn growing_chunks(self, total: usize) -> impl Iterator<Item = Range<usize>> {
        let (limit, even) = match self {
            Self::Whole => (total, false),
            Self::Chunked { limit, even } => (limit, even && total > limit),
            Self::Resident => unreachable!("resident prompt uses a fixed decode span"),
        };
        prefill_chunks(total, limit, even)
    }
}

pub(super) fn resident_prefill_width(
    backend: Backend,
    serial_cpu: bool,
    cpu_prefill: CpuPrefill,
    tokens: usize,
) -> usize {
    match (backend, serial_cpu, cpu_prefill) {
        (Backend::Metal, _, _) => 128,
        (Backend::Cpu, true, CpuPrefill::Chunked) => 32,
        (Backend::Cpu, true, CpuPrefill::SinglePrompt) => tokens.max(1),
        _ => 256,
    }
}

pub(super) fn prefill_chunks(
    total: usize,
    limit: usize,
    even: bool,
) -> impl Iterator<Item = Range<usize>> {
    let mut start = 0;
    std::iter::from_fn(move || {
        let remaining = total - start;
        if remaining == 0 {
            return None;
        }
        let width = if even {
            even_prefill_chunk_len(remaining, limit)
        } else {
            remaining.min(limit.max(1))
        };
        let end = start + width;
        Some(std::mem::replace(&mut start, end)..end)
    })
}

#[cfg(test)]
mod tests;
