//! Characterizes the Qwen execution routes before the session cutover.
//! Device proof, request consumers, and scheduler configuration are resolved
//! upstream; this table neither grants a capability nor opens a backend.

use super::Qwen3AsrHostKvMode;
use super::audio_decoder::cpu_split_weights;
use super::prefill::{
    even_prefill_chunk_len, qwen_llm_prefill_uses_flash_attention_for_backend,
    qwen_llm_safe_gpu_prefill_query_tokens_for_backend,
};
use crate::ggml_runtime::{
    GgmlBackendCapabilities, GgmlCpuGraphBackend as Backend, GgmlDecodeOutputPlan as Output,
    GgmlDecodeReuseMode as Reuse, GgmlNativeGqaCapability as Gqa,
};
use crate::nn::decoder::{LlmKvCacheSpec, resolve_production_llm_kv_cache_policy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Owner {
    Split,
    Unified,
    Batch { max_width: usize, unified_gpu: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prefill {
    Resident { limit: usize },
    HostBulk,
    HostChunks { limit: usize },
    BatchHostSeed { limit: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qkv {
    FusedArena,
    SplitArena,
    BindPackOrStage,
}

// These inputs include named legacy exceptions, NOT architecture requirements.
// In particular a serial/offline CPU promotion happens before owner selection.
#[derive(Clone, Copy)]
struct LlmExecutionFacts<'a> {
    backend: Backend,
    capabilities: GgmlBackendCapabilities,
    reuse: Reuse,
    gqa: Gqa,
    output: Output,
    decoder_scheduler: bool,
    encoder_scheduler: bool,
    full_device: bool,
    exact_discrete_route: bool,
    native_logits_runtime: bool,
    has_fused_head: bool,
    canonical_embedding: bool,
    qwen_small_cpu: bool,
    linux_x86_64: bool,
    rumble: bool,
    batch_limit: usize,
    // Result of the existing live memory cap, if a sample was available.
    memory_width_cap: Option<usize>,
    bypass_batch: bool,
    token_hint_allowed: bool,
    head_dim: usize,
    pack_tensor_types: &'a [i32],
}

#[derive(Debug, PartialEq, Eq)]
struct LlmExecutionPolicy {
    owner: Owner,
    native_gqa: bool,
    decoder_scheduler: bool,
    reuse: Reuse,
    storage: Qwen3AsrHostKvMode,
    kv: LlmKvCacheSpec,
    prefill: Prefill,
    prefill_width_multiple: usize,
    split_loaded: bool,
    device_prompt: bool,
    token_step_output: Output,
}

impl LlmExecutionPolicy {
    fn resolve(f: LlmExecutionFacts<'_>) -> Self {
        let reusable = f.reuse == Reuse::ReusableGraph;
        let resident =
            reusable && matches!(f.output, Output::FullLogits | Output::NativeFirstMaxToken);
        let native_gqa = f.gqa.is_validated();
        let unified_gpu = f.backend.is_gpu_class()
            && reusable
            && f.native_logits_runtime
            && f.full_device
            && (f.backend == Backend::Metal || f.exact_discrete_route)
            && !f.encoder_scheduler
            && !f.decoder_scheduler;
        // Qwen's batch admission does not test scheduler config. Preserve that
        // distinction from the direct-only unified GPU owner.
        let batch = f.batch_limit >= 2 && !f.bypass_batch && reusable && native_gqa;
        let owner = if batch {
            Owner::Batch {
                max_width: f.batch_limit.min(8).min(f.memory_width_cap.unwrap_or(8)),
                unified_gpu,
            }
        } else if unified_gpu || f.qwen_small_cpu {
            Owner::Unified
        } else {
            Owner::Split
        };
        let split_cpu = f.linux_x86_64
            && f.qwen_small_cpu
            && cpu_split_weights(reusable, f.pack_tensor_types.iter().copied());
        let split_loaded =
            native_gqa && (unified_gpu || split_cpu || (f.rumble && f.backend != Backend::Gpu));
        let host_chunks = || {
            if f.backend == Backend::Gpu {
                // Short and long prompt limits are both 8 on known discrete lanes.
                qwen_llm_safe_gpu_prefill_query_tokens_for_backend(f.capabilities, 33)
            } else {
                8
            }
        };
        let prefill = if batch {
            Prefill::BatchHostSeed {
                limit: host_chunks(),
            }
        } else if resident {
            Prefill::Resident {
                limit: match f.backend {
                    Backend::Metal => 128,
                    Backend::Cpu => 32,
                    Backend::Gpu => 256,
                },
            }
        } else if !native_gqa {
            Prefill::HostBulk
        } else {
            Prefill::HostChunks {
                limit: if f.rumble && f.backend != Backend::Gpu {
                    128
                } else if split_cpu && split_loaded {
                    32
                } else {
                    host_chunks()
                },
            }
        };
        Self {
            owner,
            native_gqa,
            decoder_scheduler: f.decoder_scheduler,
            reuse: f.reuse,
            storage: if resident && !batch {
                Qwen3AsrHostKvMode::ResidentOnly
            } else {
                Qwen3AsrHostKvMode::Materialized
            },
            // The legacy constructor authorizes Q8 by backend/geometry, with
            // native GQA and flash guaranteed on admitted CPU/Metal routes.
            kv: resolve_production_llm_kv_cache_policy(
                f.backend,
                f.head_dim,
                f.backend != Backend::Gpu,
                true,
            )
            .to_spec(),
            prefill,
            prefill_width_multiple: f.capabilities.multi_query_prefill_width_multiple(),
            split_loaded,
            device_prompt: f.canonical_embedding
                && if batch {
                    f.backend.is_gpu_class()
                } else {
                    resident
                },
            token_step_output: if f.backend.is_gpu_class()
                && !batch
                && resident
                && f.token_hint_allowed
                && f.output == Output::NativeFirstMaxToken
                && f.canonical_embedding
                && f.has_fused_head
                && f.capabilities.supports_native_argmax_first_op()
            {
                Output::NativeFirstMaxToken
            } else {
                Output::FullLogits
            },
        }
    }

    fn qkv(&self, can_fuse_layer: bool) -> Qkv {
        match (self.split_loaded, can_fuse_layer) {
            (true, _) => Qkv::BindPackOrStage,
            (false, true) => Qkv::FusedArena,
            (false, false) => Qkv::SplitArena,
        }
    }

    fn flash_prefill(backend: Backend, queries: usize, span: usize) -> bool {
        qwen_llm_prefill_uses_flash_attention_for_backend(backend, queries, span)
    }

    fn next_prefill_chunk(&self, total: usize, remaining: usize) -> usize {
        let limit = match self.prefill {
            Prefill::HostBulk => return remaining,
            Prefill::Resident { limit } => return remaining.min(limit),
            // Legacy short host serial prefill takes the one-shot branch.
            Prefill::HostChunks { limit } if total <= limit => return remaining,
            Prefill::HostChunks { limit } | Prefill::BatchHostSeed { limit } => limit,
        };
        if self.prefill_width_multiple > 1 {
            even_prefill_chunk_len(remaining, limit)
        } else {
            remaining.min(limit)
        }
    }
}

#[cfg(test)]
mod tests;
