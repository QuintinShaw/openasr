use super::*;
use crate::ggml_runtime::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GgmlKvElementType,
};
use crate::nn::causal_lm::resolve_qwen_family_production_kv_cache_policy;

fn facts(backend: Backend, name: &str) -> LlmExecutionFacts<'static> {
    LlmExecutionFacts {
        backend,
        capabilities: GgmlBackendCapabilities::from_backend_for_test(backend, name)
            .with_native_argmax_first_op(true),
        reuse: Reuse::ReusableGraph,
        gqa: Gqa::Validated,
        output: Output::FullLogits,
        decoder_scheduler: false,
        encoder_scheduler: false,
        full_device: true,
        exact_discrete_route: true,
        native_logits_runtime: true,
        has_fused_head: true,
        canonical_embedding: true,
        qwen_small_cpu: false,
        linux_x86_64: false,
        rumble: false,
        batch_limit: 1,
        memory_width_cap: None,
        bypass_batch: false,
        token_hint_allowed: true,
        head_dim: 128,
        pack_tensor_types: &[GGML_TYPE_Q8_0],
    }
}

#[test]
fn admitted_routes_match_legacy_storage_owner_and_prefill() {
    use Owner::{Batch, Split, Unified};
    use Prefill::{BatchHostSeed, HostBulk, HostChunks, Resident};
    use Qwen3AsrHostKvMode::{Materialized, ResidentOnly};
    let mut cpu = facts(Backend::Cpu, "CPU");
    cpu.reuse = Reuse::FreshGraph;
    cpu.full_device = false;
    cpu.decoder_scheduler = true;
    let cpu_small = LlmExecutionFacts {
        qwen_small_cpu: true,
        reuse: Reuse::ReusableGraph,
        ..cpu
    };
    let rumble_cpu = LlmExecutionFacts {
        rumble: true,
        ..cpu
    };
    let metal = facts(Backend::Metal, "MTL0");
    let cuda = facts(Backend::Gpu, "CUDA0");
    let hip = LlmExecutionFacts {
        gqa: Gqa::Unsupported,
        ..facts(Backend::Gpu, "HIP0")
    };
    let unknown = LlmExecutionFacts {
        gqa: Gqa::Unsupported,
        exact_discrete_route: false,
        reuse: Reuse::FreshGraph,
        ..facts(Backend::Gpu, "other")
    };
    let vulkan = facts(Backend::Gpu, "Vulkan0");
    let host = |limit| HostChunks { limit };
    let resident = |limit| Resident { limit };
    let batch = |max_width, unified_gpu| Batch {
        max_width,
        unified_gpu,
    };
    for (input, owner, prefill, storage, qkv, align) in [
        (cpu, Split, host(8), Materialized, Qkv::FusedArena, 1),
        (
            cpu_small,
            Unified,
            resident(32),
            ResidentOnly,
            Qkv::FusedArena,
            1,
        ),
        (
            LlmExecutionFacts {
                linux_x86_64: true,
                ..cpu_small
            },
            Unified,
            resident(32),
            ResidentOnly,
            Qkv::BindPackOrStage,
            1,
        ),
        (
            LlmExecutionFacts {
                linux_x86_64: true,
                pack_tensor_types: &[GGML_TYPE_Q8_0, GGML_TYPE_Q4_K],
                ..cpu_small
            },
            Unified,
            resident(32),
            ResidentOnly,
            Qkv::FusedArena,
            1,
        ),
        (
            rumble_cpu,
            Split,
            host(128),
            Materialized,
            Qkv::BindPackOrStage,
            1,
        ),
        (
            metal,
            Unified,
            resident(128),
            ResidentOnly,
            Qkv::BindPackOrStage,
            1,
        ),
        (
            LlmExecutionFacts {
                batch_limit: 4,
                ..metal
            },
            batch(4, true),
            BatchHostSeed { limit: 8 },
            Materialized,
            Qkv::BindPackOrStage,
            1,
        ),
        (
            LlmExecutionFacts {
                batch_limit: 16,
                memory_width_cap: Some(1),
                decoder_scheduler: true,
                ..metal
            },
            batch(1, false),
            BatchHostSeed { limit: 8 },
            Materialized,
            Qkv::FusedArena,
            1,
        ),
        (
            LlmExecutionFacts {
                batch_limit: 4,
                bypass_batch: true,
                ..metal
            },
            Unified,
            resident(128),
            ResidentOnly,
            Qkv::BindPackOrStage,
            1,
        ),
        (
            cuda,
            Unified,
            resident(256),
            ResidentOnly,
            Qkv::BindPackOrStage,
            1,
        ),
        (
            LlmExecutionFacts {
                exact_discrete_route: false,
                gqa: Gqa::Unsupported,
                ..cuda
            },
            Split,
            resident(256),
            ResidentOnly,
            Qkv::FusedArena,
            1,
        ),
        (
            LlmExecutionFacts {
                batch_limit: 16,
                ..vulkan
            },
            batch(8, true),
            BatchHostSeed { limit: 8 },
            Materialized,
            Qkv::BindPackOrStage,
            1,
        ),
        (
            LlmExecutionFacts {
                batch_limit: 4,
                ..hip
            },
            Unified,
            resident(256),
            ResidentOnly,
            Qkv::FusedArena,
            2,
        ),
        (
            LlmExecutionFacts {
                reuse: Reuse::FreshGraph,
                ..hip
            },
            Split,
            HostBulk,
            Materialized,
            Qkv::FusedArena,
            2,
        ),
        (unknown, Split, HostBulk, Materialized, Qkv::FusedArena, 1),
    ] {
        let policy = LlmExecutionPolicy::resolve(input);
        assert_eq!(
            (
                policy.owner,
                policy.prefill,
                policy.storage,
                policy.qkv(true),
                policy.prefill_width_multiple
            ),
            (owner, prefill, storage, qkv, align)
        );
        if qkv == Qkv::FusedArena {
            assert_eq!(policy.qkv(false), Qkv::SplitArena);
        }
    }
}

#[test]
fn graph_and_request_capabilities_are_independent() {
    for (backend, name) in [
        (Backend::Cpu, "CPU"),
        (Backend::Metal, "MTL0"),
        (Backend::Gpu, "CUDA0"),
        (Backend::Gpu, "HIP0"),
        (Backend::Gpu, "Vulkan0"),
        (Backend::Gpu, "unknown"),
    ] {
        for mask in 0..512 {
            let has = |bit| mask & (1 << bit) != 0;
            let reuse = if has(0) {
                Reuse::ReusableGraph
            } else {
                Reuse::FreshGraph
            };
            let output = if has(1) {
                Output::NativeFirstMaxToken
            } else {
                Output::FullLogits
            };
            let gqa = if has(2) {
                Gqa::Validated
            } else {
                Gqa::Unsupported
            };
            let decoder_scheduler = has(3);
            let full_device = has(4);
            let has_fused_head = has(5);
            let canonical_embedding = has(6);
            let token_hint_allowed = has(7);
            let native_op = has(8);
            let base = facts(backend, name);
            let baseline = LlmExecutionPolicy::resolve(LlmExecutionFacts {
                reuse,
                output,
                gqa,
                decoder_scheduler,
                full_device,
                has_fused_head,
                canonical_embedding,
                token_hint_allowed,
                capabilities: base.capabilities.with_native_argmax_first_op(native_op),
                ..base
            });
            assert_eq!(baseline.reuse, reuse);
            assert_eq!(baseline.native_gqa, has(2));
            assert_eq!(baseline.decoder_scheduler, decoder_scheduler);
            assert_eq!(baseline.device_prompt, has(0) && canonical_embedding);
            assert_eq!(
                baseline.token_step_output == Output::NativeFirstMaxToken,
                backend != Backend::Cpu
                    && has(0)
                    && has(1)
                    && has_fused_head
                    && canonical_embedding
                    && token_hint_allowed
                    && native_op
            );
            assert_eq!(
                baseline.owner == Owner::Unified,
                backend != Backend::Cpu && has(0) && full_device && !decoder_scheduler
            );
            assert_eq!(baseline.storage == Qwen3AsrHostKvMode::ResidentOnly, has(0));
        }
    }
}

#[test]
fn attention_and_quantized_kv_boundaries_match_legacy() {
    for backend in [Backend::Cpu, Backend::Metal, Backend::Gpu] {
        for queries in 1..=9 {
            for span in [1, 31, 32, 33, 128, 256] {
                assert_eq!(
                    LlmExecutionPolicy::flash_prefill(backend, queries, span),
                    backend != Backend::Gpu || queries <= 2 || span <= 32
                );
            }
        }
        for head_dim in [0, 8, 31, 32, 33, 64, 80, 96, 128] {
            for dtype in [
                &[GGML_TYPE_F32, GGML_TYPE_F16][..],
                &[GGML_TYPE_Q8_0],
                &[GGML_TYPE_Q4_K, GGML_TYPE_Q8_0],
            ] {
                let p = LlmExecutionPolicy::resolve(LlmExecutionFacts {
                    head_dim,
                    pack_tensor_types: dtype,
                    ..facts(backend, "CUDA0")
                });
                assert_eq!(
                    p.kv,
                    resolve_qwen_family_production_kv_cache_policy(backend, head_dim).to_spec()
                );
                assert_eq!(
                    p.kv.host == GgmlKvElementType::Q8_0,
                    backend != Backend::Gpu && head_dim != 0 && head_dim % 32 == 0
                );
            }
        }
    }
}

#[test]
fn hipprefill_even_rule_applies_only_to_legacy_chunk_loops() {
    let mut input = facts(Backend::Gpu, "HIP0");
    input.gqa = Gqa::Unsupported;
    let resident = LlmExecutionPolicy::resolve(input);
    let bulk = LlmExecutionPolicy::resolve(LlmExecutionFacts {
        reuse: Reuse::FreshGraph,
        ..input
    });
    let aligned = LlmExecutionPolicy::resolve(LlmExecutionFacts {
        gqa: Gqa::Validated,
        reuse: Reuse::FreshGraph,
        ..input
    });
    for width in 1..=9 {
        assert_eq!(resident.next_prefill_chunk(width, width), width);
        assert_eq!(bulk.next_prefill_chunk(width, width), width);
        assert_eq!(
            aligned.next_prefill_chunk(20, width),
            [1, 2, 2, 4, 4, 6, 6, 8, 8][width - 1]
        );
    }
    assert_eq!(aligned.next_prefill_chunk(5, 5), 5);
}
