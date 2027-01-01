use super::{LlmSerialPrefill, resident_prefill_width};
use crate::ggml_runtime::{GgmlCpuGraphBackend as Backend, GgmlKvElementType};
use crate::nn::causal_lm::CpuPrefill;
use crate::nn::causal_lm::prefill::qwen_llm_prefill_uses_flash_attention_for_backend;
use crate::nn::causal_lm::resolve_qwen_family_production_kv_cache_policy;

#[test]
fn serial_session_keeps_hip_chunking_and_non_gqa_bulk_prefill() {
    let hip = LlmSerialPrefill::resolve(false, Some(8), None, true);
    assert_eq!(
        hip.growing_chunks(13).collect::<Vec<_>>(),
        [0..8, 8..12, 12..13]
    );
    assert!(hip.growing_chunks(5).eq(std::iter::once(0..5)));
    let no_gqa = LlmSerialPrefill::resolve(false, None, None, true);
    assert!(no_gqa.growing_chunks(13).eq(std::iter::once(0..13)));
}

#[test]
fn attention_and_quantized_kv_boundaries_match_legacy() {
    for backend in [Backend::Cpu, Backend::Metal, Backend::Gpu] {
        for queries in 1..=9 {
            for span in [1, 31, 32, 33, 128, 256] {
                assert_eq!(
                    qwen_llm_prefill_uses_flash_attention_for_backend(backend, queries, span),
                    backend != Backend::Gpu || queries <= 2 || span <= 32
                );
            }
        }
        for head_dim in [0, 8, 31, 32, 33, 64, 80, 96, 128] {
            let spec = resolve_qwen_family_production_kv_cache_policy(backend, head_dim).to_spec();
            assert_eq!(
                spec.host == GgmlKvElementType::Q8_0,
                backend != Backend::Gpu && head_dim != 0 && head_dim % 32 == 0,
            );
        }
    }
}

#[test]
fn resident_prefill_width_keeps_cpu_chunking() {
    assert_eq!(
        resident_prefill_width(Backend::Cpu, true, CpuPrefill::DEFAULT_CHUNKED, 65),
        32
    );
    assert_eq!(
        resident_prefill_width(
            Backend::Cpu,
            true,
            CpuPrefill::Chunked(std::num::NonZeroUsize::new(128).unwrap()),
            200
        ),
        128
    );
    assert_eq!(
        resident_prefill_width(Backend::Cpu, true, CpuPrefill::SinglePrompt, 65),
        65
    );
}
