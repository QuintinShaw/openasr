use super::*;

#[test]
fn planned_capacity_keeps_logical_and_resident_spans_distinct() {
    let capacity = LlmKvCacheCapacity::new(1_290, 2_367).expect("capacity");
    assert_eq!(capacity.logical_positions(), 1_290);
    assert_eq!(capacity.resident_positions(), 2_367);
    assert_eq!(
        capacity
            .validate_measured_logical_positions(1_289)
            .expect_err("runtime/planner drift must fail closed"),
        LlmKvCacheCapacityError::LogicalPositionMismatch {
            planned_positions: 1_290,
            measured_positions: 1_289,
        }
    );
}

#[test]
fn planned_capacity_rejects_resident_span_below_logical_span() {
    assert_eq!(
        LlmKvCacheCapacity::new(2_367, 1_290).expect_err("reserve below logical must fail"),
        LlmKvCacheCapacityError::ResidentDoesNotCoverLogical {
            logical_positions: 2_367,
            resident_positions: 1_290,
        }
    );
}

#[test]
fn planned_capacity_requires_request_plan() {
    assert_eq!(
        LlmKvCacheCapacity::from_decoder_state(
            &crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            "qwen3.decoder.self_kv",
        )
        .expect_err("causal runtime must not invent a fallback capacity"),
        LlmKvCacheCapacityError::DecoderStateNotPlanned,
    );
}
