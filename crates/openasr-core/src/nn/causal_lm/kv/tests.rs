use super::test_support::Qwen3AsrLayerKvCacheSnapshot;
use super::*;
use crate::ggml_runtime::dequantize_q8_0_rows;

#[test]
fn resident_only_owner_has_no_host_payload_or_system_memory_charge() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope = crate::models::native_execution_services::install_native_execution_services(
        services.as_ref(),
    );
    let capacity = Qwen3AsrKvCacheCapacity::new(4, 8).unwrap();
    let owner = Qwen3AsrHostKvCacheOwner::try_new(
        "test.qwen.resident-only",
        2,
        capacity,
        2,
        32,
        GgmlKvElementType::F32,
        Qwen3AsrHostKvMode::ResidentOnly,
    )
    .unwrap();
    assert!(!owner.has_materialized_payload());
    assert_eq!(
        services
            .memory_broker()
            .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
            .committed_bytes,
        0
    );
}

#[test]
fn materialized_owner_commits_actual_vec_capacities_until_drop() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope = crate::models::native_execution_services::install_native_execution_services(
        services.as_ref(),
    );
    let capacity = Qwen3AsrKvCacheCapacity::new(4, 8).unwrap();
    let owner = Qwen3AsrHostKvCacheOwner::try_new(
        "test.qwen.materialized",
        2,
        capacity,
        2,
        32,
        GgmlKvElementType::F32,
        Qwen3AsrHostKvMode::Materialized,
    )
    .unwrap();
    assert!(owner.has_materialized_payload());
    let actual = qwen_host_kv_actual_capacity_bytes(&owner, owner.capacity()).unwrap();
    assert_eq!(
        services
            .memory_broker()
            .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
            .committed_bytes,
        actual
    );
    drop(owner);
    assert_eq!(
        services
            .memory_broker()
            .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
            .committed_bytes,
        0
    );
}

#[test]
fn admitted_owner_fork_accounts_for_overlap_and_preserves_prefix() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope = crate::models::native_execution_services::install_native_execution_services(
        services.as_ref(),
    );
    let capacity = Qwen3AsrKvCacheCapacity::new(4, 4).unwrap();
    let mut source = Qwen3AsrHostKvCacheOwner::try_new(
        "test.qwen.fork-source",
        1,
        capacity,
        2,
        2,
        GgmlKvElementType::F32,
        Qwen3AsrHostKvMode::Materialized,
    )
    .unwrap();
    source[0]
        .write(0, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0])
        .unwrap();
    source[0]
        .write(1, &[5.0, 6.0, 7.0, 8.0], &[50.0, 60.0, 70.0, 80.0])
        .unwrap();
    let source_bytes = qwen_host_kv_actual_capacity_bytes(&source, source.capacity()).unwrap();

    let fork =
        Qwen3AsrHostKvCacheOwner::try_fork_prefix("test.qwen.fork-destination", &source, 2, 6)
            .unwrap();
    let fork_bytes = qwen_host_kv_actual_capacity_bytes(&fork, fork.capacity()).unwrap();
    assert_eq!(
        services
            .memory_broker()
            .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
            .committed_bytes,
        source_bytes + fork_bytes
    );
    let history = fork[0].full_history_storage().unwrap();
    assert_eq!(history.written_positions, 2);
    assert_eq!(
        history.keys_f32.unwrap(),
        &[
            1.0, 2.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 7.0, 8.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
    );

    drop(fork);
    assert_eq!(
        services
            .memory_broker()
            .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
            .committed_bytes,
        source_bytes
    );
}

#[test]
fn admitted_owner_reuses_destination_capacity_for_prefix_copy() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope = crate::models::native_execution_services::install_native_execution_services(
        services.as_ref(),
    );
    let mut source = Qwen3AsrHostKvCacheOwner::try_new(
        "test.qwen.copy-source",
        1,
        Qwen3AsrKvCacheCapacity::new(4, 4).unwrap(),
        1,
        2,
        GgmlKvElementType::F32,
        Qwen3AsrHostKvMode::Materialized,
    )
    .unwrap();
    source[0].write(0, &[1.0, 2.0], &[10.0, 20.0]).unwrap();
    source[0].write(1, &[3.0, 4.0], &[30.0, 40.0]).unwrap();
    let mut destination = Qwen3AsrHostKvCacheOwner::try_new(
        "test.qwen.copy-destination",
        1,
        Qwen3AsrKvCacheCapacity::new(6, 6).unwrap(),
        1,
        2,
        GgmlKvElementType::F32,
        Qwen3AsrHostKvMode::Materialized,
    )
    .unwrap();
    let committed_before = services
        .memory_broker()
        .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
        .committed_bytes;

    destination.replace_prefix_from(&source, 2).unwrap();

    assert_eq!(
        services
            .memory_broker()
            .usage(&crate::device::execution_memory::MemoryDomainKey::SystemMemory)
            .committed_bytes,
        committed_before
    );
    let history = destination[0].full_history_storage().unwrap();
    assert_eq!(history.written_positions, 2);
    assert_eq!(
        history.keys_f32.unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn production_scope_rejects_unadmitted_lazy_host_kv_allocation() {
    let services = crate::models::native_execution_services::test_native_execution_services();
    let _scope = crate::models::native_execution_services::install_native_execution_services(
        services.as_ref(),
    );
    let mut cache = Qwen3AsrLayerKvCacheState::new(2, 1, 32);
    let row = vec![0.0_f32; 32];
    let error = cache.write(0, &row, &row).unwrap_err();
    assert!(error.contains("admitted Qwen3AsrHostKvCacheOwner"));
}

#[test]
fn planned_capacity_keeps_logical_and_resident_spans_distinct() {
    let capacity = Qwen3AsrKvCacheCapacity::new(1_290, 2_367).expect("capacity");
    assert_eq!(capacity.logical_positions(), 1_290);
    assert_eq!(capacity.resident_positions(), 2_367);
    assert_eq!(
        capacity
            .validate_measured_logical_positions(1_289)
            .expect_err("runtime/planner drift must fail closed"),
        Qwen3AsrKvCacheCapacityError::LogicalPositionMismatch {
            planned_positions: 1_290,
            measured_positions: 1_289,
        }
    );
}

#[test]
fn planned_capacity_rejects_resident_span_below_logical_span() {
    assert_eq!(
        Qwen3AsrKvCacheCapacity::new(2_367, 1_290).expect_err("reserve below logical must fail"),
        Qwen3AsrKvCacheCapacityError::ResidentDoesNotCoverLogical {
            logical_positions: 2_367,
            resident_positions: 1_290,
        }
    );
}

#[test]
fn planned_capacity_requires_request_plan() {
    assert_eq!(
        Qwen3AsrKvCacheCapacity::from_decoder_state(
            &crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            "qwen3.decoder.self_kv",
        )
        .expect_err("causal runtime must not invent a fallback capacity"),
        Qwen3AsrKvCacheCapacityError::DecoderStateNotPlanned,
    );
}

#[test]
fn host_kv_cache_tracks_written_prefix() {
    let mut cache = Qwen3AsrLayerKvCacheState::new(8, 1, 2);
    cache
        .write(0, &[0.1, 0.2], &[0.3, 0.4])
        .expect("write row 0");
    cache
        .write(1, &[0.5, 0.6], &[0.7, 0.8])
        .expect("write row 1");

    let snapshot = cache.snapshot_written().expect("snapshot");
    assert_eq!(
        snapshot,
        Qwen3AsrLayerKvCacheSnapshot {
            written_positions: 2,
            key_width: 2,
            value_width: 2,
            element_type: GgmlKvElementType::F32,
        }
    );
}

#[test]
fn host_kv_cache_resize_preserves_written_head_major_prefix() {
    let mut cache = Qwen3AsrLayerKvCacheState::new(3, 2, 2);
    cache
        .write(0, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0])
        .expect("row 0");
    cache
        .write(1, &[5.0, 6.0, 7.0, 8.0], &[50.0, 60.0, 70.0, 80.0])
        .expect("row 1");

    cache.resize_max_positions(5).expect("resize");

    let history = cache.full_history_storage().expect("history");
    assert_eq!(history.max_positions, 5);
    assert_eq!(history.written_positions, 2);
    assert_eq!(
        history.keys_f32.expect("f32 keys"),
        &[
            1.0, 2.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
            3.0, 4.0, 7.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ]
    );
    assert_eq!(
        history.values_f32.expect("f32 values"),
        &[
            10.0, 20.0, 50.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
            30.0, 40.0, 70.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ]
    );
}

#[test]
fn host_kv_cache_forks_and_truncates_written_prefix() {
    let mut cache = Qwen3AsrLayerKvCacheState::new(4, 2, 2);
    cache
        .write(0, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0])
        .expect("row 0");
    cache
        .write(1, &[5.0, 6.0, 7.0, 8.0], &[50.0, 60.0, 70.0, 80.0])
        .expect("row 1");
    cache
        .write(2, &[9.0, 10.0, 11.0, 12.0], &[90.0, 100.0, 110.0, 120.0])
        .expect("row 2");

    let fork = cache.fork_prefix(2, 5).expect("fork prefix");
    let history = fork.full_history_storage().expect("history");
    assert_eq!(history.max_positions, 5);
    assert_eq!(history.written_positions, 2);
    assert_eq!(
        history.keys_f32.expect("f32 keys"),
        &[
            1.0, 2.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
            3.0, 4.0, 7.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ]
    );

    cache.truncate_written_positions(1).expect("truncate");
    assert_eq!(cache.written_positions(), 1);
    assert!(cache.truncate_written_positions(2).is_err());
}

#[test]
fn host_q8_kv_cache_write_resize_fork_preserve_logical_prefix() {
    let head_dim = 32;
    let mut cache =
        Qwen3AsrLayerKvCacheState::new_with_element_type(3, 2, head_dim, GgmlKvElementType::Q8_0)
            .expect("q8 cache");
    let mut row0 = vec![0.0_f32; head_dim * 2];
    let mut row1 = vec![0.0_f32; head_dim * 2];
    for i in 0..head_dim {
        row0[i] = (i as f32) * 0.01;
        row0[head_dim + i] = (i as f32) * -0.01;
        row1[i] = 0.5 + (i as f32) * 0.01;
        row1[head_dim + i] = -0.5 - (i as f32) * 0.01;
    }
    cache.write(0, &row0, &row0).expect("row0");
    cache.write(1, &row1, &row1).expect("row1");
    cache.resize_max_positions(5).expect("resize");
    let fork = cache.fork_prefix(2, 6).expect("fork");
    assert_eq!(fork.written_positions(), 2);
    assert_eq!(fork.max_positions(), 6);
    assert_eq!(fork.element_type(), GgmlKvElementType::Q8_0);

    let history = fork.full_history_storage().expect("history");
    let keys = history.keys_q8.expect("q8 keys");
    let row_nbytes = GgmlKvElementType::Q8_0.row_nbytes(head_dim).expect("row");
    for (position, row) in [row0.as_slice(), row1.as_slice()].into_iter().enumerate() {
        for (head, values) in row.chunks_exact(head_dim).enumerate() {
            let reference = GgmlKvElementType::Q8_0
                .quantize_rows_from_f32(values, head_dim, 1)
                .unwrap();
            let start = (head * fork.max_positions() + position) * row_nbytes;
            assert_eq!(&keys[start..start + row_nbytes], reference);
        }
    }
    // Dequantize head0 position0 and compare to source within q8 tolerance.
    let packed0 = &keys[0..row_nbytes];
    let restored = dequantize_q8_0_rows(packed0, head_dim, 1).expect("dequant");
    let mut max_abs = 0.0_f32;
    for (a, b) in row0[..head_dim].iter().zip(restored.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    assert!(max_abs < 0.05, "q8 host roundtrip max abs {max_abs}");
}

#[test]
fn host_q8_kv_cache_rejects_misaligned_head_dim() {
    let err = Qwen3AsrLayerKvCacheState::new_with_element_type(4, 1, 30, GgmlKvElementType::Q8_0)
        .expect_err("head_dim 30 must fail");
    assert!(err.contains("block_size"), "{err}");
}
