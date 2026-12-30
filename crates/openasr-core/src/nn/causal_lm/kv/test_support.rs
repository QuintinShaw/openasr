use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Qwen3AsrLayerKvCacheSnapshot {
    pub written_positions: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub element_type: GgmlKvElementType,
}

impl Qwen3AsrHostKvCacheOwner {
    /// Allocate a second admitted owner and copy one written prefix from an
    /// existing owner. The source remains charged while the destination is
    /// pending/committed, so the broker accounts for the real fork peak.
    pub(crate) fn try_fork_prefix(
        resource_id: &'static str,
        source: &Self,
        written_positions: usize,
        max_positions: usize,
    ) -> Result<Self, String> {
        let first = source
            .first()
            .ok_or_else(|| "qwen-shaped host KV fork requires at least one layer".to_string())?;
        if source.iter().any(|layer| {
            layer.kv_heads != first.kv_heads
                || layer.head_dim != first.head_dim
                || layer.element_type != first.element_type
                || layer.written_positions < written_positions
        }) {
            return Err("qwen-shaped host KV fork source geometry/prefix mismatch".to_string());
        }
        if max_positions == 0 {
            return Err("qwen-shaped host KV fork max_positions must be positive".to_string());
        }
        let quoted_bytes = qwen_host_kv_quoted_bytes(
            source.len(),
            max_positions,
            first.kv_heads,
            first.head_dim,
            first.element_type,
        )?;
        let quote = SystemMemoryAllocationQuote::new(resource_id, quoted_bytes, quoted_bytes)
            .map_err(|error| error.to_string())?;
        let owner = SystemMemoryOwner::try_allocate(quote, || {
            let mut layers = Vec::new();
            layers.try_reserve_exact(source.len()).map_err(|error| {
                host_kv_allocation_failure(format!(
                    "qwen-shaped host KV fork layer table allocation failed: {error}"
                ))
            })?;
            for layer in source.iter() {
                layers.push(layer.fork_prefix_for_owner(written_positions, max_positions)?);
            }
            let actual_bytes = qwen_host_kv_actual_capacity_bytes(&layers, layers.capacity())?;
            Ok(SystemMemoryAllocationOutcome::new(
                layers,
                actual_bytes,
                actual_bytes,
            ))
        })
        .map_err(|error| error.to_string())?;
        Ok(Self(owner))
    }

    /// Copy a written prefix between two already-admitted, materialized owners
    /// without allocating. Long-lived session scratch can therefore reuse its
    /// stable envelope while a separate prefix-cache owner remains intact.
    pub(crate) fn replace_prefix_from(
        &mut self,
        source: &Self,
        written_positions: usize,
    ) -> Result<(), String> {
        if self.len() != source.len() || self.is_empty() {
            return Err(format!(
                "qwen-shaped host KV prefix copy layer mismatch: destination={} source={}",
                self.len(),
                source.len()
            ));
        }
        for (destination, source) in self.iter().zip(source.iter()) {
            destination.validate_prefix_copy_from(source, written_positions)?;
        }
        for (destination, source) in self.iter_mut().zip(source.iter()) {
            destination.copy_prefix_from_for_owner(source, written_positions)?;
        }
        Ok(())
    }

    pub(crate) fn has_materialized_payload(&self) -> bool {
        self.iter()
            .all(Qwen3AsrLayerKvCacheState::has_materialized_storage)
    }
}

impl Qwen3AsrLayerKvCacheState {
    /// Host-F32 convenience constructor for tests and F32-pinned harnesses.
    /// Production whole-decoder paths use [`Self::new_with_element_type`] with
    /// the resolved `kv_cache_spec().host` so Q8 and F32 stay aligned.
    pub(crate) fn new(max_positions: usize, kv_heads: usize, head_dim: usize) -> Self {
        Self::new_with_element_type(max_positions, kv_heads, head_dim, GgmlKvElementType::F32)
            .expect("f32 host KV geometry is always valid")
    }

    fn has_materialized_storage(&self) -> bool {
        !self.keys.is_empty() && !self.values.is_empty()
    }

    pub(crate) fn written_positions(&self) -> usize {
        self.written_positions
    }

    pub(crate) fn truncate_written_positions(
        &mut self,
        written_positions: usize,
    ) -> Result<(), String> {
        if written_positions > self.written_positions {
            return Err(format!(
                "qwen3-asr kv-cache truncate target {written_positions} exceeds written_positions={}",
                self.written_positions
            ));
        }
        self.written_positions = written_positions;
        Ok(())
    }

    pub(crate) fn fork_prefix(
        &self,
        written_positions: usize,
        max_positions: usize,
    ) -> Result<Self, String> {
        if crate::models::native_execution_services::current_native_execution_scope_id().is_some() {
            return Err(host_kv_allocation_failure(
                "qwen-shaped host KV fork attempted without an admitted owner transaction"
                    .to_string(),
            ));
        }
        self.fork_prefix_for_owner(written_positions, max_positions)
    }

    fn fork_prefix_for_owner(
        &self,
        written_positions: usize,
        max_positions: usize,
    ) -> Result<Self, String> {
        if written_positions > self.written_positions {
            return Err(format!(
                "qwen3-asr kv-cache fork target {written_positions} exceeds written_positions={}",
                self.written_positions
            ));
        }
        if max_positions < written_positions {
            return Err(format!(
                "qwen3-asr kv-cache fork max_positions={max_positions} is smaller than written_positions={written_positions}"
            ));
        }

        let mut forked = Self::new_with_element_type(
            max_positions,
            self.kv_heads,
            self.head_dim,
            self.element_type,
        )?;
        // An owner fork is a materialized host cache even when the copied
        // prefix is empty. Otherwise its first production write would need an
        // unadmitted lazy allocation after this transaction committed.
        forked.materialize_storage_for_owner()?;
        if written_positions == 0 {
            return Ok(forked);
        }
        match self.element_type {
            GgmlKvElementType::F32 => {
                let width = self.key_width();
                let old_expected_len = self
                    .max_positions
                    .checked_mul(width)
                    .ok_or_else(|| "qwen3-asr kv-cache fork old length overflowed".to_string())?;
                let keys = self.keys.f32_slice()?;
                let values = self.values.f32_slice()?;
                if keys.len() != old_expected_len || values.len() != old_expected_len {
                    return Err(format!(
                        "qwen3-asr kv-cache fork storage length mismatch: keys={} values={} expected={old_expected_len}",
                        keys.len(),
                        values.len()
                    ));
                }
                let new_keys = match &mut forked.keys {
                    HostKvStorage::F32(values) => values,
                    HostKvStorage::Q8(_) => unreachable!("f32 fork allocated q8 storage"),
                };
                Self::copy_history_prefix_to_span_f32(
                    keys,
                    new_keys,
                    self.max_positions,
                    max_positions,
                    self.kv_heads,
                    self.head_dim,
                    written_positions,
                )?;
                let new_values = match &mut forked.values {
                    HostKvStorage::F32(values) => values,
                    HostKvStorage::Q8(_) => unreachable!("f32 fork allocated q8 storage"),
                };
                Self::copy_history_prefix_to_span_f32(
                    values,
                    new_values,
                    self.max_positions,
                    max_positions,
                    self.kv_heads,
                    self.head_dim,
                    written_positions,
                )?;
            }
            GgmlKvElementType::Q8_0 => {
                let row_nbytes = self.element_type.row_nbytes(self.head_dim)?;
                let old_expected_len = self
                    .max_positions
                    .checked_mul(self.kv_heads)
                    .and_then(|n| n.checked_mul(row_nbytes))
                    .ok_or_else(|| {
                        "qwen3-asr kv-cache fork old q8 length overflowed".to_string()
                    })?;
                let keys = self.keys.q8_slice()?;
                let values = self.values.q8_slice()?;
                if keys.len() != old_expected_len || values.len() != old_expected_len {
                    return Err(format!(
                        "qwen3-asr kv-cache fork q8 storage length mismatch: keys={} values={} expected={old_expected_len}",
                        keys.len(),
                        values.len()
                    ));
                }
                let new_keys = match &mut forked.keys {
                    HostKvStorage::Q8(values) => values,
                    HostKvStorage::F32(_) => unreachable!("q8 fork allocated f32 storage"),
                };
                Self::copy_history_prefix_to_span_bytes(
                    keys,
                    new_keys,
                    self.max_positions,
                    max_positions,
                    self.kv_heads,
                    row_nbytes,
                    written_positions,
                )?;
                let new_values = match &mut forked.values {
                    HostKvStorage::Q8(values) => values,
                    HostKvStorage::F32(_) => unreachable!("q8 fork allocated f32 storage"),
                };
                Self::copy_history_prefix_to_span_bytes(
                    values,
                    new_values,
                    self.max_positions,
                    max_positions,
                    self.kv_heads,
                    row_nbytes,
                    written_positions,
                )?;
            }
            GgmlKvElementType::F16 => unreachable!("host KV rejects f16"),
        }
        forked.written_positions = written_positions;
        Ok(forked)
    }

    fn validate_prefix_copy_from(
        &self,
        source: &Self,
        written_positions: usize,
    ) -> Result<(), String> {
        if self.kv_heads != source.kv_heads
            || self.head_dim != source.head_dim
            || self.element_type != source.element_type
        {
            return Err("qwen-shaped host KV prefix copy geometry mismatch".to_string());
        }
        if written_positions > source.written_positions || written_positions > self.max_positions {
            return Err(format!(
                "qwen-shaped host KV prefix copy span {written_positions} exceeds source written={} or destination max={}",
                source.written_positions, self.max_positions
            ));
        }
        let source_expected = source.storage_len()?;
        let destination_expected = self.storage_len()?;
        match (&self.keys, &self.values, &source.keys, &source.values) {
            (
                HostKvStorage::F32(destination_keys),
                HostKvStorage::F32(destination_values),
                HostKvStorage::F32(source_keys),
                HostKvStorage::F32(source_values),
            ) if destination_keys.len() == destination_expected
                && destination_values.len() == destination_expected
                && source_keys.len() == source_expected
                && source_values.len() == source_expected => {}
            (
                HostKvStorage::Q8(destination_keys),
                HostKvStorage::Q8(destination_values),
                HostKvStorage::Q8(source_keys),
                HostKvStorage::Q8(source_values),
            ) if destination_keys.len() == destination_expected
                && destination_values.len() == destination_expected
                && source_keys.len() == source_expected
                && source_values.len() == source_expected => {}
            _ => {
                return Err(
                    "qwen-shaped host KV prefix copy requires fully materialized matching storage"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    fn copy_prefix_from_for_owner(
        &mut self,
        source: &Self,
        written_positions: usize,
    ) -> Result<(), String> {
        self.validate_prefix_copy_from(source, written_positions)?;
        match self.element_type {
            GgmlKvElementType::F32 => {
                let source_keys = source.keys.f32_slice()?;
                let source_values = source.values.f32_slice()?;
                let destination_keys = match &mut self.keys {
                    HostKvStorage::F32(values) => values,
                    HostKvStorage::Q8(_) => unreachable!("validated f32 destination became q8"),
                };
                Self::copy_history_prefix_to_span_f32(
                    source_keys,
                    destination_keys,
                    source.max_positions,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    written_positions,
                )?;
                let destination_values = match &mut self.values {
                    HostKvStorage::F32(values) => values,
                    HostKvStorage::Q8(_) => unreachable!("validated f32 destination became q8"),
                };
                Self::copy_history_prefix_to_span_f32(
                    source_values,
                    destination_values,
                    source.max_positions,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    written_positions,
                )?;
            }
            GgmlKvElementType::Q8_0 => {
                let row_nbytes = self.element_type.row_nbytes(self.head_dim)?;
                let source_keys = source.keys.q8_slice()?;
                let source_values = source.values.q8_slice()?;
                let destination_keys = match &mut self.keys {
                    HostKvStorage::Q8(values) => values,
                    HostKvStorage::F32(_) => unreachable!("validated q8 destination became f32"),
                };
                Self::copy_history_prefix_to_span_bytes(
                    source_keys,
                    destination_keys,
                    source.max_positions,
                    self.max_positions,
                    self.kv_heads,
                    row_nbytes,
                    written_positions,
                )?;
                let destination_values = match &mut self.values {
                    HostKvStorage::Q8(values) => values,
                    HostKvStorage::F32(_) => unreachable!("validated q8 destination became f32"),
                };
                Self::copy_history_prefix_to_span_bytes(
                    source_values,
                    destination_values,
                    source.max_positions,
                    self.max_positions,
                    self.kv_heads,
                    row_nbytes,
                    written_positions,
                )?;
            }
            GgmlKvElementType::F16 => unreachable!("host KV rejects f16"),
        }
        self.written_positions = written_positions;
        Ok(())
    }

    fn storage_len(&self) -> Result<usize, String> {
        match self.element_type {
            GgmlKvElementType::F32 => self
                .max_positions
                .checked_mul(self.key_width())
                .ok_or_else(|| "qwen-shaped host KV f32 storage length overflowed".to_string()),
            GgmlKvElementType::Q8_0 => {
                let row_bytes = self.element_type.row_nbytes(self.head_dim)?;
                self.max_positions
                    .checked_mul(self.kv_heads)
                    .and_then(|positions| positions.checked_mul(row_bytes))
                    .ok_or_else(|| "qwen-shaped host KV q8 storage length overflowed".to_string())
            }
            GgmlKvElementType::F16 => {
                Err("host KV storage length does not support f16".to_string())
            }
        }
    }

    pub(crate) fn resize_max_positions(&mut self, new_max_positions: usize) -> Result<(), String> {
        if new_max_positions == self.max_positions {
            return Ok(());
        }
        if new_max_positions < self.written_positions {
            return Err(format!(
                "qwen3-asr kv-cache resize target {new_max_positions} is smaller than written_positions={}",
                self.written_positions
            ));
        }
        if self.keys.is_empty() && self.values.is_empty() {
            self.max_positions = new_max_positions;
            return Ok(());
        }
        if crate::models::native_execution_services::current_native_execution_scope_id().is_some() {
            return Err(host_kv_allocation_failure(
                "qwen-shaped host KV resize attempted without an admitted owner replacement"
                    .to_string(),
            ));
        }

        match self.element_type {
            GgmlKvElementType::F32 => {
                let width = self.key_width();
                let old_expected_len = self
                    .max_positions
                    .checked_mul(width)
                    .ok_or_else(|| "qwen3-asr kv-cache resize old length overflowed".to_string())?;
                let keys = self.keys.f32_slice()?.to_vec();
                let values = self.values.f32_slice()?.to_vec();
                if keys.len() != old_expected_len || values.len() != old_expected_len {
                    return Err(format!(
                        "qwen3-asr kv-cache resize storage length mismatch: keys={} values={} expected={old_expected_len}",
                        keys.len(),
                        values.len()
                    ));
                }
                let new_len = new_max_positions
                    .checked_mul(width)
                    .ok_or_else(|| "qwen3-asr kv-cache resize new length overflowed".to_string())?;
                let mut new_keys = vec![0.0; new_len];
                let mut new_values = vec![0.0; new_len];
                Self::copy_history_prefix_to_span_f32(
                    &keys,
                    &mut new_keys,
                    self.max_positions,
                    new_max_positions,
                    self.kv_heads,
                    self.head_dim,
                    self.written_positions,
                )?;
                Self::copy_history_prefix_to_span_f32(
                    &values,
                    &mut new_values,
                    self.max_positions,
                    new_max_positions,
                    self.kv_heads,
                    self.head_dim,
                    self.written_positions,
                )?;
                self.max_positions = new_max_positions;
                self.keys = HostKvStorage::F32(new_keys);
                self.values = HostKvStorage::F32(new_values);
            }
            GgmlKvElementType::Q8_0 => {
                let row_nbytes = self.element_type.row_nbytes(self.head_dim)?;
                let old_expected_len = self
                    .max_positions
                    .checked_mul(self.kv_heads)
                    .and_then(|n| n.checked_mul(row_nbytes))
                    .ok_or_else(|| {
                        "qwen3-asr kv-cache resize old q8 length overflowed".to_string()
                    })?;
                let keys = self.keys.q8_slice()?.to_vec();
                let values = self.values.q8_slice()?.to_vec();
                if keys.len() != old_expected_len || values.len() != old_expected_len {
                    return Err(format!(
                        "qwen3-asr kv-cache resize q8 storage length mismatch: keys={} values={} expected={old_expected_len}",
                        keys.len(),
                        values.len()
                    ));
                }
                let new_len = new_max_positions
                    .checked_mul(self.kv_heads)
                    .and_then(|n| n.checked_mul(row_nbytes))
                    .ok_or_else(|| {
                        "qwen3-asr kv-cache resize new q8 length overflowed".to_string()
                    })?;
                let mut new_keys = vec![0_u8; new_len];
                let mut new_values = vec![0_u8; new_len];
                Self::copy_history_prefix_to_span_bytes(
                    &keys,
                    &mut new_keys,
                    self.max_positions,
                    new_max_positions,
                    self.kv_heads,
                    row_nbytes,
                    self.written_positions,
                )?;
                Self::copy_history_prefix_to_span_bytes(
                    &values,
                    &mut new_values,
                    self.max_positions,
                    new_max_positions,
                    self.kv_heads,
                    row_nbytes,
                    self.written_positions,
                )?;
                self.max_positions = new_max_positions;
                self.keys = HostKvStorage::Q8(new_keys);
                self.values = HostKvStorage::Q8(new_values);
            }
            GgmlKvElementType::F16 => unreachable!("host KV rejects f16"),
        }
        Ok(())
    }

    pub(crate) fn snapshot_written(&self) -> Result<Qwen3AsrLayerKvCacheSnapshot, String> {
        Ok(Qwen3AsrLayerKvCacheSnapshot {
            written_positions: self.written_positions,
            key_width: self.key_width(),
            value_width: self.value_width(),
            element_type: self.element_type,
        })
    }

    fn copy_history_prefix_to_span_f32(
        source: &[f32],
        target: &mut [f32],
        old_max_positions: usize,
        new_max_positions: usize,
        kv_heads: usize,
        head_dim: usize,
        written_positions: usize,
    ) -> Result<(), String> {
        let prefix_len = written_positions
            .checked_mul(head_dim)
            .ok_or_else(|| "qwen3-asr kv-cache resize prefix length overflowed".to_string())?;
        for kv_head in 0..kv_heads {
            let source_start = kv_head
                .checked_mul(old_max_positions)
                .and_then(|base| base.checked_mul(head_dim))
                .ok_or_else(|| {
                    "qwen3-asr kv-cache resize source indexing overflowed".to_string()
                })?;
            let source_end = source_start.checked_add(prefix_len).ok_or_else(|| {
                "qwen3-asr kv-cache resize source indexing overflowed".to_string()
            })?;
            let target_start = kv_head
                .checked_mul(new_max_positions)
                .and_then(|base| base.checked_mul(head_dim))
                .ok_or_else(|| {
                    "qwen3-asr kv-cache resize target indexing overflowed".to_string()
                })?;
            let target_end = target_start.checked_add(prefix_len).ok_or_else(|| {
                "qwen3-asr kv-cache resize target indexing overflowed".to_string()
            })?;
            target[target_start..target_end].copy_from_slice(&source[source_start..source_end]);
        }
        Ok(())
    }

    fn copy_history_prefix_to_span_bytes(
        source: &[u8],
        target: &mut [u8],
        old_max_positions: usize,
        new_max_positions: usize,
        kv_heads: usize,
        row_nbytes: usize,
        written_positions: usize,
    ) -> Result<(), String> {
        let prefix_len = written_positions
            .checked_mul(row_nbytes)
            .ok_or_else(|| "qwen3-asr kv-cache q8 resize prefix length overflowed".to_string())?;
        for kv_head in 0..kv_heads {
            let source_start = kv_head
                .checked_mul(old_max_positions)
                .and_then(|base| base.checked_mul(row_nbytes))
                .ok_or_else(|| {
                    "qwen3-asr kv-cache q8 resize source indexing overflowed".to_string()
                })?;
            let source_end = source_start.checked_add(prefix_len).ok_or_else(|| {
                "qwen3-asr kv-cache q8 resize source indexing overflowed".to_string()
            })?;
            let target_start = kv_head
                .checked_mul(new_max_positions)
                .and_then(|base| base.checked_mul(row_nbytes))
                .ok_or_else(|| {
                    "qwen3-asr kv-cache q8 resize target indexing overflowed".to_string()
                })?;
            let target_end = target_start.checked_add(prefix_len).ok_or_else(|| {
                "qwen3-asr kv-cache q8 resize target indexing overflowed".to_string()
            })?;
            target[target_start..target_end].copy_from_slice(&source[source_start..source_end]);
        }
        Ok(())
    }
}
