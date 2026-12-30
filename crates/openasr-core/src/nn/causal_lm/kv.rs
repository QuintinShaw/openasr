use std::ops::{Deref, DerefMut};

use crate::ggml_runtime::{
    GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuTensor, GgmlKvElementType,
};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryOwner,
};

fn host_kv_allocation_failure(detail: String) -> String {
    crate::models::native_execution_services::record_current_execution_candidate_failure(
        crate::device::execution_policy::ExecutionCandidateFailure::capacity(
            "decoder_host_state_allocate",
            detail.clone(),
        ),
    );
    detail
}

/// Validated logical and resident position spans for one Qwen-shaped causal
/// decoder invocation.
///
/// The two numbers are intentionally carried as one typed value so a caller
/// cannot accidentally size host history to the session reserve, or size a
/// reusable device graph to the current chunk. `logical_positions` is the
/// exact physical greedy-write span for this invocation: `P + G - 1` for a
/// non-empty generation budget, because the final sampled token is returned
/// rather than fed back into the decoder. The semantic `P + G` context limit is
/// validated separately. `resident_positions` is the stable physical-write
/// envelope shared by every legal chunk in the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Qwen3AsrKvCacheCapacity {
    logical_positions: usize,
    resident_positions: usize,
}

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub(crate) enum Qwen3AsrKvCacheCapacityError {
    #[error("causal decoder request carries no planned persistent state")]
    DecoderStateNotPlanned,
    #[error("causal decoder state axis '{state}' is invalid: {source}")]
    InvalidStateAxis {
        state: &'static str,
        #[source]
        source: crate::capacity::topology::TopologyError,
    },
    #[error("causal decoder logical KV span must be positive")]
    ZeroLogicalPositions,
    #[error(
        "causal decoder resident KV span {resident_positions} does not cover logical span {logical_positions}"
    )]
    ResidentDoesNotCoverLogical {
        logical_positions: usize,
        resident_positions: usize,
    },
    #[error(
        "causal decoder runtime measured {measured_positions} KV positions, but the planner proved {planned_positions}"
    )]
    LogicalPositionMismatch {
        planned_positions: usize,
        measured_positions: usize,
    },
}

impl Qwen3AsrKvCacheCapacity {
    pub(crate) fn from_decoder_state(
        state: &crate::models::ggml_asr_executor::GgmlAsrDecoderState,
        state_id: &'static str,
    ) -> Result<Self, Qwen3AsrKvCacheCapacityError> {
        let crate::models::ggml_asr_executor::GgmlAsrDecoderState::Planned(plan) = state else {
            return Err(Qwen3AsrKvCacheCapacityError::DecoderStateNotPlanned);
        };
        let axis = plan
            .position_axis(
                state_id,
                crate::capacity::topology::StateKind::SelfAttentionKv,
            )
            .map_err(|source| Qwen3AsrKvCacheCapacityError::InvalidStateAxis {
                state: state_id,
                source,
            })?;
        Self::new(axis.logical_positions, axis.resident_positions)
    }

    pub(crate) fn new(
        logical_positions: usize,
        resident_positions: usize,
    ) -> Result<Self, Qwen3AsrKvCacheCapacityError> {
        if logical_positions == 0 {
            return Err(Qwen3AsrKvCacheCapacityError::ZeroLogicalPositions);
        }
        if resident_positions < logical_positions {
            return Err(Qwen3AsrKvCacheCapacityError::ResidentDoesNotCoverLogical {
                logical_positions,
                resident_positions,
            });
        }
        Ok(Self {
            logical_positions,
            resident_positions,
        })
    }

    pub(crate) const fn logical_positions(self) -> usize {
        self.logical_positions
    }

    pub(crate) const fn resident_positions(self) -> usize {
        self.resident_positions
    }

    /// Cross-check the planner against the real prompt and generation budget
    /// materialized by the executor. The planner is never allowed to silently
    /// replace runtime semantics, and the runtime is never allowed to fall
    /// back to a historical constant when the two drift.
    pub(crate) fn validate_measured_logical_positions(
        self,
        measured_positions: usize,
    ) -> Result<Self, Qwen3AsrKvCacheCapacityError> {
        if measured_positions != self.logical_positions {
            return Err(Qwen3AsrKvCacheCapacityError::LogicalPositionMismatch {
                planned_positions: self.logical_positions,
                measured_positions,
            });
        }
        Ok(self)
    }
}

/// Per-layer host KV cache shared by every Qwen-shaped decoder family.
///
/// Default storage is f32 (byte-identical to the historical path). Opt-in
/// `q8_0` stores native ggml q8_0 rows so host and resident paths share the
/// same packed layout without a full f32 staging buffer.
#[derive(Debug)]
pub(crate) struct Qwen3AsrLayerKvCacheState {
    max_positions: usize,
    kv_heads: usize,
    head_dim: usize,
    element_type: GgmlKvElementType,
    keys: HostKvStorage,
    values: HostKvStorage,
    written_positions: usize,
}

#[derive(Debug)]
enum HostKvStorage {
    F32(Vec<f32>),
    Q8(Vec<u8>),
}

impl HostKvStorage {
    fn empty(element_type: GgmlKvElementType) -> Self {
        match element_type {
            GgmlKvElementType::F32 => Self::F32(Vec::new()),
            GgmlKvElementType::Q8_0 => Self::Q8(Vec::new()),
            GgmlKvElementType::F16 => {
                // Host path never uses f16; resident path owns f16.
                Self::F32(Vec::new())
            }
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::F32(v) => v.is_empty(),
            Self::Q8(v) => v.is_empty(),
        }
    }

    fn f32_slice(&self) -> Result<&[f32], String> {
        match self {
            Self::F32(v) => Ok(v.as_slice()),
            Self::Q8(_) => Err("host kv storage is q8_0, not f32".to_string()),
        }
    }

    fn q8_slice(&self) -> Result<&[u8], String> {
        match self {
            Self::Q8(v) => Ok(v.as_slice()),
            Self::F32(_) => Err("host kv storage is f32, not q8_0".to_string()),
        }
    }
}

pub(crate) struct Qwen3AsrLayerKvCacheHistory<'a> {
    pub max_positions: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub written_positions: usize,
    #[cfg(test)]
    pub element_type: GgmlKvElementType,
    pub keys_f32: Option<&'a [f32]>,
    pub values_f32: Option<&'a [f32]>,
    pub keys_q8: Option<&'a [u8]>,
    pub values_q8: Option<&'a [u8]>,
}

/// Whether one Qwen-shaped execution route owns a Rust host KV payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qwen3AsrHostKvMode {
    /// CPU/growing-graph and serve-batch refill paths read and update host KV.
    Materialized,
    /// Single-sequence persistent graph reuse keeps K/V entirely resident.
    ResidentOnly,
}

/// One transactionally-admitted host-KV owner for every layer of a
/// Qwen-shaped decoder invocation.
///
/// A single owner/lease covers the complete batch of K/V Vec allocations; no
/// layer can commit independently and leave a partially-accounted decoder.
#[derive(Debug)]
pub(crate) struct Qwen3AsrHostKvCacheOwner(SystemMemoryOwner<Vec<Qwen3AsrLayerKvCacheState>>);

impl Qwen3AsrHostKvCacheOwner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        resource_id: &'static str,
        layer_count: usize,
        capacity: Qwen3AsrKvCacheCapacity,
        kv_heads: usize,
        head_dim: usize,
        element_type: GgmlKvElementType,
        mode: Qwen3AsrHostKvMode,
    ) -> Result<Self, String> {
        let logical_positions = capacity.logical_positions();
        match mode {
            Qwen3AsrHostKvMode::ResidentOnly => {
                let layers = build_empty_layers(
                    layer_count,
                    logical_positions,
                    kv_heads,
                    head_dim,
                    element_type,
                )?;
                Ok(Self(SystemMemoryOwner::without_allocation(layers)))
            }
            Qwen3AsrHostKvMode::Materialized => {
                let quoted_bytes = qwen_host_kv_quoted_bytes(
                    layer_count,
                    logical_positions,
                    kv_heads,
                    head_dim,
                    element_type,
                )?;
                let allocate_layers =
                    || -> Result<(Vec<Qwen3AsrLayerKvCacheState>, u64), String> {
                        let mut layers = build_empty_layers(
                            layer_count,
                            logical_positions,
                            kv_heads,
                            head_dim,
                            element_type,
                        )?;
                        for layer in &mut layers {
                            layer.materialize_storage_for_owner()?;
                        }
                        let actual_bytes =
                            qwen_host_kv_actual_capacity_bytes(&layers, layers.capacity())?;
                        Ok((layers, actual_bytes))
                    };
                let quote =
                    SystemMemoryAllocationQuote::new(resource_id, quoted_bytes, quoted_bytes)
                        .map_err(|error| error.to_string())?;
                let owner = SystemMemoryOwner::try_allocate(quote, || {
                    let (layers, actual_bytes) = allocate_layers()?;
                    Ok(SystemMemoryAllocationOutcome::new(
                        layers,
                        actual_bytes,
                        actual_bytes,
                    ))
                })
                .map_err(|error| error.to_string())?;
                Ok(Self(owner))
            }
        }
    }

    #[allow(dead_code)] // Reconciled by aggregate decoder owners.
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        qwen_host_kv_actual_capacity_bytes(&self.0, self.0.capacity())
    }
}

impl Deref for Qwen3AsrHostKvCacheOwner {
    type Target = Vec<Qwen3AsrLayerKvCacheState>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Qwen3AsrHostKvCacheOwner {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

fn build_empty_layers(
    layer_count: usize,
    max_positions: usize,
    kv_heads: usize,
    head_dim: usize,
    element_type: GgmlKvElementType,
) -> Result<Vec<Qwen3AsrLayerKvCacheState>, String> {
    let mut layers = Vec::new();
    layers.try_reserve_exact(layer_count).map_err(|error| {
        host_kv_allocation_failure(format!(
            "qwen-shaped host KV layer table allocation failed for {layer_count} layers: {error}"
        ))
    })?;
    for _ in 0..layer_count {
        layers.push(Qwen3AsrLayerKvCacheState::new_with_element_type(
            max_positions,
            kv_heads,
            head_dim,
            element_type,
        )?);
    }
    Ok(layers)
}

pub(crate) fn qwen_host_kv_quoted_bytes(
    layer_count: usize,
    max_positions: usize,
    kv_heads: usize,
    head_dim: usize,
    element_type: GgmlKvElementType,
) -> Result<u64, String> {
    let row_bytes = element_type.row_nbytes(head_dim)?;
    let payload = layer_count
        .checked_mul(2)
        .and_then(|value| value.checked_mul(max_positions))
        .and_then(|value| value.checked_mul(kv_heads))
        .and_then(|value| value.checked_mul(row_bytes))
        .ok_or_else(|| "qwen-shaped host KV quoted payload bytes overflowed".to_string())?;
    let table = layer_count
        .checked_mul(std::mem::size_of::<Qwen3AsrLayerKvCacheState>())
        .ok_or_else(|| "qwen-shaped host KV layer table bytes overflowed".to_string())?;
    u64::try_from(
        payload
            .checked_add(table)
            .ok_or_else(|| "qwen-shaped host KV quoted total bytes overflowed".to_string())?,
    )
    .map_err(|_| "qwen-shaped host KV quoted bytes exceed u64".to_string())
}

fn qwen_host_kv_actual_capacity_bytes(
    layers: &[Qwen3AsrLayerKvCacheState],
    layer_table_capacity: usize,
) -> Result<u64, String> {
    let table = layer_table_capacity
        .checked_mul(std::mem::size_of::<Qwen3AsrLayerKvCacheState>())
        .ok_or_else(|| "qwen-shaped host KV actual layer table bytes overflowed".to_string())?;
    let mut bytes = u64::try_from(table)
        .map_err(|_| "qwen-shaped host KV actual table bytes exceed u64".to_string())?;
    for layer in layers {
        bytes = bytes
            .checked_add(layer.storage_capacity_bytes()?)
            .ok_or_else(|| "qwen-shaped host KV actual capacity bytes overflowed".to_string())?;
    }
    Ok(bytes)
}

impl Qwen3AsrLayerKvCacheState {
    pub(crate) fn new_with_element_type(
        max_positions: usize,
        kv_heads: usize,
        head_dim: usize,
        element_type: GgmlKvElementType,
    ) -> Result<Self, String> {
        match element_type {
            GgmlKvElementType::F32 | GgmlKvElementType::Q8_0 => {}
            GgmlKvElementType::F16 => {
                return Err("host KV cache does not use f16 storage; use resident f16".to_string());
            }
        }
        element_type.validate_head_dim(head_dim)?;
        Ok(Self {
            max_positions,
            kv_heads,
            head_dim,
            element_type,
            keys: HostKvStorage::empty(element_type),
            values: HostKvStorage::empty(element_type),
            written_positions: 0,
        })
    }

    pub(crate) fn element_type(&self) -> GgmlKvElementType {
        self.element_type
    }

    fn materialize_storage_for_owner(&mut self) -> Result<(), String> {
        if self.keys.is_empty() {
            self.keys = self.allocate_storage()?;
        }
        if self.values.is_empty() {
            self.values = self.allocate_storage()?;
        }
        Ok(())
    }

    fn storage_capacity_bytes(&self) -> Result<u64, String> {
        fn bytes(storage: &HostKvStorage) -> Result<u64, String> {
            let bytes = match storage {
                HostKvStorage::F32(values) => {
                    values.capacity().checked_mul(std::mem::size_of::<f32>())
                }
                HostKvStorage::Q8(values) => Some(values.capacity()),
            }
            .ok_or_else(|| "qwen-shaped host KV Vec capacity bytes overflowed".to_string())?;
            u64::try_from(bytes)
                .map_err(|_| "qwen-shaped host KV Vec capacity exceeds u64".to_string())
        }
        bytes(&self.keys)?
            .checked_add(bytes(&self.values)?)
            .ok_or_else(|| "qwen-shaped host KV K/V capacity sum overflowed".to_string())
    }

    pub(crate) fn write(
        &mut self,
        position: usize,
        key: &[f32],
        value: &[f32],
    ) -> Result<(), String> {
        if key.is_empty() || value.is_empty() {
            return Err("qwen3-asr kv-cache write rejected empty key/value row".to_string());
        }
        if key.iter().any(|v| !v.is_finite()) || value.iter().any(|v| !v.is_finite()) {
            return Err("qwen3-asr kv-cache write rejected non-finite key/value row".to_string());
        }
        if position >= self.max_positions {
            return Err(format!(
                "qwen3-asr kv-cache write position {position} exceeds max_positions={}",
                self.max_positions
            ));
        }

        let key_width = self.key_width();
        let value_width = self.value_width();
        self.ensure_shape_initialized(key_width, value_width)?;
        if key.len() != key_width || value.len() != value_width {
            return Err(format!(
                "qwen3-asr kv-cache row width mismatch: key={} (expected {}), value={} (expected {})",
                key.len(),
                key_width,
                value.len(),
                value_width
            ));
        }

        match self.element_type {
            GgmlKvElementType::F32 => {
                let keys = match &mut self.keys {
                    HostKvStorage::F32(v) => v,
                    HostKvStorage::Q8(_) => unreachable!("f32 element type with q8 storage"),
                };
                let values = match &mut self.values {
                    HostKvStorage::F32(v) => v,
                    HostKvStorage::Q8(_) => unreachable!("f32 element type with q8 storage"),
                };
                Self::write_history_row_f32(
                    keys,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    position,
                    key,
                )?;
                Self::write_history_row_f32(
                    values,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    position,
                    value,
                )?;
            }
            GgmlKvElementType::Q8_0 => {
                let row_nbytes = self.element_type.row_nbytes(self.head_dim)?;
                let keys = match &mut self.keys {
                    HostKvStorage::Q8(v) => v,
                    HostKvStorage::F32(_) => unreachable!("q8 element type with f32 storage"),
                };
                let values = match &mut self.values {
                    HostKvStorage::Q8(v) => v,
                    HostKvStorage::F32(_) => unreachable!("q8 element type with f32 storage"),
                };
                Self::write_history_row_q8(
                    keys,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    row_nbytes,
                    position,
                    key,
                )?;
                Self::write_history_row_q8(
                    values,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    row_nbytes,
                    position,
                    value,
                )?;
            }
            GgmlKvElementType::F16 => unreachable!("host KV rejects f16"),
        }
        self.written_positions = self.written_positions.max(position.saturating_add(1));
        Ok(())
    }

    pub(crate) fn upload_history_prefix_to_graph<'a>(
        &self,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        key_history: GgmlCpuTensor<'a>,
        value_history: GgmlCpuTensor<'a>,
        token_count: usize,
        key_tensor_name: &'static str,
        value_tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        let kv_span = token_count
            .checked_add(1)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "qwen kv-cache upload total_tokens overflow",
            })?;
        self.upload_history_prefix_to_fixed_span_graph(
            graph,
            key_history,
            value_history,
            token_count,
            kv_span,
            key_tensor_name,
            value_tensor_name,
        )
    }

    pub(crate) fn upload_history_prefix_to_fixed_span_graph<'a>(
        &self,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        key_history: GgmlCpuTensor<'a>,
        value_history: GgmlCpuTensor<'a>,
        token_count: usize,
        kv_span: usize,
        key_tensor_name: &'static str,
        value_tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        if token_count == 0 {
            return Ok(());
        }
        if kv_span < token_count {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "qwen kv-cache upload fixed span smaller than prefix",
            });
        }
        if token_count > self.written_positions {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "qwen kv-cache upload requested unwritten prefix",
            });
        }

        match self.element_type {
            GgmlKvElementType::F32 => {
                let per_head_len = token_count.checked_mul(self.head_dim).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "qwen kv-cache upload prefix overflow",
                    },
                )?;
                let per_head_stride = kv_span.checked_mul(self.head_dim).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "qwen kv-cache upload stride overflow",
                    },
                )?;
                let keys =
                    self.keys
                        .f32_slice()
                        .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                            reason: "qwen kv-cache upload f32 storage missing",
                        })?;
                let values =
                    self.values
                        .f32_slice()
                        .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                            reason: "qwen kv-cache upload f32 storage missing",
                        })?;
                Self::upload_storage_prefix_f32(
                    keys,
                    graph,
                    key_history,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    per_head_len,
                    per_head_stride,
                    key_tensor_name,
                )?;
                Self::upload_storage_prefix_f32(
                    values,
                    graph,
                    value_history,
                    self.max_positions,
                    self.kv_heads,
                    self.head_dim,
                    per_head_len,
                    per_head_stride,
                    value_tensor_name,
                )
            }
            GgmlKvElementType::Q8_0 => {
                let row_nbytes = self.element_type.row_nbytes(self.head_dim).map_err(|_| {
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "qwen kv-cache upload q8 row size invalid",
                    }
                })?;
                let per_head_len = token_count.checked_mul(row_nbytes).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "qwen kv-cache upload q8 prefix overflow",
                    },
                )?;
                let per_head_stride = kv_span.checked_mul(row_nbytes).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "qwen kv-cache upload q8 stride overflow",
                    },
                )?;
                let keys =
                    self.keys
                        .q8_slice()
                        .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                            reason: "qwen kv-cache upload q8 storage missing",
                        })?;
                let values =
                    self.values
                        .q8_slice()
                        .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                            reason: "qwen kv-cache upload q8 storage missing",
                        })?;
                Self::upload_storage_prefix_bytes(
                    keys,
                    graph,
                    key_history,
                    self.max_positions,
                    self.kv_heads,
                    row_nbytes,
                    per_head_len,
                    per_head_stride,
                    key_tensor_name,
                )?;
                Self::upload_storage_prefix_bytes(
                    values,
                    graph,
                    value_history,
                    self.max_positions,
                    self.kv_heads,
                    row_nbytes,
                    per_head_len,
                    per_head_stride,
                    value_tensor_name,
                )
            }
            GgmlKvElementType::F16 => Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "host kv-cache upload does not support f16 storage",
            }),
        }
    }

    pub(crate) fn max_positions(&self) -> usize {
        self.max_positions
    }

    pub(crate) fn full_history_storage(&self) -> Result<Qwen3AsrLayerKvCacheHistory<'_>, String> {
        match self.element_type {
            GgmlKvElementType::F32 => {
                let expected_len = self
                    .max_positions
                    .checked_mul(self.key_width())
                    .ok_or_else(|| "qwen3-asr kv-cache storage length overflowed".to_string())?;
                let keys = self.keys.f32_slice()?;
                let values = self.values.f32_slice()?;
                if keys.len() != expected_len || values.len() != expected_len {
                    return Err(format!(
                        "qwen3-asr kv-cache storage length mismatch: keys={} values={} expected={}",
                        keys.len(),
                        values.len(),
                        expected_len
                    ));
                }
                Ok(Qwen3AsrLayerKvCacheHistory {
                    max_positions: self.max_positions,
                    kv_heads: self.kv_heads,
                    head_dim: self.head_dim,
                    written_positions: self.written_positions,
                    #[cfg(test)]
                    element_type: self.element_type,
                    keys_f32: Some(keys),
                    values_f32: Some(values),
                    keys_q8: None,
                    values_q8: None,
                })
            }
            GgmlKvElementType::Q8_0 => {
                let row_nbytes = self.element_type.row_nbytes(self.head_dim)?;
                let expected_len = self
                    .max_positions
                    .checked_mul(self.kv_heads)
                    .and_then(|n| n.checked_mul(row_nbytes))
                    .ok_or_else(|| "qwen3-asr kv-cache q8 storage length overflowed".to_string())?;
                let keys = self.keys.q8_slice()?;
                let values = self.values.q8_slice()?;
                if keys.len() != expected_len || values.len() != expected_len {
                    return Err(format!(
                        "qwen3-asr kv-cache q8 storage length mismatch: keys={} values={} expected={}",
                        keys.len(),
                        values.len(),
                        expected_len
                    ));
                }
                Ok(Qwen3AsrLayerKvCacheHistory {
                    max_positions: self.max_positions,
                    kv_heads: self.kv_heads,
                    head_dim: self.head_dim,
                    written_positions: self.written_positions,
                    #[cfg(test)]
                    element_type: self.element_type,
                    keys_f32: None,
                    values_f32: None,
                    keys_q8: Some(keys),
                    values_q8: Some(values),
                })
            }
            GgmlKvElementType::F16 => Err("host kv-cache history does not support f16".to_string()),
        }
    }

    fn ensure_shape_initialized(
        &mut self,
        key_width: usize,
        value_width: usize,
    ) -> Result<(), String> {
        if key_width != self.key_width() || value_width != self.value_width() {
            return Err(format!(
                "qwen3-asr kv-cache shape mismatch: key_width={} (expected {}), value_width={} (expected {})",
                key_width,
                self.key_width(),
                value_width,
                self.value_width()
            ));
        }
        if (self.keys.is_empty() || self.values.is_empty())
            && crate::models::native_execution_services::current_native_execution_scope_id()
                .is_some()
        {
            return Err(host_kv_allocation_failure(
                "qwen-shaped host KV attempted lazy allocation inside a native execution scope; construct an admitted Qwen3AsrHostKvCacheOwner first"
                    .to_string(),
            ));
        }
        if self.keys.is_empty() {
            self.keys = self.allocate_storage()?;
        }
        if self.values.is_empty() {
            self.values = self.allocate_storage()?;
        }
        Ok(())
    }

    fn allocate_storage(&self) -> Result<HostKvStorage, String> {
        match self.element_type {
            GgmlKvElementType::F32 => {
                let len = self
                    .max_positions
                    .checked_mul(self.key_width())
                    .ok_or_else(|| "qwen3-asr kv-cache f32 allocation overflowed".to_string())?;
                let mut values = Vec::new();
                values.try_reserve_exact(len).map_err(|error| {
                    host_kv_allocation_failure(format!(
                        "qwen3-asr host KV f32 allocation failed for {len} elements: {error}"
                    ))
                })?;
                values.resize(len, 0.0);
                Ok(HostKvStorage::F32(values))
            }
            GgmlKvElementType::Q8_0 => {
                let row_nbytes = self.element_type.row_nbytes(self.head_dim)?;
                let len = self
                    .max_positions
                    .checked_mul(self.kv_heads)
                    .and_then(|n| n.checked_mul(row_nbytes))
                    .ok_or_else(|| "qwen3-asr kv-cache q8 allocation overflowed".to_string())?;
                let mut values = Vec::new();
                values.try_reserve_exact(len).map_err(|error| {
                    host_kv_allocation_failure(format!(
                        "qwen3-asr host KV q8 allocation failed for {len} bytes: {error}"
                    ))
                })?;
                values.resize(len, 0_u8);
                Ok(HostKvStorage::Q8(values))
            }
            GgmlKvElementType::F16 => Err("host KV rejects f16 storage".to_string()),
        }
    }

    fn key_width(&self) -> usize {
        self.kv_heads.saturating_mul(self.head_dim)
    }

    fn value_width(&self) -> usize {
        self.key_width()
    }

    fn write_history_row_f32(
        storage: &mut [f32],
        max_positions: usize,
        kv_heads: usize,
        head_dim: usize,
        position: usize,
        row: &[f32],
    ) -> Result<(), String> {
        for kv_head in 0..kv_heads {
            let row_start = kv_head
                .checked_mul(head_dim)
                .ok_or_else(|| "qwen3-asr kv-cache row indexing overflowed".to_string())?;
            let row_end = row_start
                .checked_add(head_dim)
                .ok_or_else(|| "qwen3-asr kv-cache row indexing overflowed".to_string())?;
            let storage_start = kv_head
                .checked_mul(max_positions)
                .and_then(|base| base.checked_add(position))
                .and_then(|slot| slot.checked_mul(head_dim))
                .ok_or_else(|| "qwen3-asr kv-cache storage indexing overflowed".to_string())?;
            let storage_end = storage_start
                .checked_add(head_dim)
                .ok_or_else(|| "qwen3-asr kv-cache storage indexing overflowed".to_string())?;
            storage[storage_start..storage_end].copy_from_slice(&row[row_start..row_end]);
        }
        Ok(())
    }

    fn write_history_row_q8(
        storage: &mut [u8],
        max_positions: usize,
        kv_heads: usize,
        head_dim: usize,
        row_nbytes: usize,
        position: usize,
        row: &[f32],
    ) -> Result<(), String> {
        // Heads are contiguous in a projected token but strided in the cache.
        // Quantize them as independent rows in one call before scattering.
        let packed = GgmlKvElementType::Q8_0.quantize_rows_from_f32(row, head_dim, kv_heads)?;
        if row_nbytes == 0 || row_nbytes.checked_mul(kv_heads) != Some(packed.len()) {
            return Err("qwen3-asr kv-cache q8 row size mismatch".to_string());
        }
        for (kv_head, head) in packed.chunks_exact(row_nbytes).enumerate() {
            let storage_start = kv_head
                .checked_mul(max_positions)
                .and_then(|base| base.checked_add(position))
                .and_then(|slot| slot.checked_mul(row_nbytes))
                .ok_or_else(|| "qwen3-asr kv-cache q8 storage indexing overflowed".to_string())?;
            let storage_end = storage_start
                .checked_add(row_nbytes)
                .ok_or_else(|| "qwen3-asr kv-cache q8 storage indexing overflowed".to_string())?;
            storage[storage_start..storage_end].copy_from_slice(head);
        }
        Ok(())
    }

    fn upload_storage_prefix_f32<'a>(
        storage: &[f32],
        graph: &mut GgmlCpuGraphBuilder<'a>,
        tensor: GgmlCpuTensor<'a>,
        max_positions: usize,
        kv_heads: usize,
        head_dim: usize,
        per_head_len: usize,
        per_head_stride: usize,
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        for kv_head in 0..kv_heads {
            let storage_start = kv_head
                .checked_mul(max_positions)
                .and_then(|base| base.checked_mul(head_dim))
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "qwen kv-cache upload storage indexing overflow",
                })?;
            let storage_end = storage_start.checked_add(per_head_len).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "qwen kv-cache upload storage indexing overflow",
                },
            )?;
            let output_offset = kv_head.checked_mul(per_head_stride).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "qwen kv-cache upload output indexing overflow",
                },
            )?;
            graph.set_f32_slice_with_offset(
                tensor,
                output_offset,
                &storage[storage_start..storage_end],
                tensor_name,
            )?;
        }
        Ok(())
    }

    fn upload_storage_prefix_bytes<'a>(
        storage: &[u8],
        graph: &mut GgmlCpuGraphBuilder<'a>,
        tensor: GgmlCpuTensor<'a>,
        max_positions: usize,
        kv_heads: usize,
        row_nbytes: usize,
        per_head_len: usize,
        per_head_stride: usize,
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        for kv_head in 0..kv_heads {
            let storage_start = kv_head
                .checked_mul(max_positions)
                .and_then(|base| base.checked_mul(row_nbytes))
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "qwen kv-cache upload q8 storage indexing overflow",
                })?;
            let storage_end = storage_start.checked_add(per_head_len).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "qwen kv-cache upload q8 storage indexing overflow",
                },
            )?;
            let output_offset = kv_head.checked_mul(per_head_stride).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "qwen kv-cache upload q8 output indexing overflow",
                },
            )?;
            graph.set_bytes_slice_with_offset(
                tensor,
                output_offset,
                &storage[storage_start..storage_end],
                tensor_name,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
