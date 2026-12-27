use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use memmap2::Mmap;
use thiserror::Error;

use super::{
    GgmlRuntimeSource, GgmlRuntimeSourcePathError, GgufMetadata, GgufMetadataReadError,
    GgufTensorIndex, GgufTensorIndexReadError, GgufTensorMetadata, ffi,
    read_gguf_metadata_from_runtime_source, read_gguf_tensor_index_from_runtime_source,
    validate_ggml_runtime_source_path,
};

const GGUF_DEFAULT_ALIGNMENT_BYTES: u64 = 32;
const GGUF_MIN_ALIGNMENT_BYTES: u64 = 8;
const GGUF_MAX_WEIGHT_TENSOR_RANK: usize = 4;
const GGML_TYPE_F32: i32 = 0;
const GGML_TYPE_F16: i32 = 1;

/// Host payload tied to the checked, already-open pack generation.
/// Transforms and non-native layouts own their result. Cloning a view pins
/// only the original mapping, independently of the reader's lifetime.
#[derive(Debug, Clone)]
pub(crate) struct HostTensor<T>(HostStorage<T>);

pub(crate) type HostF16Bits = HostTensor<u16>;
pub(crate) type HostTensorBytes = HostTensor<u8>;

#[derive(Debug, Clone)]
enum HostStorage<T> {
    Mapped(Arc<Mmap>, std::ops::Range<usize>),
    Owned(Arc<[T]>),
}

impl<T> From<Vec<T>> for HostTensor<T> {
    fn from(values: Vec<T>) -> Self {
        Self(HostStorage::Owned(values.into()))
    }
}

impl<T> From<Arc<[T]>> for HostTensor<T> {
    fn from(values: Arc<[T]>) -> Self {
        Self(HostStorage::Owned(values))
    }
}

impl HostF16Bits {
    /// The reader maps from byte zero, so file offsets have the same u16
    /// alignment as their mapped addresses. The actual read still validates
    /// the shape, type, extent and native slice before producing a view.
    pub(crate) fn can_map(tensor: &GgufTensorMetadata) -> bool {
        cfg!(target_endian = "little")
            && tensor.ggml_type == GGML_TYPE_F16
            && tensor.offset_bytes.is_multiple_of(2)
            && tensor.num_elements().and_then(|n| n.checked_mul(2)) == Some(tensor.size_bytes)
    }
}

impl<T> HostTensor<T> {
    pub(crate) fn retained_bytes(&self) -> usize {
        match &self.0 {
            HostStorage::Owned(values) => std::mem::size_of_val(&values[..]),
            HostStorage::Mapped(..) => 0,
        }
    }
}

impl std::ops::Deref for HostF16Bits {
    type Target = [u16];

    fn deref(&self) -> &[u16] {
        match &self.0 {
            HostStorage::Owned(values) => values,
            HostStorage::Mapped(mmap, range) => native_f16_bits(&mmap[range.clone()])
                .expect("validated F16 view has a stable mapped address and length"),
        }
    }
}

impl std::ops::Deref for HostTensorBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match &self.0 {
            HostStorage::Owned(values) => values,
            HostStorage::Mapped(mmap, range) => &mmap[range.clone()],
        }
    }
}

impl<T: PartialEq> PartialEq for HostTensor<T>
where
    Self: std::ops::Deref<Target = [T]>,
{
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

fn native_f16_bits(bytes: &[u8]) -> Option<&[u16]> {
    // SAFETY: any bit pattern is valid for u16. Borrow exactly the input
    // lifetime and reject partial, unaligned or non-native views.
    let (prefix, aligned, suffix) = unsafe { bytes.align_to::<u16>() };
    (cfg!(target_endian = "little") && prefix.is_empty() && suffix.is_empty()).then_some(aligned)
}

fn try_copy_tensor_slice<T: Copy>(
    path: &Path,
    tensor_name: &str,
    values: &[T],
) -> Result<Vec<T>, GgufTensorDataReadError> {
    let mut copy = try_reserve_tensor_vec::<T>(path, tensor_name, values.len())?;
    copy.extend_from_slice(values);
    Ok(copy)
}

fn try_reserve_tensor_vec<T>(
    path: &Path,
    tensor_name: &str,
    elements: usize,
) -> Result<Vec<T>, GgufTensorDataReadError> {
    try_reserve_tensor_vec_with(path, tensor_name, elements, |values, elements| {
        values
            .try_reserve_exact(elements)
            .map_err(|error| error.to_string())
    })
}

fn try_reserve_tensor_vec_with<T>(
    path: &Path,
    tensor_name: &str,
    elements: usize,
    reserve: impl FnOnce(&mut Vec<T>, usize) -> Result<(), String>,
) -> Result<Vec<T>, GgufTensorDataReadError> {
    let element_size_bytes = std::mem::size_of::<T>();
    let requested_bytes = elements.checked_mul(element_size_bytes).ok_or_else(|| {
        host_tensor_allocation_error(
            path,
            tensor_name,
            u64::MAX,
            format!("{elements} elements x {element_size_bytes} bytes overflow usize"),
        )
    })?;
    let requested_bytes = u64::try_from(requested_bytes).map_err(|_| {
        host_tensor_allocation_error(
            path,
            tensor_name,
            u64::MAX,
            "requested byte count does not fit u64".to_string(),
        )
    })?;
    let mut values = Vec::new();
    reserve(&mut values, elements).map_err(|reason| {
        host_tensor_allocation_error(path, tensor_name, requested_bytes, reason)
    })?;
    Ok(values)
}

fn host_tensor_allocation_error(
    path: &Path,
    tensor_name: &str,
    requested_bytes: u64,
    reason: String,
) -> GgufTensorDataReadError {
    crate::models::native_execution_services::record_current_execution_candidate_failure(
        crate::device::execution_policy::ExecutionCandidateFailure::capacity(
            "gguf_host_tensor_allocate",
            format!("tensor '{tensor_name}' requested {requested_bytes} host bytes: {reason}"),
        ),
    );
    GgufTensorDataReadError::HostAllocationFailed {
        path: path.to_path_buf(),
        tensor_name: tensor_name.to_string(),
        requested_bytes,
        reason,
    }
}

#[derive(Debug)]
pub struct GgufTensorDataReader {
    tensor_index: Arc<GgufTensorIndex>,
    tensor_data_alignment_bytes: u64,
    mmap: Arc<Mmap>,
}

impl GgufTensorDataReader {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, GgufTensorDataReadError> {
        let runtime_source = validate_ggml_runtime_source_path(path)?;
        Self::from_runtime_source(&runtime_source)
    }

    /// Builds a reader from an already-validated [`GgmlRuntimeSource`].
    ///
    /// This is the TOCTOU-safe entry point: tensor data is read from
    /// `runtime_source`'s own open mapping (`backing_mmap()`), the exact
    /// bytes the tensor index's offsets were already checked against, instead
    /// of a fresh `File::open` of `runtime_source.path()`. A pack replaced at
    /// that path between the two opens used to be able to hand back a
    /// tensor-data mapping from a different file generation than the index
    /// it was paired with; sharing the mapping makes that impossible.
    pub fn from_runtime_source(
        runtime_source: &GgmlRuntimeSource,
    ) -> Result<Self, GgufTensorDataReadError> {
        let tensor_index = read_gguf_tensor_index_from_runtime_source(runtime_source)?;
        let metadata = read_gguf_metadata_from_runtime_source(runtime_source)?;
        let tensor_data_alignment_bytes =
            parse_tensor_alignment(runtime_source.path(), metadata.get_u32("general.alignment"))?;
        Self::from_tensor_index_alignment_and_mmap(
            Arc::new(tensor_index),
            tensor_data_alignment_bytes,
            runtime_source.backing_mmap(),
        )
    }

    /// Reuses the metadata and tensor index produced by the sandboxed runtime
    /// preflight instead of parsing the same open mapping a second time.
    ///
    /// The caller must pass parts from one `GgufRuntimeSourcePreflight`.
    /// Keeping this constructor crate-private makes that provenance contract
    /// enforceable while avoiding a potentially large unadmitted parser
    /// transient immediately before a model materialization transaction.
    pub(crate) fn from_preflight_parts(
        runtime_source: &GgmlRuntimeSource,
        metadata: &GgufMetadata,
        tensor_index: Arc<GgufTensorIndex>,
    ) -> Result<Self, GgufTensorDataReadError> {
        if tensor_index.path() != runtime_source.path() {
            return Err(GgufTensorDataReadError::PreflightPathMismatch {
                runtime_source_path: runtime_source.path().to_path_buf(),
                tensor_index_path: tensor_index.path().to_path_buf(),
            });
        }
        let tensor_data_alignment_bytes =
            parse_tensor_alignment(runtime_source.path(), metadata.get_u32("general.alignment"))?;
        Self::from_tensor_index_alignment_and_mmap(
            tensor_index,
            tensor_data_alignment_bytes,
            runtime_source.backing_mmap(),
        )
    }

    pub fn tensor_index(&self) -> &GgufTensorIndex {
        self.tensor_index.as_ref()
    }

    pub fn tensor_data_alignment_bytes(&self) -> u64 {
        self.tensor_data_alignment_bytes
    }

    pub(crate) fn backing_mmap(&self) -> Arc<Mmap> {
        Arc::clone(&self.mmap)
    }

    pub fn host_tensor_bytes_by_name(
        &self,
        tensor_name: &str,
    ) -> Result<GgufHostTensorPayload<'_>, GgufTensorDataReadError> {
        let tensor = self.tensor_index.get(tensor_name).ok_or_else(|| {
            GgufTensorDataReadError::TensorNotFound {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: tensor_name.to_string(),
            }
        })?;
        self.host_tensor_bytes_internal(tensor)
    }

    pub fn host_tensor_bytes_by_id(
        &self,
        tensor_id: usize,
    ) -> Result<GgufHostTensorPayload<'_>, GgufTensorDataReadError> {
        let tensor = self.tensor_index.tensors().get(tensor_id).ok_or_else(|| {
            GgufTensorDataReadError::TensorIndexOutOfBounds {
                path: self.tensor_index.path().to_path_buf(),
                tensor_id,
                tensor_count: self.tensor_index.tensors().len(),
            }
        })?;
        self.host_tensor_bytes_internal(tensor)
    }

    pub fn host_tensor_bytes_copy_by_name(
        &self,
        tensor_name: &str,
    ) -> Result<Vec<u8>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        try_copy_tensor_slice(
            self.tensor_index.path(),
            &payload.metadata.name,
            payload.bytes,
        )
    }

    pub fn host_tensor_f32_copy_by_name(
        &self,
        tensor_name: &str,
        expected_shape: &[u64],
    ) -> Result<Vec<f32>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        self.host_tensor_f32_copy_from_payload(payload, expected_shape)
    }

    pub fn host_tensor_f32_copy_by_id(
        &self,
        tensor_id: usize,
        expected_shape: &[u64],
    ) -> Result<Vec<f32>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_id(tensor_id)?;
        self.host_tensor_f32_copy_from_payload(payload, expected_shape)
    }

    pub fn host_tensor_f32_copy_dequantized_by_name(
        &self,
        tensor_name: &str,
        expected_shape: &[u64],
    ) -> Result<Vec<f32>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        self.host_tensor_f32_copy_dequantized_from_payload(payload, expected_shape)
    }

    pub fn host_tensor_f16_bits_copy_by_name(
        &self,
        tensor_name: &str,
        expected_shape: &[u64],
    ) -> Result<Vec<u16>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        self.host_tensor_f16_bits_copy_from_payload(payload, expected_shape)
    }

    pub fn host_tensor_f16_bits_copy_by_id(
        &self,
        tensor_id: usize,
        expected_shape: &[u64],
    ) -> Result<Vec<u16>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_id(tensor_id)?;
        self.host_tensor_f16_bits_copy_from_payload(payload, expected_shape)
    }

    /// Validates native payload storage exactly as the owned-dimension API,
    /// but keeps the at-most-four converted dimensions inline on the stack.
    pub(crate) fn weight_tensor_view_by_name(
        &self,
        tensor_name: &str,
    ) -> Result<GgufWeightTensorView<'_>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        self.weight_tensor_view_from_host(payload)
    }

    pub fn weight_tensor_payload_by_name(
        &self,
        tensor_name: &str,
    ) -> Result<GgufWeightTensorPayload<'_>, GgufTensorDataReadError> {
        let view = self.weight_tensor_view_by_name(tensor_name)?;
        self.weight_tensor_payload_from_view(view)
    }

    pub fn owned_weight_tensor_payload_by_name(
        &self,
        tensor_name: &str,
    ) -> Result<GgufOwnedWeightTensorPayload, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        self.owned_weight_tensor_payload_from_host(payload)
    }

    pub fn weight_tensor_payload_by_id(
        &self,
        tensor_id: usize,
    ) -> Result<GgufWeightTensorPayload<'_>, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_id(tensor_id)?;
        self.weight_tensor_payload_from_host(payload)
    }

    /// Builds the reader from an already-open mapping shared from a
    /// [`GgmlRuntimeSource`] by [`Self::from_runtime_source`]. No file I/O
    /// happens here -- this only validates alignment and stores the mapping.
    fn from_tensor_index_alignment_and_mmap(
        tensor_index: Arc<GgufTensorIndex>,
        tensor_data_alignment_bytes: u64,
        mmap: Arc<Mmap>,
    ) -> Result<Self, GgufTensorDataReadError> {
        if tensor_data_alignment_bytes == 0
            || !tensor_data_alignment_bytes.is_multiple_of(GGUF_MIN_ALIGNMENT_BYTES)
        {
            return Err(GgufTensorDataReadError::InvalidTensorDataAlignment {
                path: tensor_index.path().to_path_buf(),
                alignment: tensor_data_alignment_bytes,
            });
        }

        Ok(Self {
            tensor_index,
            tensor_data_alignment_bytes,
            mmap,
        })
    }

    fn host_tensor_bytes_internal<'a>(
        &'a self,
        tensor: &'a GgufTensorMetadata,
    ) -> Result<GgufHostTensorPayload<'a>, GgufTensorDataReadError> {
        let data_section_offset = self.tensor_index.data_section_offset_bytes();
        let relative_offset = tensor
            .offset_bytes
            .checked_sub(data_section_offset)
            .ok_or_else(|| GgufTensorDataReadError::TensorOffsetBeforeDataSection {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: tensor.name.clone(),
                tensor_offset: tensor.offset_bytes,
                data_section_offset,
            })?;

        if relative_offset % self.tensor_data_alignment_bytes != 0 {
            return Err(GgufTensorDataReadError::TensorOffsetAlignmentViolation {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: tensor.name.clone(),
                tensor_offset: tensor.offset_bytes,
                data_section_offset,
                alignment: self.tensor_data_alignment_bytes,
            });
        }

        let start = usize::try_from(tensor.offset_bytes).map_err(|_| {
            GgufTensorDataReadError::TensorOffsetPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: tensor.name.clone(),
                offset: tensor.offset_bytes,
            }
        })?;
        let size = usize::try_from(tensor.size_bytes).map_err(|_| {
            GgufTensorDataReadError::TensorSizePlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: tensor.name.clone(),
                size_bytes: tensor.size_bytes,
            }
        })?;
        let end = start.checked_add(size).ok_or_else(|| {
            GgufTensorDataReadError::TensorRangeOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: tensor.name.clone(),
                offset: tensor.offset_bytes,
                size_bytes: tensor.size_bytes,
            }
        })?;
        if end > self.mmap.len() {
            return Err(GgufTensorDataReadError::TensorRangeOutOfBounds {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: tensor.name.clone(),
                offset: tensor.offset_bytes,
                size_bytes: tensor.size_bytes,
                file_size: u64::try_from(self.mmap.len()).unwrap_or(u64::MAX),
            });
        }

        Ok(GgufHostTensorPayload {
            metadata: tensor,
            start,
            bytes: &self.mmap[start..end],
        })
    }

    fn host_tensor_f32_copy_from_payload(
        &self,
        payload: GgufHostTensorPayload<'_>,
        expected_shape: &[u64],
    ) -> Result<Vec<f32>, GgufTensorDataReadError> {
        validate_expected_shape(payload.metadata, expected_shape, self.tensor_index.path())?;
        validate_tensor_type(payload.metadata, GGML_TYPE_F32, self.tensor_index.path())?;
        validate_typed_tensor_storage(payload.metadata, 4, self.tensor_index.path())?;

        let num_elements = checked_num_elements(payload.metadata, self.tensor_index.path())?;
        let num_elements_usize = usize::try_from(num_elements).map_err(|_| {
            GgufTensorDataReadError::TensorElementCountPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                num_elements,
            }
        })?;

        if cfg!(target_endian = "little") {
            // GGUF tensor data is little-endian; mmap offsets are normally alignment padded.
            let (prefix, aligned, suffix) = unsafe { payload.bytes.align_to::<f32>() };
            if prefix.is_empty() && suffix.is_empty() && aligned.len() == num_elements_usize {
                return try_copy_tensor_slice(
                    self.tensor_index.path(),
                    &payload.metadata.name,
                    aligned,
                );
            }
        }

        let mut values = try_reserve_tensor_vec::<f32>(
            self.tensor_index.path(),
            &payload.metadata.name,
            num_elements_usize,
        )?;
        values.extend(
            payload
                .bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        );
        Ok(values)
    }

    /// Retain the validated block representation without dequantizing or
    /// allocating an intermediate host tensor for a later arena upload.
    pub(crate) fn host_weight_bytes_by_name(
        &self,
        tensor_name: &str,
    ) -> Result<HostTensorBytes, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        let checked = self.weight_tensor_payload_from_host(payload)?;
        let end = payload.start + checked.bytes.len();
        Ok(HostTensor(HostStorage::Mapped(
            self.backing_mmap(),
            payload.start..end,
        )))
    }

    pub(crate) fn host_tensor_f16_bits_by_name(
        &self,
        tensor_name: &str,
        expected_shape: &[u64],
    ) -> Result<HostF16Bits, GgufTensorDataReadError> {
        let payload = self.host_tensor_bytes_by_name(tensor_name)?;
        match self.f16_bits_from_payload(payload, expected_shape)? {
            std::borrow::Cow::Borrowed(bits) => {
                let end = payload.start + std::mem::size_of_val(bits);
                Ok(HostTensor(HostStorage::Mapped(
                    self.backing_mmap(),
                    payload.start..end,
                )))
            }
            std::borrow::Cow::Owned(values) => Ok(values.into()),
        }
    }

    fn host_tensor_f16_bits_copy_from_payload(
        &self,
        payload: GgufHostTensorPayload<'_>,
        expected_shape: &[u64],
    ) -> Result<Vec<u16>, GgufTensorDataReadError> {
        match self.f16_bits_from_payload(payload, expected_shape)? {
            std::borrow::Cow::Borrowed(values) => {
                try_copy_tensor_slice(self.tensor_index.path(), &payload.metadata.name, values)
            }
            std::borrow::Cow::Owned(values) => Ok(values),
        }
    }

    fn f16_bits_from_payload<'a>(
        &self,
        payload: GgufHostTensorPayload<'a>,
        expected_shape: &[u64],
    ) -> Result<std::borrow::Cow<'a, [u16]>, GgufTensorDataReadError> {
        validate_expected_shape(payload.metadata, expected_shape, self.tensor_index.path())?;
        validate_tensor_type(payload.metadata, GGML_TYPE_F16, self.tensor_index.path())?;
        validate_typed_tensor_storage(payload.metadata, 2, self.tensor_index.path())?;

        let num_elements = checked_num_elements(payload.metadata, self.tensor_index.path())?;
        let num_elements_usize = usize::try_from(num_elements).map_err(|_| {
            GgufTensorDataReadError::TensorElementCountPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                num_elements,
            }
        })?;

        if HostF16Bits::can_map(payload.metadata)
            && let Some(bits) = native_f16_bits(payload.bytes)
            && bits.len() == num_elements_usize
        {
            return Ok(std::borrow::Cow::Borrowed(bits));
        }

        let mut values = try_reserve_tensor_vec::<u16>(
            self.tensor_index.path(),
            &payload.metadata.name,
            num_elements_usize,
        )?;
        values.extend(
            payload
                .bytes
                .chunks_exact(2)
                .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]])),
        );
        Ok(std::borrow::Cow::Owned(values))
    }

    fn host_tensor_f32_copy_dequantized_from_payload(
        &self,
        payload: GgufHostTensorPayload<'_>,
        expected_shape: &[u64],
    ) -> Result<Vec<f32>, GgufTensorDataReadError> {
        validate_expected_shape(payload.metadata, expected_shape, self.tensor_index.path())?;
        match payload.metadata.ggml_type {
            GGML_TYPE_F32 => self.host_tensor_f32_copy_from_payload(payload, expected_shape),
            GGML_TYPE_F16 => {
                let values =
                    self.host_tensor_f16_bits_copy_from_payload(payload, expected_shape)?;
                let mut converted = try_reserve_tensor_vec::<f32>(
                    self.tensor_index.path(),
                    &payload.metadata.name,
                    values.len(),
                )?;
                converted.extend(values.iter().copied().map(crate::nn::half::f16_bits_to_f32));
                Ok(converted)
            }
            _ => self.host_tensor_quantized_dequantize_to_f32_from_payload(payload),
        }
    }

    fn host_tensor_quantized_dequantize_to_f32_from_payload(
        &self,
        payload: GgufHostTensorPayload<'_>,
    ) -> Result<Vec<f32>, GgufTensorDataReadError> {
        let num_elements = checked_num_elements(payload.metadata, self.tensor_index.path())?;
        let num_elements_usize = usize::try_from(num_elements).map_err(|_| {
            GgufTensorDataReadError::TensorElementCountPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                num_elements,
            }
        })?;
        let ne0 = *payload.metadata.dims.first().ok_or_else(|| {
            GgufTensorDataReadError::TensorRankUnsupportedForWeightMaterialization {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                rank: 0,
                max_supported_rank: GGUF_MAX_WEIGHT_TENSOR_RANK,
            }
        })?;
        let ne0_i64 =
            i64::try_from(ne0).map_err(|_| GgufTensorDataReadError::TensorDimPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                dim_index: 0,
                dim_value: ne0,
            })?;
        let ggml_type =
            ffi::checked_ggml_type_i32(payload.metadata.ggml_type).map_err(|error| {
                GgufTensorDataReadError::InvalidGgmlType {
                    path: self.tensor_index.path().to_path_buf(),
                    tensor_name: payload.metadata.name.clone(),
                    ggml_type: error.raw,
                }
            })?;
        let block_size = unsafe { ffi::ggml_blck_size(ggml_type) };
        if block_size <= 0 {
            return Err(
                GgufTensorDataReadError::TensorTypeUnsupportedForWeightMaterialization {
                    path: self.tensor_index.path().to_path_buf(),
                    tensor_name: payload.metadata.name.clone(),
                    ggml_type: payload.metadata.ggml_type,
                    type_name: payload.metadata.type_name.clone(),
                },
            );
        }
        let block_size_u64 = u64::try_from(block_size).map_err(|_| {
            GgufTensorDataReadError::TensorTypeUnsupportedForWeightMaterialization {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                ggml_type: payload.metadata.ggml_type,
                type_name: payload.metadata.type_name.clone(),
            }
        })?;
        if ne0 % block_size_u64 != 0 {
            return Err(GgufTensorDataReadError::TensorStorageWidthMismatch {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                expected_bytes: block_size_u64,
                actual_bytes: ne0,
            });
        }
        let row_size = unsafe { ffi::ggml_row_size(ggml_type, ne0_i64) };
        let rows = payload
            .metadata
            .dims
            .iter()
            .skip(1)
            .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| GgufTensorDataReadError::TensorElementCountOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                dims: payload.metadata.dims.clone(),
            })?;
        let expected_bytes_u64 = (row_size as u64).checked_mul(rows).ok_or_else(|| {
            GgufTensorDataReadError::TensorStorageWidthOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                num_elements,
                element_size_bytes: row_size as u64,
            }
        })?;
        let actual_bytes_u64 = u64::try_from(payload.bytes.len()).map_err(|_| {
            GgufTensorDataReadError::TensorPayloadLengthPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                payload_len: payload.bytes.len(),
            }
        })?;
        if expected_bytes_u64 != actual_bytes_u64 {
            return Err(GgufTensorDataReadError::TensorPayloadLengthMismatch {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                expected_bytes: expected_bytes_u64,
                actual_bytes: actual_bytes_u64,
            });
        }

        let traits_ptr = ffi::ggml_get_type_traits_checked(ggml_type).map_err(|_| {
            GgufTensorDataReadError::TensorTypeUnsupportedForWeightMaterialization {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                ggml_type: payload.metadata.ggml_type,
                type_name: payload.metadata.type_name.clone(),
            }
        })?;
        if traits_ptr.is_null() {
            return Err(
                GgufTensorDataReadError::TensorTypeUnsupportedForWeightMaterialization {
                    path: self.tensor_index.path().to_path_buf(),
                    tensor_name: payload.metadata.name.clone(),
                    ggml_type: payload.metadata.ggml_type,
                    type_name: payload.metadata.type_name.clone(),
                },
            );
        }
        let to_float = unsafe { (*traits_ptr).to_float }.ok_or_else(|| {
            GgufTensorDataReadError::TensorTypeUnsupportedForWeightMaterialization {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                ggml_type: payload.metadata.ggml_type,
                type_name: payload.metadata.type_name.clone(),
            }
        })?;

        let rows_usize = usize::try_from(rows).map_err(|_| {
            GgufTensorDataReadError::TensorElementCountPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                num_elements: rows,
            }
        })?;
        let ne0_usize = usize::try_from(ne0).map_err(|_| {
            GgufTensorDataReadError::TensorDimPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                dim_index: 0,
                dim_value: ne0,
            }
        })?;
        let mut values = try_reserve_tensor_vec::<f32>(
            self.tensor_index.path(),
            &payload.metadata.name,
            num_elements_usize,
        )?;
        values.resize(num_elements_usize, 0.0_f32);
        for row_idx in 0..rows_usize {
            let src_offset = row_idx * row_size;
            let src_ptr = payload.bytes[src_offset..]
                .as_ptr()
                .cast::<std::ffi::c_void>();
            let dst_ptr = values[row_idx * ne0_usize..].as_mut_ptr();
            unsafe {
                to_float(src_ptr, dst_ptr, ne0_i64);
            }
        }
        Ok(values)
    }

    fn weight_tensor_payload_from_host<'a>(
        &self,
        payload: GgufHostTensorPayload<'a>,
    ) -> Result<GgufWeightTensorPayload<'a>, GgufTensorDataReadError> {
        let view = self.weight_tensor_view_from_host(payload)?;
        self.weight_tensor_payload_from_view(view)
    }

    fn weight_tensor_payload_from_view<'a>(
        &self,
        view: GgufWeightTensorView<'a>,
    ) -> Result<GgufWeightTensorPayload<'a>, GgufTensorDataReadError> {
        let mut dims = try_reserve_tensor_vec::<usize>(
            self.tensor_index.path(),
            &view.metadata.name,
            view.rank,
        )?;
        dims.extend_from_slice(view.dims());
        Ok(GgufWeightTensorPayload {
            metadata: view.metadata,
            bytes: view.bytes,
            dims,
            num_elements: view.num_elements,
            element_type: view.element_type,
        })
    }

    fn weight_tensor_view_from_host<'a>(
        &self,
        payload: GgufHostTensorPayload<'a>,
    ) -> Result<GgufWeightTensorView<'a>, GgufTensorDataReadError> {
        let (element_type, element_size_bytes) = match payload.metadata.ggml_type {
            GGML_TYPE_F32 => (GgufWeightTensorElementType::F32, 4_u64),
            GGML_TYPE_F16 => (GgufWeightTensorElementType::F16, 2_u64),
            ggml_type if ffi::ggml_is_quantized_checked(ggml_type) == Ok(true) => {
                (GgufWeightTensorElementType::RawGgml { ggml_type }, 0_u64)
            }
            _ => {
                return Err(
                    GgufTensorDataReadError::TensorTypeUnsupportedForWeightMaterialization {
                        path: self.tensor_index.path().to_path_buf(),
                        tensor_name: payload.metadata.name.clone(),
                        ggml_type: payload.metadata.ggml_type,
                        type_name: payload.metadata.type_name.clone(),
                    },
                );
            }
        };

        let rank = payload.metadata.rank();
        if rank == 0 || rank > GGUF_MAX_WEIGHT_TENSOR_RANK {
            return Err(
                GgufTensorDataReadError::TensorRankUnsupportedForWeightMaterialization {
                    path: self.tensor_index.path().to_path_buf(),
                    tensor_name: payload.metadata.name.clone(),
                    rank,
                    max_supported_rank: GGUF_MAX_WEIGHT_TENSOR_RANK,
                },
            );
        }

        let mut dims = [0_usize; GGUF_MAX_WEIGHT_TENSOR_RANK];
        for (dim_index, dim_value) in payload.metadata.dims.iter().enumerate() {
            let dim_value_usize = usize::try_from(*dim_value).map_err(|_| {
                GgufTensorDataReadError::TensorDimPlatformOverflow {
                    path: self.tensor_index.path().to_path_buf(),
                    tensor_name: payload.metadata.name.clone(),
                    dim_index,
                    dim_value: *dim_value,
                }
            })?;
            if dim_value_usize == 0 {
                return Err(
                    GgufTensorDataReadError::TensorRankUnsupportedForWeightMaterialization {
                        path: self.tensor_index.path().to_path_buf(),
                        tensor_name: payload.metadata.name.clone(),
                        rank,
                        max_supported_rank: GGUF_MAX_WEIGHT_TENSOR_RANK,
                    },
                );
            }
            dims[dim_index] = dim_value_usize;
        }

        let num_elements_u64 = checked_num_elements(payload.metadata, self.tensor_index.path())?;
        let num_elements = usize::try_from(num_elements_u64).map_err(|_| {
            GgufTensorDataReadError::TensorElementCountPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                num_elements: num_elements_u64,
            }
        })?;

        let expected_len_u64 = match element_type {
            GgufWeightTensorElementType::F32 | GgufWeightTensorElementType::F16 => {
                validate_typed_tensor_storage(
                    payload.metadata,
                    element_size_bytes,
                    self.tensor_index.path(),
                )?;
                num_elements_u64
                    .checked_mul(element_size_bytes)
                    .ok_or_else(|| GgufTensorDataReadError::TensorStorageWidthOverflow {
                        path: self.tensor_index.path().to_path_buf(),
                        tensor_name: payload.metadata.name.clone(),
                        num_elements: num_elements_u64,
                        element_size_bytes,
                    })?
            }
            GgufWeightTensorElementType::RawGgml { ggml_type } => {
                checked_row_major_ggml_tensor_bytes(
                    payload.metadata,
                    ggml_type,
                    self.tensor_index.path(),
                )?
            }
        };
        let actual_len_u64 = u64::try_from(payload.bytes.len()).map_err(|_| {
            GgufTensorDataReadError::TensorPayloadLengthPlatformOverflow {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                payload_len: payload.bytes.len(),
            }
        })?;
        if expected_len_u64 != actual_len_u64 {
            return Err(GgufTensorDataReadError::TensorPayloadLengthMismatch {
                path: self.tensor_index.path().to_path_buf(),
                tensor_name: payload.metadata.name.clone(),
                expected_bytes: expected_len_u64,
                actual_bytes: actual_len_u64,
            });
        }

        Ok(GgufWeightTensorView {
            metadata: payload.metadata,
            bytes: payload.bytes,
            dims,
            rank,
            num_elements,
            element_type,
        })
    }

    fn owned_weight_tensor_payload_from_host(
        &self,
        payload: GgufHostTensorPayload<'_>,
    ) -> Result<GgufOwnedWeightTensorPayload, GgufTensorDataReadError> {
        let borrowed = self.weight_tensor_payload_from_host(payload)?;
        Ok(GgufOwnedWeightTensorPayload {
            metadata: borrowed.metadata.clone(),
            dims: borrowed.dims.clone(),
            num_elements: borrowed.num_elements,
            element_type: borrowed.element_type,
            mmap: Arc::clone(&self.mmap),
            start: payload.start,
            len: borrowed.bytes.len(),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GgufHostTensorPayload<'a> {
    pub metadata: &'a GgufTensorMetadata,
    pub start: usize,
    pub bytes: &'a [u8],
}

/// Byte length of one quantized/typed ggml row of `ne0` elements, or `None` on
/// overflow. Mirrors `ggml_row_size` so callers can slice a stored quantized
/// tensor into per-row spans without re-opening the reader.
pub(crate) fn ggml_row_size_bytes(ggml_type: i32, ne0: usize) -> Option<usize> {
    let ne0_i64 = i64::try_from(ne0).ok()?;
    ffi::ggml_row_size_checked(ggml_type, ne0_i64).ok()
}

/// Dequantize one typed/quantized ggml row -- `row_bytes` must be exactly
/// `ggml_row_size(ggml_type, ne0)` long -- into `ne0` f32 values appended to
/// `out`. This is the lazy-gather primitive that lets a quantized
/// token-embedding table dequantize only the rows a decode step touches instead
/// of materializing the whole `[d_model, vocab]` table to f32.
pub(crate) fn dequantize_ggml_row_to_f32(
    ggml_type: i32,
    row_bytes: &[u8],
    ne0: usize,
    out: &mut Vec<f32>,
) -> Result<(), GgufQuantizedRowDequantizeError> {
    let ggml_type = ffi::checked_ggml_type_i32(ggml_type).map_err(|error| {
        GgufQuantizedRowDequantizeError::InvalidGgmlType {
            ggml_type: error.raw,
        }
    })?;
    let ne0_i64 =
        i64::try_from(ne0).map_err(|_| GgufQuantizedRowDequantizeError::Ne0Overflow { ne0 })?;
    let row_size = unsafe { ffi::ggml_row_size(ggml_type, ne0_i64) };
    if row_bytes.len() != row_size {
        return Err(GgufQuantizedRowDequantizeError::RowLengthMismatch {
            ggml_type,
            expected: row_size,
            actual: row_bytes.len(),
        });
    }
    let traits_ptr = ffi::ggml_get_type_traits_checked(ggml_type)
        .map_err(|_| GgufQuantizedRowDequantizeError::UnsupportedType { ggml_type })?;
    if traits_ptr.is_null() {
        return Err(GgufQuantizedRowDequantizeError::UnsupportedType { ggml_type });
    }
    let to_float = unsafe { (*traits_ptr).to_float }
        .ok_or(GgufQuantizedRowDequantizeError::UnsupportedType { ggml_type })?;
    let start = out.len();
    out.resize(start + ne0, 0.0_f32);
    // SAFETY: `row_bytes.len() == ggml_row_size(ggml_type, ne0)` (checked above)
    // and `out[start..]` holds exactly `ne0` freshly-zeroed f32 slots, matching
    // the `(src, dst, ne0)` contract of ggml's `to_float` trait.
    unsafe {
        to_float(
            row_bytes.as_ptr().cast::<std::ffi::c_void>(),
            out[start..].as_mut_ptr(),
            ne0_i64,
        );
    }
    Ok(())
}

/// Failure dequantizing a single ggml row via [`dequantize_ggml_row_to_f32`].
#[derive(Debug, Error)]
pub(crate) enum GgufQuantizedRowDequantizeError {
    #[error(
        "quantized row dequantize length mismatch for ggml_type {ggml_type}: row is {actual} bytes, expected {expected}"
    )]
    RowLengthMismatch {
        ggml_type: i32,
        expected: usize,
        actual: usize,
    },
    #[error("quantized row dequantize ne0 {ne0} does not fit i64")]
    Ne0Overflow { ne0: usize },
    #[error("ggml_type {ggml_type} has no to_float trait for row dequantize")]
    UnsupportedType { ggml_type: i32 },
    #[error(
        "ggml type {ggml_type} is outside 0..GGML_TYPE_COUNT or is an unassigned or retired slot"
    )]
    InvalidGgmlType { ggml_type: i64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufWeightTensorElementType {
    F32,
    F16,
    RawGgml { ggml_type: i32 },
}

impl GgufWeightTensorElementType {
    pub fn ggml_type(self) -> i32 {
        match self {
            Self::F32 => GGML_TYPE_F32,
            Self::F16 => GGML_TYPE_F16,
            Self::RawGgml { ggml_type } => ggml_type,
        }
    }
}

/// A validated native tensor payload with stack-resident dimensions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GgufWeightTensorView<'a> {
    pub(crate) metadata: &'a GgufTensorMetadata,
    pub(crate) bytes: &'a [u8],
    dims: [usize; GGUF_MAX_WEIGHT_TENSOR_RANK],
    rank: usize,
    pub(crate) num_elements: usize,
    pub(crate) element_type: GgufWeightTensorElementType,
}

impl GgufWeightTensorView<'_> {
    pub(crate) fn dims(&self) -> &[usize] {
        &self.dims[..self.rank]
    }
}

#[derive(Debug, Clone)]
pub struct GgufWeightTensorPayload<'a> {
    pub metadata: &'a GgufTensorMetadata,
    pub bytes: &'a [u8],
    pub dims: Vec<usize>,
    pub num_elements: usize,
    pub element_type: GgufWeightTensorElementType,
}

#[derive(Debug, Clone)]
pub struct GgufOwnedWeightTensorPayload {
    pub metadata: GgufTensorMetadata,
    pub dims: Vec<usize>,
    pub num_elements: usize,
    pub element_type: GgufWeightTensorElementType,
    mmap: Arc<Mmap>,
    start: usize,
    len: usize,
}

impl GgufOwnedWeightTensorPayload {
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[self.start..self.start + self.len]
    }

    /// Returns true when both handles name the exact same byte range in the
    /// same already-open GGUF mapping. This is stronger than comparing tensor
    /// names: tied weights may be requested independently by two prepared
    /// components, but must remain one physical host payload.
    #[cfg(test)]
    pub(crate) fn shares_backing_range(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.mmap, &other.mmap) && self.start == other.start && self.len == other.len
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_string(&self.metadata.name, "owned GGUF tensor name")?;
        bytes.add_vec(&self.metadata.dims, "owned GGUF tensor metadata dims")?;
        bytes.add_string(&self.metadata.type_name, "owned GGUF tensor type name")?;
        bytes.add_vec(&self.dims, "owned GGUF tensor dims")?;
        Ok(bytes.finish())
    }

    /// Shape-only lower bound for the heap metadata an owned mmap view keeps.
    /// The mapped tensor bytes themselves remain file-backed and are not a
    /// Rust heap allocation. Post-build reconciliation accounts for allocator
    /// capacity rounding above these exact logical string/vector lengths.
    pub(crate) fn quoted_retained_system_memory_bytes(
        metadata: &GgufTensorMetadata,
    ) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_usize(metadata.name.len(), "owned GGUF tensor name quote")?;
        bytes.add_usize(
            metadata
                .dims
                .len()
                .checked_mul(std::mem::size_of::<u64>())
                .ok_or_else(|| "owned GGUF tensor metadata dims quote overflowed".to_string())?,
            "owned GGUF tensor metadata dims quote",
        )?;
        bytes.add_usize(
            metadata.type_name.len(),
            "owned GGUF tensor type name quote",
        )?;
        bytes.add_usize(
            metadata
                .dims
                .len()
                .checked_mul(std::mem::size_of::<usize>())
                .ok_or_else(|| "owned GGUF tensor platform dims quote overflowed".to_string())?,
            "owned GGUF tensor platform dims quote",
        )?;
        Ok(bytes.finish())
    }
}

#[derive(Debug, Error)]
pub enum GgufTensorDataReadError {
    #[error(transparent)]
    InvalidRuntimeSource(#[from] GgmlRuntimeSourcePathError),
    #[error(transparent)]
    TensorIndexRead(#[from] GgufTensorIndexReadError),
    #[error(transparent)]
    MetadataRead(#[from] GgufMetadataReadError),
    #[error(
        "preflight tensor index path '{tensor_index_path}' does not match runtime source path '{runtime_source_path}'"
    )]
    PreflightPathMismatch {
        runtime_source_path: PathBuf,
        tensor_index_path: PathBuf,
    },
    #[error("could not inspect gguf runtime source metadata for '{path}': {source}")]
    SourceMetadata {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "could not open gguf runtime source file '{path}' for tensor materialization: {source}"
    )]
    OpenFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "could not memory-map gguf runtime source file '{path}' for tensor materialization: {source}"
    )]
    MapFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("mapped file length does not fit in u64 for '{path}': length={length}")]
    MappedLengthPlatformOverflow { path: PathBuf, length: usize },
    #[error(
        "could not reserve {requested_bytes} host bytes for gguf tensor '{tensor_name}' in '{path}': {reason}"
    )]
    HostAllocationFailed {
        path: PathBuf,
        tensor_name: String,
        requested_bytes: u64,
        reason: String,
    },
    #[error(
        "mapped file length mismatch for '{path}': mapped_len={mapped_len}, file_size={file_size}"
    )]
    MappedLengthMismatch {
        path: PathBuf,
        mapped_len: u64,
        file_size: u64,
    },
    #[error("gguf tensor data alignment is invalid for '{path}': alignment={alignment}")]
    InvalidTensorDataAlignment { path: PathBuf, alignment: u64 },
    #[error("gguf tensor '{tensor_name}' not found in '{path}'")]
    TensorNotFound { path: PathBuf, tensor_name: String },
    #[error(
        "gguf tensor index out of bounds in '{path}': tensor_id={tensor_id}, tensor_count={tensor_count}"
    )]
    TensorIndexOutOfBounds {
        path: PathBuf,
        tensor_id: usize,
        tensor_count: usize,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has offset before data section: tensor_offset={tensor_offset}, data_section_offset={data_section_offset}"
    )]
    TensorOffsetBeforeDataSection {
        path: PathBuf,
        tensor_name: String,
        tensor_offset: u64,
        data_section_offset: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' violates tensor-data alignment: tensor_offset={tensor_offset}, data_section_offset={data_section_offset}, alignment={alignment}"
    )]
    TensorOffsetAlignmentViolation {
        path: PathBuf,
        tensor_name: String,
        tensor_offset: u64,
        data_section_offset: u64,
        alignment: u64,
    },
    #[error("gguf tensor '{tensor_name}' offset does not fit usize in '{path}': offset={offset}")]
    TensorOffsetPlatformOverflow {
        path: PathBuf,
        tensor_name: String,
        offset: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' size does not fit usize in '{path}': size_bytes={size_bytes}"
    )]
    TensorSizePlatformOverflow {
        path: PathBuf,
        tensor_name: String,
        size_bytes: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has range overflow: offset={offset}, size_bytes={size_bytes}"
    )]
    TensorRangeOverflow {
        path: PathBuf,
        tensor_name: String,
        offset: u64,
        size_bytes: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' exceeds mapped file bounds: offset={offset}, size_bytes={size_bytes}, file_size={file_size}"
    )]
    TensorRangeOutOfBounds {
        path: PathBuf,
        tensor_name: String,
        offset: u64,
        size_bytes: u64,
        file_size: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has shape mismatch: expected={expected:?}, actual={actual:?}"
    )]
    TensorShapeMismatch {
        path: PathBuf,
        tensor_name: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has type mismatch: expected={expected}, actual={actual} ({type_name})"
    )]
    TensorTypeMismatch {
        path: PathBuf,
        tensor_name: String,
        expected: i32,
        actual: i32,
        type_name: String,
    },
    #[error("gguf tensor '{tensor_name}' in '{path}' has element-count overflow for dims {dims:?}")]
    TensorElementCountOverflow {
        path: PathBuf,
        tensor_name: String,
        dims: Vec<u64>,
    },
    #[error(
        "gguf tensor '{tensor_name}' element count does not fit usize in '{path}': num_elements={num_elements}"
    )]
    TensorElementCountPlatformOverflow {
        path: PathBuf,
        tensor_name: String,
        num_elements: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has storage-width mismatch: expected={expected_bytes}, actual={actual_bytes}"
    )]
    TensorStorageWidthMismatch {
        path: PathBuf,
        tensor_name: String,
        expected_bytes: u64,
        actual_bytes: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has storage-width overflow: num_elements={num_elements}, element_size_bytes={element_size_bytes}"
    )]
    TensorStorageWidthOverflow {
        path: PathBuf,
        tensor_name: String,
        num_elements: u64,
        element_size_bytes: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has offset not aligned to element width {element_size_bytes}: offset={offset}"
    )]
    TensorElementOffsetMisaligned {
        path: PathBuf,
        tensor_name: String,
        element_size_bytes: u64,
        offset: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has size not aligned to element width {element_size_bytes}: size_bytes={size_bytes}"
    )]
    TensorElementSizeMisaligned {
        path: PathBuf,
        tensor_name: String,
        element_size_bytes: u64,
        size_bytes: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' uses unsupported type for weight materialization: ggml_type={ggml_type} ({type_name})"
    )]
    TensorTypeUnsupportedForWeightMaterialization {
        path: PathBuf,
        tensor_name: String,
        ggml_type: i32,
        type_name: String,
    },
    #[error("gguf tensor '{tensor_name}' in '{path}' has invalid ggml type {ggml_type}")]
    InvalidGgmlType {
        path: PathBuf,
        tensor_name: String,
        ggml_type: i64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' uses quantized type without row traits for raw weight materialization: ggml_type={ggml_type} ({type_name})"
    )]
    QuantizedTensorMissingRowTraits {
        path: PathBuf,
        tensor_name: String,
        ggml_type: i32,
        type_name: String,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has row width not aligned to quant block size: ggml_type={ggml_type} ({type_name}), block_size={block_size}, ne0={ne0}"
    )]
    QuantizedTensorRowWidthNotBlockAligned {
        path: PathBuf,
        tensor_name: String,
        ggml_type: i32,
        type_name: String,
        block_size: u64,
        ne0: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has unsupported rank for weight materialization: rank={rank}, max_supported_rank={max_supported_rank}"
    )]
    TensorRankUnsupportedForWeightMaterialization {
        path: PathBuf,
        tensor_name: String,
        rank: usize,
        max_supported_rank: usize,
    },
    #[error(
        "gguf tensor '{tensor_name}' in '{path}' has dim that does not fit usize: dim_index={dim_index}, value={dim_value}"
    )]
    TensorDimPlatformOverflow {
        path: PathBuf,
        tensor_name: String,
        dim_index: usize,
        dim_value: u64,
    },
    #[error(
        "gguf tensor '{tensor_name}' payload length does not fit u64 in '{path}': payload_len={payload_len}"
    )]
    TensorPayloadLengthPlatformOverflow {
        path: PathBuf,
        tensor_name: String,
        payload_len: usize,
    },
    #[error(
        "gguf tensor '{tensor_name}' payload length mismatch in '{path}': expected_bytes={expected_bytes}, actual_bytes={actual_bytes}"
    )]
    TensorPayloadLengthMismatch {
        path: PathBuf,
        tensor_name: String,
        expected_bytes: u64,
        actual_bytes: u64,
    },
}

fn parse_tensor_alignment(
    path: &Path,
    alignment: Option<u32>,
) -> Result<u64, GgufTensorDataReadError> {
    let alignment = alignment
        .map(u64::from)
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT_BYTES);
    if alignment == 0 || !alignment.is_multiple_of(GGUF_MIN_ALIGNMENT_BYTES) {
        return Err(GgufTensorDataReadError::InvalidTensorDataAlignment {
            path: path.to_path_buf(),
            alignment,
        });
    }
    Ok(alignment)
}

fn validate_expected_shape(
    tensor: &GgufTensorMetadata,
    expected_shape: &[u64],
    path: &Path,
) -> Result<(), GgufTensorDataReadError> {
    if tensor.has_shape(expected_shape) {
        return Ok(());
    }
    Err(GgufTensorDataReadError::TensorShapeMismatch {
        path: path.to_path_buf(),
        tensor_name: tensor.name.clone(),
        expected: expected_shape.to_vec(),
        actual: tensor.dims.clone(),
    })
}

fn validate_tensor_type(
    tensor: &GgufTensorMetadata,
    expected_type: i32,
    path: &Path,
) -> Result<(), GgufTensorDataReadError> {
    if tensor.ggml_type == expected_type {
        return Ok(());
    }
    Err(GgufTensorDataReadError::TensorTypeMismatch {
        path: path.to_path_buf(),
        tensor_name: tensor.name.clone(),
        expected: expected_type,
        actual: tensor.ggml_type,
        type_name: tensor.type_name.clone(),
    })
}

fn checked_num_elements(
    tensor: &GgufTensorMetadata,
    path: &Path,
) -> Result<u64, GgufTensorDataReadError> {
    tensor
        .num_elements()
        .ok_or_else(|| GgufTensorDataReadError::TensorElementCountOverflow {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            dims: tensor.dims.clone(),
        })
}

fn validate_typed_tensor_storage(
    tensor: &GgufTensorMetadata,
    element_size_bytes: u64,
    path: &Path,
) -> Result<(), GgufTensorDataReadError> {
    if !tensor.offset_bytes.is_multiple_of(element_size_bytes) {
        return Err(GgufTensorDataReadError::TensorElementOffsetMisaligned {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            element_size_bytes,
            offset: tensor.offset_bytes,
        });
    }
    if !tensor.size_bytes.is_multiple_of(element_size_bytes) {
        return Err(GgufTensorDataReadError::TensorElementSizeMisaligned {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            element_size_bytes,
            size_bytes: tensor.size_bytes,
        });
    }

    let num_elements = checked_num_elements(tensor, path)?;
    let expected_bytes = num_elements
        .checked_mul(element_size_bytes)
        .ok_or_else(|| GgufTensorDataReadError::TensorStorageWidthOverflow {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            num_elements,
            element_size_bytes,
        })?;
    if expected_bytes != tensor.size_bytes {
        return Err(GgufTensorDataReadError::TensorStorageWidthMismatch {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            expected_bytes,
            actual_bytes: tensor.size_bytes,
        });
    }

    Ok(())
}

fn checked_row_major_ggml_tensor_bytes(
    tensor: &GgufTensorMetadata,
    ggml_type: i32,
    path: &Path,
) -> Result<u64, GgufTensorDataReadError> {
    let ne0 = *tensor.dims.first().ok_or_else(|| {
        GgufTensorDataReadError::TensorRankUnsupportedForWeightMaterialization {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            rank: tensor.rank(),
            max_supported_rank: GGUF_MAX_WEIGHT_TENSOR_RANK,
        }
    })?;
    let ggml_type = ffi::checked_ggml_type_i32(ggml_type).map_err(|error| {
        GgufTensorDataReadError::InvalidGgmlType {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            ggml_type: error.raw,
        }
    })?;
    let ne0_i64 =
        i64::try_from(ne0).map_err(|_| GgufTensorDataReadError::TensorElementCountOverflow {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            dims: tensor.dims.clone(),
        })?;
    let block_size = unsafe { ffi::ggml_blck_size(ggml_type) };
    if block_size <= 0 {
        return Err(GgufTensorDataReadError::QuantizedTensorMissingRowTraits {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            ggml_type,
            type_name: tensor.type_name.clone(),
        });
    }
    let block_size_u64 = u64::try_from(block_size).map_err(|_| {
        GgufTensorDataReadError::TensorElementCountOverflow {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            dims: tensor.dims.clone(),
        }
    })?;
    if ne0 % block_size_u64 != 0 {
        return Err(
            GgufTensorDataReadError::QuantizedTensorRowWidthNotBlockAligned {
                path: path.to_path_buf(),
                tensor_name: tensor.name.clone(),
                ggml_type,
                type_name: tensor.type_name.clone(),
                block_size: block_size_u64,
                ne0,
            },
        );
    }

    let row_size = unsafe { ffi::ggml_row_size(ggml_type, ne0_i64) };
    let rows = tensor
        .dims
        .iter()
        .skip(1)
        .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| GgufTensorDataReadError::TensorStorageWidthOverflow {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            num_elements: tensor.num_elements().unwrap_or(u64::MAX),
            element_size_bytes: row_size as u64,
        })?;
    (row_size as u64).checked_mul(rows).ok_or_else(|| {
        GgufTensorDataReadError::TensorStorageWidthOverflow {
            path: path.to_path_buf(),
            tensor_name: tensor.name.clone(),
            num_elements: rows,
            element_size_bytes: row_size as u64,
        }
    })
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        fs,
        path::{Path, PathBuf},
        sync::Arc,
    };

    use tempfile::NamedTempFile;

    use crate::ggml_runtime::{
        GgufMetadata, GgufMetadataValue, read_gguf_tensor_index_from_runtime_source,
        validate_ggml_runtime_source_path,
    };

    use super::{
        GgufTensorDataReadError, GgufTensorDataReader, GgufWeightTensorElementType,
        try_reserve_tensor_vec_with,
    };

    const GGUF_VERSION_V3: u32 = 3;
    const GGUF_TYPE_UINT32: u32 = 4;
    const GGML_TYPE_F32: i32 = 0;
    const GGML_TYPE_F16: i32 = 1;
    const GGML_TYPE_Q8_0: i32 = 8;

    struct TensorFixture<'a> {
        name: &'a str,
        dims: Vec<u64>,
        ggml_type: i32,
        payload: Vec<u8>,
        offset_override: Option<u64>,
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_i32(bytes: &mut Vec<u8>, value: i32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_gguf_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);
        bytes.extend_from_slice(value.as_bytes());
    }

    fn align_up_u64(value: u64, alignment: u64) -> u64 {
        debug_assert!(alignment > 0);
        (value + alignment - 1) & !(alignment - 1)
    }

    fn write_fixture(path: &Path, alignment: u32, tensors: &[TensorFixture<'_>]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        push_u32(&mut bytes, GGUF_VERSION_V3);
        push_u64(&mut bytes, tensors.len() as u64);
        push_u64(&mut bytes, 1); // n_kv

        push_gguf_string(&mut bytes, "general.alignment");
        push_u32(&mut bytes, GGUF_TYPE_UINT32);
        push_u32(&mut bytes, alignment);

        let mut running_offset = 0_u64;
        for tensor in tensors {
            let offset = tensor.offset_override.unwrap_or(running_offset);
            push_gguf_string(&mut bytes, tensor.name);
            push_u32(&mut bytes, tensor.dims.len() as u32);
            for dim in &tensor.dims {
                push_u64(&mut bytes, *dim);
            }
            push_i32(&mut bytes, tensor.ggml_type);
            push_u64(&mut bytes, offset);

            if tensor.offset_override.is_none() {
                running_offset =
                    align_up_u64(offset + tensor.payload.len() as u64, alignment as u64);
            }
        }

        let data_section_offset = align_up_u64(bytes.len() as u64, alignment as u64);
        bytes.resize(data_section_offset as usize, 0);

        let mut data_blob_size = 0_u64;
        for tensor in tensors {
            let offset = tensor
                .offset_override
                .unwrap_or_else(|| align_up_u64(data_blob_size, alignment as u64));
            let end = offset + tensor.payload.len() as u64;
            data_blob_size = data_blob_size.max(end);
        }
        let data_blob_size = align_up_u64(data_blob_size, alignment as u64);
        let mut data_blob = vec![0_u8; usize::try_from(data_blob_size).expect("blob size")];
        let mut implicit_cursor = 0_u64;
        for tensor in tensors {
            let offset = tensor.offset_override.unwrap_or_else(|| {
                let aligned = align_up_u64(implicit_cursor, alignment as u64);
                implicit_cursor = aligned + tensor.payload.len() as u64;
                aligned
            });
            let start = usize::try_from(offset).expect("tensor offset");
            let end = start + tensor.payload.len();
            data_blob[start..end].copy_from_slice(&tensor.payload);
        }

        bytes.extend_from_slice(&data_blob);
        fs::write(path, bytes).expect("write gguf fixture");
    }

    #[test]
    fn preflight_parts_rejects_tensor_index_from_other_source() {
        let file = NamedTempFile::new().expect("temp file");
        write_fixture(file.path(), 32, &[]);

        let runtime_source =
            validate_ggml_runtime_source_path(file.path()).expect("validate runtime source");
        let tensor_index = Arc::new(crate::GgufTensorIndex::empty_for_test(PathBuf::from(
            "other-source.gguf",
        )));

        let error = GgufTensorDataReader::from_preflight_parts(
            &runtime_source,
            &GgufMetadata::default(),
            tensor_index,
        )
        .expect_err("a tensor index from another source must fail closed");

        assert!(matches!(
            error,
            GgufTensorDataReadError::PreflightPathMismatch { .. }
        ));
    }

    #[test]
    fn preflight_parts_reuses_metadata_and_tensor_index() {
        let file = NamedTempFile::new().expect("temp file");
        write_fixture(
            file.path(),
            32,
            &[TensorFixture {
                name: "encoder.weight",
                dims: vec![1],
                ggml_type: GGML_TYPE_F32,
                payload: 1.0_f32.to_le_bytes().to_vec(),
                offset_override: None,
            }],
        );

        let runtime_source =
            validate_ggml_runtime_source_path(file.path()).expect("validate runtime source");
        let tensor_index = Arc::new(
            read_gguf_tensor_index_from_runtime_source(&runtime_source)
                .expect("read tensor index during preflight"),
        );
        let tensor_index_ptr = Arc::as_ptr(&tensor_index);
        let metadata = GgufMetadata::from_values_for_test(BTreeMap::from([(
            "general.alignment".to_string(),
            GgufMetadataValue::U32(64),
        )]));

        let reader =
            GgufTensorDataReader::from_preflight_parts(&runtime_source, &metadata, tensor_index)
                .expect("construct reader from preflight parts");

        assert_eq!(reader.tensor_data_alignment_bytes(), 64);
        assert_eq!(reader.tensor_index() as *const _, tensor_index_ptr);
        assert_eq!(reader.tensor_index().path(), runtime_source.path());
    }

    #[test]
    fn materializes_f32_and_f16_payloads() {
        let file = NamedTempFile::new().expect("temp file");
        let f32_values = [1.0_f32, -2.5_f32];
        let mut f32_bytes = Vec::new();
        for value in f32_values {
            f32_bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut f16_bytes = Vec::new();
        f16_bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
        f16_bytes.extend_from_slice(&0x3800_u16.to_le_bytes());

        write_fixture(
            file.path(),
            32,
            &[
                TensorFixture {
                    name: "encoder.f32",
                    dims: vec![2],
                    ggml_type: GGML_TYPE_F32,
                    payload: f32_bytes,
                    offset_override: None,
                },
                TensorFixture {
                    name: "encoder.f16",
                    dims: vec![2],
                    ggml_type: GGML_TYPE_F16,
                    payload: f16_bytes,
                    offset_override: None,
                },
            ],
        );

        let reader = GgufTensorDataReader::from_path(file.path()).expect("create tensor reader");
        let f32 = reader
            .host_tensor_f32_copy_by_name("encoder.f32", &[2])
            .expect("materialize f32");
        assert_eq!(f32, vec![1.0, -2.5]);

        let f16 = reader
            .host_tensor_f16_bits_copy_by_name("encoder.f16", &[2])
            .expect("materialize f16");
        assert_eq!(f16, vec![0x3c00, 0x3800]);

        let f32_by_id = reader
            .host_tensor_f32_copy_by_id(0, &[2])
            .expect("materialize f32 by id");
        assert_eq!(f32_by_id, vec![1.0, -2.5]);

        let f16_by_id = reader
            .host_tensor_f16_bits_copy_by_id(1, &[2])
            .expect("materialize f16 by id");
        assert_eq!(f16_by_id, vec![0x3c00, 0x3800]);

        let f32_payload = reader
            .weight_tensor_payload_by_name("encoder.f32")
            .expect("materialize f32 weight payload");
        assert_eq!(f32_payload.dims, vec![2]);
        assert_eq!(f32_payload.num_elements, 2);
        assert_eq!(f32_payload.element_type, GgufWeightTensorElementType::F32);

        for name in ["encoder.f32", "encoder.f16"] {
            let old = reader.weight_tensor_payload_by_name(name).unwrap();
            let view = reader.weight_tensor_view_by_name(name).unwrap();
            assert_eq!(view.dims(), old.dims.as_slice());
            assert_eq!(view.num_elements, old.num_elements);
            assert_eq!(view.element_type, old.element_type);
            assert_eq!(view.bytes.as_ptr(), old.bytes.as_ptr());
        }

        let f16_payload = reader
            .weight_tensor_payload_by_id(1)
            .expect("materialize f16 weight payload");
        assert_eq!(f16_payload.dims, vec![2]);
        assert_eq!(f16_payload.num_elements, 2);
        assert_eq!(f16_payload.element_type, GgufWeightTensorElementType::F16);

        let bytes = reader
            .host_tensor_bytes_copy_by_name("encoder.f32")
            .expect("materialize bytes");
        assert_eq!(bytes.len(), 8);

        let view = reader
            .host_tensor_f16_bits_by_name("encoder.f16", &[2])
            .expect("bind native F16 values");
        assert_eq!(&*view, f16);
        if cfg!(target_endian = "little") {
            assert_eq!(view.as_ptr().cast::<u8>(), f16_payload.bytes.as_ptr());
            assert_eq!(view.retained_bytes(), 0);
        }
        assert!(
            reader
                .host_tensor_f16_bits_by_name("encoder.f16", &[1])
                .is_err()
        );
        assert!(
            reader
                .host_tensor_f16_bits_by_name("encoder.f32", &[2])
                .is_err()
        );
        let pinned = view.clone();
        drop(view);
        drop(reader);
        assert_eq!(&*pinned, f16);
    }

    #[test]
    fn host_f16_bits_reject_partial_views_and_charge_transformed_storage() {
        let bytes = [0; 6];
        assert!(super::native_f16_bits(&bytes[..3]).is_none());
        assert!(
            super::native_f16_bits(&bytes[..4]).is_none()
                || super::native_f16_bits(&bytes[1..5]).is_none()
        );
        let owned = super::HostF16Bits::from(vec![0x3c00, 0x3800]);
        let shared = owned.clone();
        assert_eq!(owned.retained_bytes(), 4);
        assert_eq!(owned.as_ptr(), shared.as_ptr());
        assert_eq!(&*shared, &[0x3c00, 0x3800]);
    }

    #[test]
    fn materializes_quantized_weight_payload_without_dequantizing() {
        let file = NamedTempFile::new().expect("temp file");
        let q8_row = vec![0_u8; 34];
        write_fixture(
            file.path(),
            32,
            &[TensorFixture {
                name: "llm.q8",
                dims: vec![32, 1],
                ggml_type: GGML_TYPE_Q8_0,
                payload: q8_row.clone(),
                offset_override: None,
            }],
        );

        let reader = GgufTensorDataReader::from_path(file.path()).expect("create tensor reader");
        let payload = reader
            .weight_tensor_payload_by_name("llm.q8")
            .expect("materialize q8 payload");
        assert_eq!(payload.dims, vec![32]);
        assert_eq!(payload.num_elements, 32);
        assert_eq!(
            payload.element_type,
            GgufWeightTensorElementType::RawGgml {
                ggml_type: GGML_TYPE_Q8_0
            }
        );
        assert_eq!(payload.bytes, q8_row.as_slice());
        let view = reader.weight_tensor_view_by_name("llm.q8").unwrap();
        assert_eq!(view.dims(), payload.dims.as_slice());
        assert_eq!(view.num_elements, payload.num_elements);
        assert_eq!(view.element_type, payload.element_type);
        assert_eq!(view.bytes.as_ptr(), payload.bytes.as_ptr());
        let shared = reader.host_weight_bytes_by_name("llm.q8").unwrap();
        assert_eq!(shared.retained_bytes(), 0);
        assert_eq!(shared.as_ptr(), payload.bytes.as_ptr());
        drop(reader);
        assert_eq!(&shared[..], q8_row.as_slice());
    }

    #[test]
    fn stack_weight_view_rejects_invalid_storage_like_existing_api() {
        let file = NamedTempFile::new().unwrap();
        write_fixture(
            file.path(),
            32,
            &[TensorFixture {
                name: "encoder.weight",
                dims: vec![2],
                ggml_type: GGML_TYPE_F32,
                payload: vec![0; 8],
                offset_override: None,
            }],
        );
        let reader = GgufTensorDataReader::from_path(file.path()).unwrap();
        let original = reader.host_tensor_bytes_by_name("encoder.weight").unwrap();
        for (index, (dims, dtype, len)) in [
            (vec![], GGML_TYPE_F32, 8),
            (vec![1, 1, 1, 1, 1], GGML_TYPE_F32, 8),
            (vec![0], GGML_TYPE_F32, 8),
            (vec![2], -1, 8),
            (vec![2], GGML_TYPE_F32, 4),
            (vec![31], GGML_TYPE_Q8_0, 8),
        ]
        .into_iter()
        .enumerate()
        {
            let mut metadata = original.metadata.clone();
            metadata.dims = dims;
            metadata.ggml_type = dtype;
            let payload = super::GgufHostTensorPayload {
                metadata: &metadata,
                start: original.start,
                bytes: &original.bytes[..len],
            };
            let new = reader.weight_tensor_view_from_host(payload).unwrap_err();
            match index {
                0..=2 => assert!(matches!(
                    new,
                    GgufTensorDataReadError::TensorRankUnsupportedForWeightMaterialization { .. }
                )),
                3 => assert!(matches!(
                    new,
                    GgufTensorDataReadError::TensorTypeUnsupportedForWeightMaterialization { .. }
                )),
                4 => assert!(matches!(
                    new,
                    GgufTensorDataReadError::TensorPayloadLengthMismatch { .. }
                )),
                5 => assert!(matches!(
                    new,
                    GgufTensorDataReadError::QuantizedTensorRowWidthNotBlockAligned { .. }
                )),
                _ => unreachable!(),
            }
            let old = reader.weight_tensor_payload_from_host(payload).unwrap_err();
            assert_eq!(new.to_string(), old.to_string());
        }
    }

    #[test]
    fn fails_closed_on_shape_mismatch() {
        let file = NamedTempFile::new().expect("temp file");
        let mut f32_bytes = Vec::new();
        f32_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        f32_bytes.extend_from_slice(&2.0_f32.to_le_bytes());

        write_fixture(
            file.path(),
            32,
            &[TensorFixture {
                name: "encoder.weight",
                dims: vec![2],
                ggml_type: GGML_TYPE_F32,
                payload: f32_bytes,
                offset_override: None,
            }],
        );

        let reader = GgufTensorDataReader::from_path(file.path()).expect("create tensor reader");
        let error = reader
            .host_tensor_f32_copy_by_name("encoder.weight", &[1, 2])
            .expect_err("shape mismatch must fail");
        assert!(matches!(
            error,
            GgufTensorDataReadError::TensorShapeMismatch { .. }
        ));
    }

    #[test]
    fn fails_closed_on_type_mismatch() {
        let file = NamedTempFile::new().expect("temp file");
        let mut f16_bytes = Vec::new();
        f16_bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
        f16_bytes.extend_from_slice(&0x3800_u16.to_le_bytes());

        write_fixture(
            file.path(),
            32,
            &[TensorFixture {
                name: "encoder.weight",
                dims: vec![2],
                ggml_type: GGML_TYPE_F16,
                payload: f16_bytes,
                offset_override: None,
            }],
        );

        let reader = GgufTensorDataReader::from_path(file.path()).expect("create tensor reader");
        let error = reader
            .host_tensor_f32_copy_by_name("encoder.weight", &[2])
            .expect_err("type mismatch must fail");
        assert!(matches!(
            error,
            GgufTensorDataReadError::TensorTypeMismatch { .. }
        ));
    }

    #[test]
    fn fails_closed_on_alignment_invalid_offset() {
        let file = NamedTempFile::new().expect("temp file");
        let mut f32_bytes = Vec::new();
        f32_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        f32_bytes.extend_from_slice(&2.0_f32.to_le_bytes());

        write_fixture(
            file.path(),
            32,
            &[TensorFixture {
                name: "encoder.weight",
                dims: vec![2],
                ggml_type: GGML_TYPE_F32,
                payload: f32_bytes,
                offset_override: Some(4),
            }],
        );

        let error = GgufTensorDataReader::from_path(file.path())
            .expect_err("misaligned tensor offset must fail during tensor-index read");
        assert!(matches!(error, GgufTensorDataReadError::TensorIndexRead(_)));
    }

    #[test]
    fn fallible_host_tensor_reservation_preserves_typed_capacity_failure() {
        let error = try_reserve_tensor_vec_with::<f32>(
            Path::new("fixture.gguf"),
            "large.weight",
            1024,
            |_values, _elements| Err("injected reserve failure".to_string()),
        )
        .expect_err("injected reserve failure must be returned");
        assert!(matches!(
            error,
            GgufTensorDataReadError::HostAllocationFailed {
                requested_bytes: 4096,
                ..
            }
        ));
    }

    #[test]
    fn host_tensor_reservation_byte_count_is_checked_before_allocating() {
        let error = try_reserve_tensor_vec_with::<u64>(
            Path::new("fixture.gguf"),
            "overflow.weight",
            usize::MAX,
            |_values, _elements| panic!("overflow must fail before reserve is called"),
        )
        .expect_err("byte-count overflow must fail closed");
        assert!(matches!(
            error,
            GgufTensorDataReadError::HostAllocationFailed {
                requested_bytes: u64::MAX,
                ..
            }
        ));
    }
}
