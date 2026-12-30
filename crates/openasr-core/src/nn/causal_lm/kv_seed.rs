use super::Qwen3AsrLayerKvCacheState;
use crate::ggml_runtime::{GgmlCpuGraphError, GgmlKvElementType};
use crate::nn::decoder::LlmResidentKvArena;
use crate::nn::half::f32_slice_to_f16_bits;

pub(super) fn seed_qwen_batched_resident_kv_arena(
    resident_kv_arena: &mut LlmResidentKvArena,
    head_dim: usize,
    max_positions: usize,
    kv_heads: usize,
    prefix_lengths: &[usize],
    layer_kv_by_sequence: &[&[Qwen3AsrLayerKvCacheState]],
    resident_element_type: GgmlKvElementType,
) -> Result<(), GgmlCpuGraphError> {
    if prefix_lengths.is_empty() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "batched resident KV seed sequence count must be positive",
        });
    }
    if layer_kv_by_sequence.len() != prefix_lengths.len() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "batched resident KV seed sequence count mismatch",
        });
    }
    seed_qwen_resident_kv_planes(
        resident_kv_arena,
        head_dim,
        max_positions,
        kv_heads,
        prefix_lengths,
        layer_kv_by_sequence,
        resident_element_type,
        None,
    )
}

pub(super) fn qwen_batched_seed_written_prefix_lengths(
    layer_kv_by_sequence: &[&[Qwen3AsrLayerKvCacheState]],
) -> Result<Vec<usize>, GgmlCpuGraphError> {
    if layer_kv_by_sequence.is_empty() {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "batched resident KV seed sequence count must be positive",
        });
    }
    let mut prefix_lengths = Vec::with_capacity(layer_kv_by_sequence.len());
    for sequence_layers in layer_kv_by_sequence {
        let first_layer = sequence_layers
            .first()
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "batched resident KV seed layer count mismatch",
            })?;
        let first_history = first_layer.full_history_storage().map_err(|_| {
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "batched resident KV seed host cache storage invalid",
            }
        })?;
        let prefix_length = first_history.written_positions;
        for layer in *sequence_layers {
            let history =
                layer
                    .full_history_storage()
                    .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                        reason: "batched resident KV seed host cache storage invalid",
                    })?;
            if history.written_positions != prefix_length {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "batched resident KV seed layer prefix mismatch",
                });
            }
        }
        prefix_lengths.push(prefix_length);
    }
    Ok(prefix_lengths)
}

fn qwen_resident_kv_plane_elems(
    head_dim: usize,
    max_positions: usize,
    kv_heads: usize,
) -> Result<usize, GgmlCpuGraphError> {
    head_dim
        .checked_mul(max_positions)
        .and_then(|n| n.checked_mul(kv_heads))
        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
            reason: "batched resident KV slot plane size overflow",
        })
}

pub(super) fn seed_qwen_batched_resident_kv_slot(
    resident_kv_arena: &mut LlmResidentKvArena,
    head_dim: usize,
    max_positions: usize,
    kv_heads: usize,
    slot_index: usize,
    cache_position: usize,
    layer_kv: &[Qwen3AsrLayerKvCacheState],
    resident_element_type: GgmlKvElementType,
) -> Result<(), GgmlCpuGraphError> {
    seed_qwen_resident_kv_planes(
        resident_kv_arena,
        head_dim,
        max_positions,
        kv_heads,
        &[cache_position],
        &[layer_kv],
        resident_element_type,
        Some(slot_index),
    )
}

// A slot stages one plane and uploads at an offset. A full seed stages all
// sequences together so each layer still gets exactly two whole-tensor writes.
fn seed_qwen_resident_kv_planes(
    resident: &mut LlmResidentKvArena,
    head_dim: usize,
    max_positions: usize,
    kv_heads: usize,
    prefixes: &[usize],
    sequences: &[&[Qwen3AsrLayerKvCacheState]],
    resident_type: GgmlKvElementType,
    slot: Option<usize>,
) -> Result<(), GgmlCpuGraphError> {
    use GgmlCpuGraphError::UnsupportedInputs;
    macro_rules! seed_error {
        ($detail:literal) => {
            UnsupportedInputs {
                reason: if slot.is_some() {
                    concat!("batched resident KV slot seed ", $detail)
                } else {
                    concat!("batched resident KV seed ", $detail)
                },
            }
        };
    }
    if sequences
        .iter()
        .any(|layers| layers.len() != resident.layers.len())
    {
        return Err(seed_error!("layer count mismatch"));
    }
    let host = sequences[0]
        .first()
        .map(|cache| cache.element_type())
        .unwrap_or(GgmlKvElementType::F32);
    if sequences
        .iter()
        .any(|layers| layers.iter().any(|cache| cache.element_type() != host))
    {
        return Err(seed_error!("host element type mismatch"));
    }
    let q8 = match (host, resident_type) {
        (GgmlKvElementType::F32, GgmlKvElementType::F16) => false,
        (GgmlKvElementType::Q8_0, GgmlKvElementType::Q8_0) => true,
        _ => return Err(seed_error!("host/resident element type pair unsupported")),
    };
    // Offsets and strides count f32 elements or packed q8 bytes, respectively.
    let (plane_len, tensor_len, offset) = if let Some(index) = slot {
        let len = if q8 {
            host.plane_nbytes(head_dim, max_positions, kv_heads)
                .map_err(|_| UnsupportedInputs {
                    reason: "batched resident KV q8 slot plane size overflow",
                })?
        } else {
            qwen_resident_kv_plane_elems(head_dim, max_positions, kv_heads)?
        };
        let offset = index.checked_mul(len).ok_or(UnsupportedInputs {
            reason: if q8 {
                "batched resident KV q8 slot seed offset overflow"
            } else {
                "batched resident KV slot seed offset overflow"
            },
        })?;
        (len, len, Some(offset))
    } else {
        let elems = qwen_resident_kv_plane_elems(head_dim, max_positions, kv_heads)?;
        let bytes = host
            .plane_nbytes(head_dim, max_positions, kv_heads)
            .map_err(|_| seed_error!("plane byte size overflow"))?;
        let tensor_elems = elems
            .checked_mul(sequences.len())
            .ok_or(seed_error!("tensor size overflow"))?;
        let tensor_bytes = bytes
            .checked_mul(sequences.len())
            .ok_or(seed_error!("tensor byte size overflow"))?;
        if q8 {
            (bytes, tensor_bytes, None)
        } else {
            (elems, tensor_elems, None)
        }
    };

    let layout = SeedLayout {
        head_dim,
        max_positions,
        kv_heads,
        host,
        plane_len,
        tensor_len,
        slot,
    };
    for (layer_index, layer) in resident.layers.iter().enumerate() {
        let planes = layout.stage_layer(layer_index, prefixes, sequences)?;
        match planes {
            Planes::F32(k, v) => {
                if let Some(offset) = offset {
                    resident.arena.set_f16_bits_slice_with_offset(
                        layer.key,
                        offset,
                        &f32_slice_to_f16_bits(&k),
                        "qwen_llm_resident_kv_slot_seed_key",
                    )?;
                    resident.arena.set_f16_bits_slice_with_offset(
                        layer.value,
                        offset,
                        &f32_slice_to_f16_bits(&v),
                        "qwen_llm_resident_kv_slot_seed_value",
                    )?;
                } else {
                    resident.arena.set_f16_bits_slice(
                        layer.key,
                        &f32_slice_to_f16_bits(&k),
                        "qwen_llm_resident_kv_seed_key",
                    )?;
                    resident.arena.set_f16_bits_slice(
                        layer.value,
                        &f32_slice_to_f16_bits(&v),
                        "qwen_llm_resident_kv_seed_value",
                    )?;
                }
            }
            Planes::Q8(k, v) => {
                if let Some(offset) = offset {
                    resident.arena.set_bytes_slice_with_offset(
                        layer.key,
                        offset,
                        &k,
                        "qwen_llm_resident_kv_slot_seed_key",
                    )?;
                    resident.arena.set_bytes_slice_with_offset(
                        layer.value,
                        offset,
                        &v,
                        "qwen_llm_resident_kv_slot_seed_value",
                    )?;
                } else {
                    resident.arena.set_bytes_slice(
                        layer.key,
                        &k,
                        "qwen_llm_resident_kv_seed_key",
                    )?;
                    resident.arena.set_bytes_slice(
                        layer.value,
                        &v,
                        "qwen_llm_resident_kv_seed_value",
                    )?;
                }
            }
        }
    }
    Ok(())
}

enum Planes {
    F32(Vec<f32>, Vec<f32>),
    Q8(Vec<u8>, Vec<u8>),
}

// A plane is head-major. The unit is an element for F32 and a byte for Q8_0.
#[derive(Clone, Copy)]
struct SeedLayout {
    head_dim: usize,
    max_positions: usize,
    kv_heads: usize,
    host: GgmlKvElementType,
    plane_len: usize,
    tensor_len: usize,
    slot: Option<usize>,
}
impl SeedLayout {
    fn stage_layer(
        self,
        layer_index: usize,
        prefixes: &[usize],
        sequences: &[&[Qwen3AsrLayerKvCacheState]],
    ) -> Result<Planes, GgmlCpuGraphError> {
        use GgmlCpuGraphError::UnsupportedInputs;
        let Self {
            head_dim,
            max_positions,
            kv_heads,
            host,
            plane_len,
            tensor_len,
            slot,
        } = self;
        let q8 = host == GgmlKvElementType::Q8_0;
        // Preserve the distinct static diagnostics of slot and whole-arena seeds.
        macro_rules! plane_error {
            ($detail:literal) => {
                plane_error!($detail, $detail)
            };
            ($detail:literal, $slot_detail:literal) => {
                UnsupportedInputs {
                    reason: match (q8, slot.is_some()) {
                        (false, false) => concat!("batched resident KV seed ", $detail),
                        (true, false) => concat!("batched resident KV q8 seed ", $detail),
                        (false, true) => concat!("batched resident KV slot ", $slot_detail),
                        (true, true) => concat!("batched resident KV q8 slot ", $slot_detail),
                    },
                }
            };
        }
        let mut planes = if q8 {
            Planes::Q8(vec![0; tensor_len], vec![0; tensor_len])
        } else {
            Planes::F32(vec![0.0; tensor_len], vec![0.0; tensor_len])
        };
        for (index, (layers, &prefix)) in sequences.iter().zip(prefixes).enumerate() {
            let history = layers[layer_index].full_history_storage().map_err(|_| {
                plane_error!(
                    "host cache storage invalid",
                    "seed host cache storage invalid"
                )
            })?;
            if history.head_dim != head_dim
                || history.kv_heads != kv_heads
                || history.max_positions > max_positions
                || prefix > history.max_positions
            {
                return Err(plane_error!(
                    "host cache shape mismatch",
                    "seed host cache shape mismatch"
                ));
            }
            if history.written_positions != prefix {
                return Err(plane_error!(
                    "written prefix mismatch",
                    "seed written prefix mismatch"
                ));
            }
            let head_ranges = |row: usize, host_len: usize, keys: usize, values: usize| {
                if keys != host_len || values != host_len {
                    return Err(plane_error!(
                        "host cache plane length mismatch",
                        "seed host cache plane length mismatch"
                    ));
                }
                let start = index
                    .checked_mul(plane_len)
                    .ok_or(plane_error!("plane offset overflow"))?;
                let source = history
                    .max_positions
                    .checked_mul(row)
                    .ok_or(plane_error!("source stride overflow"))?;
                let target = max_positions
                    .checked_mul(row)
                    .ok_or(plane_error!("target stride overflow"))?;
                let width = prefix
                    .checked_mul(row)
                    .ok_or(plane_error!("prefix size overflow"))?;
                Ok((0..kv_heads).map(move |head| {
                    let src = head
                        .checked_mul(source)
                        .ok_or(plane_error!("source offset overflow"))?;
                    let src_end = src
                        .checked_add(width)
                        .ok_or(plane_error!("source end overflow"))?;
                    let dst = head
                        .checked_mul(target)
                        .and_then(|offset| start.checked_add(offset))
                        .ok_or(plane_error!("target offset overflow"))?;
                    let dst_end = dst
                        .checked_add(width)
                        .ok_or(plane_error!("target end overflow"))?;
                    Ok((src..src_end, dst..dst_end))
                }))
            };
            match &mut planes {
                Planes::F32(k, v) => {
                    let keys = history
                        .keys_f32
                        .ok_or(plane_error!("missing f32 keys", "seed missing f32 keys"))?;
                    let values = history.values_f32.ok_or(plane_error!(
                        "missing f32 values",
                        "seed missing f32 values"
                    ))?;
                    let len =
                        qwen_resident_kv_plane_elems(head_dim, history.max_positions, kv_heads)?;
                    let ranges = head_ranges(head_dim, len, keys.len(), values.len())?;
                    copy_qwen_kv_prefix(k, v, keys, values, ranges)?;
                }
                Planes::Q8(k, v) => {
                    let keys = history
                        .keys_q8
                        .ok_or(plane_error!("missing q8 keys", "seed missing q8 keys"))?;
                    let values = history
                        .values_q8
                        .ok_or(plane_error!("missing q8 values", "seed missing q8 values"))?;
                    let row = host
                        .row_nbytes(head_dim)
                        .map_err(|_| plane_error!("row size overflow"))?;
                    let len = host
                        .plane_nbytes(head_dim, history.max_positions, kv_heads)
                        .map_err(|_| plane_error!("host plane size overflow"))?;
                    let ranges = head_ranges(row, len, keys.len(), values.len())?;
                    copy_qwen_kv_prefix(k, v, keys, values, ranges)?;
                }
            }
        }
        Ok(planes)
    }
}

fn copy_qwen_kv_prefix<T: Copy>(
    key_plane: &mut [T],
    value_plane: &mut [T],
    keys: &[T],
    values: &[T],
    ranges: impl Iterator<
        Item = Result<(std::ops::Range<usize>, std::ops::Range<usize>), GgmlCpuGraphError>,
    >,
) -> Result<(), GgmlCpuGraphError> {
    for head in ranges {
        let (source, target) = head?;
        key_plane[target.clone()].copy_from_slice(&keys[source.clone()]);
        value_plane[target].copy_from_slice(&values[source]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_seed_preserves_packed_head_rows_and_zero_fills_each_sequence_tail() {
        let host = GgmlKvElementType::Q8_0;
        let row = host.row_nbytes(32).unwrap();
        let plane_len = 2 * 3 * row;
        let mut a = Qwen3AsrLayerKvCacheState::new_with_element_type(2, 2, 32, host).unwrap();
        let mut b = Qwen3AsrLayerKvCacheState::new_with_element_type(2, 2, 32, host).unwrap();
        let values = |x: f32| std::array::from_fn::<_, 64, _>(|i| x + i as f32);
        a.write(0, &values(1.), &values(2.)).unwrap();
        b.write(0, &values(3.), &values(4.)).unwrap();
        b.write(1, &values(5.), &values(6.)).unwrap();
        let (a, b) = ([a], [b]);
        let layout = SeedLayout {
            head_dim: 32,
            max_positions: 3,
            kv_heads: 2,
            host,
            plane_len,
            tensor_len: 2 * plane_len,
            slot: None,
        };
        let Planes::Q8(keys, values) = layout.stage_layer(0, &[1, 2], &[&a, &b]).unwrap() else {
            panic!("unexpected seed conversion")
        };
        for (index, layers) in [&a, &b].into_iter().enumerate() {
            let history = layers[0].full_history_storage().unwrap();
            let width = history.written_positions * row;
            for (packed, source) in [
                (&keys, history.keys_q8.unwrap()),
                (&values, history.values_q8.unwrap()),
            ] {
                for head in 0..2 {
                    let target = index * plane_len + head * 3 * row;
                    let start = head * 2 * row;
                    assert_eq!(
                        &packed[target..target + width],
                        &source[start..start + width]
                    );
                    assert!(
                        packed[target + width..target + 3 * row]
                            .iter()
                            .all(|&byte| byte == 0)
                    );
                }
            }
        }
        let slot = SeedLayout {
            slot: Some(1),
            tensor_len: plane_len,
            ..layout
        };
        let Planes::Q8(k, v) = slot.stage_layer(0, &[2], &[&b]).unwrap() else {
            panic!("unexpected slot conversion")
        };
        assert_eq!(k, keys[plane_len..]);
        assert_eq!(v, values[plane_len..]);
    }
}
