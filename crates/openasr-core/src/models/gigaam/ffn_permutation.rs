//! Deterministic hidden-unit permutation for quantized GigaAM feed-forward
//! projections.
//!
//! SiLU is elementwise, so permuting a feed-forward block's hidden units
//! (`in_proj` rows, its bias, and `out_proj` columns) leaves the block function
//! unchanged in exact arithmetic while grouping similarly scaled columns inside
//! the block-quantization groups of `out_proj`. The saved F16 checkpoint remains
//! the source of truth: the order is derived from each original `out_proj`
//! column's squared norm with F64 accumulation and stable index tie-breaking.
//! Only quantized imports apply the transform; FP16 packs stay byte-identical
//! to the source checkpoint.

use std::collections::BTreeMap;

use crate::models::local_source_import::SafetensorsFile;
use crate::nn::half::f16_bits_to_f32;

const ENCODER_PREFIX: &str = "model.encoder.encoder.encoders.";

pub(super) struct FfnPermutations {
    orders: BTreeMap<String, Vec<usize>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FfnPart {
    InWeight,
    InBias,
    OutWeight,
    OutBias,
}

fn ffn_tensor(name: &str) -> Option<(&str, FfnPart)> {
    if !name.starts_with(ENCODER_PREFIX) || !name.contains(".feed_forward") {
        return None;
    }
    let (stem, ext) = name.rsplit_once('.')?;
    let (base, leaf) = stem.rsplit_once('.')?;
    let kind = match (leaf, ext) {
        ("in_proj", "weight") => FfnPart::InWeight,
        ("in_proj", "bias") => FfnPart::InBias,
        ("out_proj", "weight") => FfnPart::OutWeight,
        ("out_proj", "bias") => FfnPart::OutBias,
        _ => return None,
    };
    Some((&name[..base.len() + 1], kind))
}

fn f16_squared_column_norms(bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f64>, String> {
    let expected = rows
        .checked_mul(cols)
        .and_then(|count| count.checked_mul(2))
        .ok_or("GigaAM FFN out_proj size overflow")?;
    if bytes.len() != expected || cols == 0 || rows == 0 {
        return Err("invalid GigaAM FFN out_proj payload".into());
    }
    let mut sums = vec![0_f64; cols];
    for row in bytes.chunks_exact(cols * 2) {
        for (column, pair) in row.chunks_exact(2).enumerate() {
            let value = f64::from(f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])));
            if !value.is_finite() {
                return Err("non-finite GigaAM FFN out_proj weight".into());
            }
            sums[column] += value * value;
        }
    }
    Ok(sums)
}

impl FfnPermutations {
    pub(super) fn from_source(source: &SafetensorsFile) -> Result<Self, String> {
        let mut orders = BTreeMap::new();
        for tensor in &source.header().tensors {
            let Some((prefix, kind)) = ffn_tensor(&tensor.name) else {
                continue;
            };
            if kind != FfnPart::OutWeight {
                continue;
            }
            if tensor.dtype != "F16" || tensor.shape.len() != 2 {
                return Err("invalid GigaAM FFN out_proj tensor".into());
            }
            let rows = usize::try_from(tensor.shape[0])
                .map_err(|_| "GigaAM FFN out_proj row count overflow")?;
            let cols = usize::try_from(tensor.shape[1])
                .map_err(|_| "GigaAM FFN out_proj column count overflow")?;
            let bytes = source
                .tensor_data(tensor)
                .map_err(|_| "GigaAM FFN out_proj payload unavailable")?;
            let sums = f16_squared_column_norms(bytes, rows, cols)?;
            let mut order: Vec<usize> = (0..cols).collect();
            order.sort_by(|&left, &right| sums[left].total_cmp(&sums[right]));
            if orders.insert(prefix.to_owned(), order).is_some() {
                return Err("duplicate GigaAM FFN prefix".into());
            }
        }
        let mut pairs = 0_usize;
        for tensor in &source.header().tensors {
            let Some((prefix, kind)) = ffn_tensor(&tensor.name) else {
                continue;
            };
            if !matches!(
                kind,
                FfnPart::InWeight | FfnPart::InBias | FfnPart::OutWeight
            ) {
                continue;
            }
            let order = orders
                .get(prefix)
                .ok_or("missing GigaAM FFN out_proj permutation source")?;
            if tensor.dtype != "F16" || tensor.shape.is_empty() {
                return Err("invalid quantized GigaAM FFN tensor".into());
            }
            let expected = if kind == FfnPart::OutWeight {
                tensor.shape.get(1)
            } else {
                tensor.shape.first()
            }
            .and_then(|&dim| usize::try_from(dim).ok())
            .ok_or("invalid GigaAM FFN permutation dimension")?;
            if order.len() != expected || order.is_empty() {
                return Err("GigaAM FFN permutation dimension mismatch".into());
            }
            pairs += 1;
        }
        if pairs == 0 {
            return Err("GigaAM source has no feed-forward projections".into());
        }
        Ok(Self { orders })
    }

    /// Return the permuted F16 payload for an FFN transport tensor, or `None`
    /// when the tensor is outside the FFN projections or needs no change.
    pub(super) fn transform(
        &self,
        name: &str,
        dtype: &str,
        shape: &[u64],
        bytes: &[u8],
    ) -> Result<Option<Vec<u8>>, String> {
        let Some((prefix, kind)) = ffn_tensor(name) else {
            return Ok(None);
        };
        if !matches!(
            kind,
            FfnPart::InWeight | FfnPart::InBias | FfnPart::OutWeight
        ) {
            return Ok(None);
        }
        let order = self
            .orders
            .get(prefix)
            .ok_or("missing GigaAM FFN permutation")?;
        if dtype != "F16" {
            return Err("GigaAM FFN permutation requires F16 source weights".into());
        }
        match kind {
            FfnPart::InBias => {
                let values =
                    usize::try_from(*shape.first().ok_or("missing GigaAM FFN bias shape")?)
                        .map_err(|_| "GigaAM FFN bias size overflow")?;
                if shape.len() != 1
                    || bytes.len() != values.checked_mul(2).ok_or("GigaAM FFN bias overflow")?
                    || order.len() != values
                {
                    return Err("invalid GigaAM FFN bias for permutation".into());
                }
                let mut output = Vec::with_capacity(bytes.len());
                for &index in order {
                    output.extend_from_slice(&bytes[index * 2..index * 2 + 2]);
                }
                Ok(Some(output))
            }
            FfnPart::InWeight => {
                if shape.len() != 2 {
                    return Err("invalid GigaAM FFN in_proj shape".into());
                }
                let rows =
                    usize::try_from(shape[0]).map_err(|_| "GigaAM FFN in_proj row overflow")?;
                let cols =
                    usize::try_from(shape[1]).map_err(|_| "GigaAM FFN in_proj column overflow")?;
                let row_bytes = cols.checked_mul(2).ok_or("GigaAM FFN row overflow")?;
                let expected = rows
                    .checked_mul(row_bytes)
                    .ok_or("GigaAM FFN in_proj size overflow")?;
                if rows == 0 || cols == 0 || bytes.len() != expected || order.len() != rows {
                    return Err("invalid GigaAM FFN in_proj for permutation".into());
                }
                let mut output = Vec::with_capacity(bytes.len());
                for &index in order {
                    output.extend_from_slice(&bytes[index * row_bytes..(index + 1) * row_bytes]);
                }
                Ok(Some(output))
            }
            FfnPart::OutWeight => {
                if shape.len() != 2 {
                    return Err("invalid GigaAM FFN out_proj shape".into());
                }
                let rows =
                    usize::try_from(shape[0]).map_err(|_| "GigaAM FFN out_proj row overflow")?;
                let cols =
                    usize::try_from(shape[1]).map_err(|_| "GigaAM FFN out_proj column overflow")?;
                let row_bytes = cols.checked_mul(2).ok_or("GigaAM FFN row overflow")?;
                let expected = rows
                    .checked_mul(row_bytes)
                    .ok_or("GigaAM FFN out_proj size overflow")?;
                if rows == 0 || cols == 0 || bytes.len() != expected || order.len() != cols {
                    return Err("invalid GigaAM FFN out_proj for permutation".into());
                }
                let mut output = Vec::with_capacity(bytes.len());
                for row in bytes.chunks_exact(row_bytes) {
                    for &index in order {
                        output.extend_from_slice(&row[index * 2..index * 2 + 2]);
                    }
                }
                Ok(Some(output))
            }
            FfnPart::OutBias => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bits(value: f32) -> [u8; 2] {
        crate::nn::half::f32_to_f16_bits(value).to_le_bytes()
    }

    fn encode_f16(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|&value| f16_bits(value)).collect()
    }

    fn decode_f16(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|pair| f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
            .collect()
    }

    fn permutations(orders: BTreeMap<String, Vec<usize>>) -> FfnPermutations {
        FfnPermutations { orders }
    }

    fn prefix() -> &'static str {
        "model.encoder.encoder.encoders.0.layers.0.feed_forward1."
    }

    #[test]
    fn column_norm_order_breaks_ties_stably_and_ignores_sign() {
        let bytes = encode_f16(&[
            1.0, -2.0, 0.5, 3.0, //
            -1.0, 2.0, 0.5, -3.0,
        ]);
        let sums = f16_squared_column_norms(&bytes, 2, 4).unwrap();
        assert_eq!(sums, vec![2.0, 8.0, 0.5, 18.0]);
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|&left, &right| sums[left].total_cmp(&sums[right]));
        assert_eq!(order, vec![2, 0, 1, 3]);
    }

    #[test]
    fn in_proj_rows_and_bias_and_out_proj_columns_follow_the_same_order() {
        let map = permutations(BTreeMap::from([(prefix().to_owned(), vec![2, 0, 1])]));
        let bias_name = format!("{}in_proj.bias", prefix());
        let in_bias = encode_f16(&[10.0, 20.0, 30.0]);
        let permuted_bias = permutations(BTreeMap::from([(prefix().to_owned(), vec![2, 0, 1])]))
            .transform(&bias_name, "F16", &[3], &in_bias)
            .unwrap()
            .unwrap();
        assert_eq!(decode_f16(&permuted_bias), vec![30.0, 10.0, 20.0]);

        let in_weight_name = format!("{}in_proj.weight", prefix());
        let in_weight = encode_f16(&[
            1.0, 2.0, //
            3.0, 4.0, //
            5.0, 6.0,
        ]);
        let permuted_in = map
            .transform(&in_weight_name, "F16", &[3, 2], &in_weight)
            .unwrap()
            .unwrap();
        assert_eq!(decode_f16(&permuted_in), vec![5.0, 6.0, 1.0, 2.0, 3.0, 4.0]);

        let out_weight_name = format!("{}out_proj.weight", prefix());
        let out_weight = encode_f16(&[
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0,
        ]);
        let permuted_out = map
            .transform(&out_weight_name, "F16", &[2, 3], &out_weight)
            .unwrap()
            .unwrap();
        assert_eq!(
            decode_f16(&permuted_out),
            vec![3.0, 1.0, 2.0, 6.0, 4.0, 5.0]
        );

        let out_bias_name = format!("{}out_proj.bias", prefix());
        assert!(
            map.transform(&out_bias_name, "F16", &[2], &encode_f16(&[1.0, 2.0]))
                .unwrap()
                .is_none()
        );

        let raw_weights = |a: &[f32], b: &[f32], c: &[f32], d: &[f32]| {
            let mut output = vec![0_f64; d.len()];
            for (row, &bias) in b.iter().enumerate() {
                let input = [1.25_f32, -0.75];
                let pre = input
                    .iter()
                    .enumerate()
                    .map(|(col, &x)| f64::from(a[row * 2 + col]) * f64::from(x))
                    .sum::<f64>()
                    + f64::from(bias);
                let silu = pre / (1.0 + (-pre).exp());
                let hidden = b.len();
                for (col, value) in output.iter_mut().enumerate() {
                    *value += silu * f64::from(c[col * hidden + row]);
                }
            }
            output
                .iter()
                .zip(d)
                .map(|(value, &bias)| *value + f64::from(bias))
                .collect::<Vec<_>>()
        };
        let a = [1.0_f32, -2.0, 0.5, 3.0, -1.0, 1.5];
        let b = [0.25_f32, -0.5, 0.75];
        let c = [0.5_f32, -0.25, 0.5, 0.125, 0.25, -0.5];
        let d = [0.25_f32, -0.5];
        let original = raw_weights(&a, &b, &c, &d);
        let pa = decode_f16(
            &map.transform(&in_weight_name, "F16", &[3, 2], &encode_f16(&a))
                .unwrap()
                .unwrap(),
        );
        let pb = decode_f16(
            &map.transform(&bias_name, "F16", &[3], &encode_f16(&b))
                .unwrap()
                .unwrap(),
        );
        let pc = decode_f16(
            &map.transform(&out_weight_name, "F16", &[2, 3], &encode_f16(&c))
                .unwrap()
                .unwrap(),
        );
        let permuted = raw_weights(&pa, &pb, &pc, &d);
        for (left, right) in original.iter().zip(&permuted) {
            assert!((left - right).abs() < 1e-12, "{left} vs {right}");
        }
    }

    #[test]
    fn rejects_non_f16_and_bad_shapes() {
        let map = permutations(BTreeMap::from([(prefix().to_owned(), vec![0])]));
        let name = format!("{}in_proj.weight", prefix());
        assert!(map.transform(&name, "F32", &[1, 1], &[0; 4]).is_err());
        assert!(map.transform(&name, "F16", &[1, 2], &[0; 4]).is_ok());
        assert!(map.transform(&name, "F16", &[2, 1], &[0; 4]).is_err());
    }
}
