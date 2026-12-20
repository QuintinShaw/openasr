//! Source inventory for the 0.6B checkpoint. Shapes are in Safetensors order.
//! Validate before squeezing the last dimension of 1x1 convolution matrices.
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StorageRole {
    Vector,
    Frontend,
    Acoustic,
    Predictor,
    Table,
    Classifier,
}

#[derive(Debug, Clone)]
pub(crate) struct SourceTensor {
    pub(crate) shape: Vec<u64>,
    pub(crate) role: StorageRole,
}

impl SourceTensor {
    pub(super) fn runtime_dims(&self) -> Vec<u64> {
        let mut dims = self.shape.clone();
        // Pointwise convolutions execute as matrices. Keep depthwise/strided kernels intact.
        if self.role == StorageRole::Acoustic && dims.len() == 3 && dims.last() == Some(&1) {
            dims.pop();
        }
        dims.reverse();
        dims
    }
}

pub(crate) fn inventory() -> BTreeMap<String, SourceTensor> {
    use StorageRole::*;
    let mut out = BTreeMap::new();
    let mut add = |name: String, shape: &[u64], role| {
        let previous = out.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                role,
            },
        );
        debug_assert!(previous.is_none());
    };
    for (prefix, rows, cols, role) in [
        ("encoder.subsampling.linear", 1024, 4352, Frontend),
        ("encoder_projector", 640, 1024, Predictor),
        ("decoder.decoder_projector", 640, 640, Predictor),
        ("prompt_projector.linear_1", 2048, 1152, Predictor),
        ("prompt_projector.linear_2", 1024, 2048, Predictor),
        ("joint.head", 13088, 640, Classifier),
    ] {
        add(format!("{prefix}.weight"), &[rows, cols], role);
        add(format!("{prefix}.bias"), &[rows], Vector);
    }
    add("decoder.embedding.weight".into(), &[13088, 640], Table);
    add(
        "encoder.subsampling.conv_in.weight".into(),
        &[256, 1, 3, 3],
        Frontend,
    );
    add("encoder.subsampling.conv_in.bias".into(), &[256], Vector);
    for i in 0..2 {
        for (name, dims) in [
            ("depthwise_conv", [256, 1, 3, 3]),
            ("pointwise_conv", [256, 256, 1, 1]),
        ] {
            let base = format!("encoder.subsampling.layers.{i}.{name}");
            add(format!("{base}.weight"), &dims, Frontend);
            add(format!("{base}.bias"), &[256], Vector);
        }
        for suffix in ["ih", "hh"] {
            add(
                format!("decoder.lstm.weight_{suffix}_l{i}"),
                &[2560, 640],
                Predictor,
            );
            add(format!("decoder.lstm.bias_{suffix}_l{i}"), &[2560], Vector);
        }
    }
    for layer in 0..24 {
        let base = format!("encoder.layers.{layer}");
        for norm in [
            "conv.norm",
            "norm_conv",
            "norm_feed_forward1",
            "norm_feed_forward2",
            "norm_out",
            "norm_self_att",
        ] {
            for suffix in ["weight", "bias"] {
                add(format!("{base}.{norm}.{suffix}"), &[1024], Vector);
            }
        }
        for branch in [1, 2] {
            let ff = format!("{base}.feed_forward{branch}");
            add(format!("{ff}.linear1.weight"), &[4096, 1024], Acoustic);
            add(format!("{ff}.linear2.weight"), &[1024, 4096], Acoustic);
        }
        for projection in ["k", "o", "q", "relative_k", "v"] {
            add(
                format!("{base}.self_attn.{projection}_proj.weight"),
                &[1024, 1024],
                Acoustic,
            );
        }
        for uv in ["u", "v"] {
            add(format!("{base}.self_attn.bias_{uv}"), &[8, 128], Vector);
        }
        add(
            format!("{base}.conv.depthwise_conv.weight"),
            &[1024, 1, 9],
            Frontend,
        );
        add(
            format!("{base}.conv.pointwise_conv1.weight"),
            &[2048, 1024, 1],
            Acoustic,
        );
        add(
            format!("{base}.conv.pointwise_conv2.weight"),
            &[1024, 1024, 1],
            Acoustic,
        );
    }
    out
}

pub(crate) fn validate_source<'a>(
    tensors: impl IntoIterator<Item = (&'a str, &'a [u64])>,
) -> Result<(), String> {
    let mut expected = inventory();
    for (name, shape) in tensors {
        let Some(spec) = expected.remove(name) else {
            return Err("unexpected or duplicate Nemotron streaming tensor".into());
        };
        if spec.shape != shape {
            return Err(format!("invalid Nemotron streaming shape for {name}"));
        }
    }
    if let Some((name, _)) = expected.first_key_value() {
        return Err(format!("missing Nemotron streaming tensor {name}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_incomplete_or_ambiguous_sources() {
        let all = inventory();
        assert_eq!(all.len(), 655);
        let entries = || all.iter().map(|(k, v)| (k.as_str(), v.shape.as_slice()));
        assert_eq!(
            entries()
                .map(|(_, s)| s.iter().product::<u64>())
                .sum::<u64>(),
            637_997_088
        );
        validate_source(entries()).unwrap();
        assert!(validate_source(entries().skip(1)).is_err());
        assert!(validate_source(entries().chain(entries().take(1))).is_err());
        assert!(
            validate_source(entries().map(|(k, s)| if k == "joint.head.weight" {
                (k, &[640, 13088][..])
            } else {
                (k, s)
            }))
            .is_err()
        );
        assert_eq!(
            all["encoder.layers.23.self_attn.bias_u"].role,
            StorageRole::Vector
        );
    }
}
