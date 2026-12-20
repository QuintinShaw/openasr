//! Three causal stride-two convolutions. Keep just the last input row per
//! stage. The frequency axis always has two left zeros and one right zero.
use super::graph::{run, weight};
use crate::ggml_runtime::{GgmlCpuGraphRunner, GgmlLoadedWeightContext, GgufTensorDataReader};

pub(super) struct Filters(Vec<(Vec<f32>, Vec<f32>)>);
impl Filters {
    pub(super) fn load(reader: &GgufTensorDataReader) -> Result<Self, String> {
        let mut layers = Vec::new();
        for stem in [
            "conv_in",
            "layers.0.depthwise_conv",
            "layers.1.depthwise_conv",
        ] {
            let read = |suffix: &str, dims: &[u64]| {
                reader
                    .host_tensor_f32_copy_by_name(
                        &format!("encoder.subsampling.{stem}.{suffix}"),
                        dims,
                    )
                    .map_err(|e| e.to_string())
            };
            // Transpose to [kernel_y, kernel_x, channel] for contiguous vector operations.
            let raw = read("weight", &[3, 3, 1, 256])?;
            let kernel = (0..raw.len()).map(|i| raw[i % 256 * 9 + i / 256]).collect();
            layers.push((kernel, read("bias", &[256])?));
        }
        Ok(Self(layers))
    }
}

#[derive(Default)]
pub(super) struct Subsampling([Vec<f32>; 3]);
impl Subsampling {
    pub(super) fn apply(
        &mut self,
        runner: &mut GgmlCpuGraphRunner,
        w: &GgmlLoadedWeightContext,
        filters: &Filters,
        mut x: Vec<f32>,
    ) -> Result<Vec<f32>, String> {
        let mut width = 128;
        for (i, (kernel, bias)) in filters.0.iter().enumerate() {
            let channels = if i == 0 { 1 } else { 256 };
            let stride = width * channels;
            let height = x.len() / stride;
            let last = &mut self.0[i];
            let pad = if last.is_empty() { 2 } else { 1 };
            let next_width = width / 2 + 1;
            let next_height = (height + pad - 1) / 2;
            let mut y = vec![0.; next_width * next_height * 256];
            for (index, dst) in y.chunks_exact_mut(256).enumerate() {
                dst.copy_from_slice(bias);
                let t = index / next_width * 2;
                let f = index % next_width * 2;
                for dt in 0..3 {
                    let row = if t + dt >= pad {
                        &x[(t + dt - pad) * stride..]
                    } else if pad == 1 {
                        &last[..]
                    } else {
                        continue;
                    };
                    for df in 0..3 {
                        if f + df < 2 || f + df >= width + 2 {
                            continue;
                        }
                        let src = &row[(f + df - 2) * channels..][..channels];
                        let coeff = &kernel[(dt * 3 + df) * 256..][..256];
                        if channels == 1 {
                            for c in 0..256 {
                                dst[c] += src[0] * coeff[c];
                            }
                        } else {
                            for c in 0..256 {
                                dst[c] += src[c] * coeff[c];
                            }
                        }
                    }
                }
            }
            last.clear();
            last.extend_from_slice(&x[x.len() - stride..]);
            width = next_width;
            if i == 0 {
                for a in &mut y {
                    *a = a.max(0.);
                }
                x = y;
            } else {
                let mut g = runner.start_graph();
                let name = format!("encoder.subsampling.layers.{}.pointwise_conv", i - 1);
                let project = || -> Result<_, crate::ggml_runtime::GgmlCpuGraphError> {
                    let a = g.new_tensor_2d_f32(256, y.len() / 256, "depthwise")?;
                    let matrix = g.reshape_2d(weight(w, &format!("{name}.weight"))?, 256, 256)?;
                    let b =
                        g.relu(g.add(g.mul_mat(matrix, a)?, weight(w, &format!("{name}.bias"))?)?)?;
                    Ok((a, b))
                };
                let (a, b) = project().map_err(|e| e.to_string())?;
                x = run(&mut g, &[(a, &y)], &[(b, y.len())])
                    .map_err(|e| e.to_string())?
                    .remove(0);
            }
        }
        // PyTorch flattens channel-major, frequency-minor within each frame.
        let mut flat = vec![0.; x.len()];
        for (frame, out) in x.chunks_exact(4352).zip(flat.chunks_exact_mut(4352)) {
            for c in 0..256 {
                for f in 0..17 {
                    out[c * 17 + f] = frame[f * 256 + c];
                }
            }
        }
        Ok(flat)
    }
}
