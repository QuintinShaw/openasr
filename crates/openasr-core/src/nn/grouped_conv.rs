//! Grouped convolution for the WavLM positional encoder.

use crate::ggml_runtime::{GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuTensor};

/// Group descriptor for `grouped_conv_1d`: each entry is one group's kernel
/// tensor in ggml `conv_1d` layout `[kernel, in_per_group, out_per_group]`.
pub(crate) struct GroupedConv1dParams {
    pub groups: usize,
    /// Time dimension (ne0) of the contiguous `[T, in_channels]` input.
    pub time: usize,
    pub in_per_group: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
}

/// Arbitrary-groups Conv1d via a per-group loop of `conv_1d` over channel-sliced
/// views + `concat`. `data` is ggml `[T, in_channels]` (time fastest within each
/// channel row); `group_kernels[g]` is `[kernel, in_per_group, out_per_group]`.
/// Returns `[T_out, out_channels]`. The channel slicing assumes `data` is
/// contiguous (the caller `cont`s it first if needed).
pub(crate) fn grouped_conv_1d<'a, E, F>(
    graph: &GgmlCpuGraphBuilder<'a>,
    data: GgmlCpuTensor<'a>,
    group_kernels: &[GgmlCpuTensor<'a>],
    params: &GroupedConv1dParams,
    step: &'static str,
    map_err: F,
) -> Result<GgmlCpuTensor<'a>, E>
where
    F: Fn(&'static str, GgmlCpuGraphError) -> E + Copy,
{
    debug_assert_eq!(group_kernels.len(), params.groups);
    let element = std::mem::size_of::<f32>();
    let t = params.time;
    let mut group_outputs = Vec::with_capacity(params.groups);
    // `g` indexes `group_kernels` AND computes per-group byte offsets into `data`,
    // so a range loop is clearest here.
    #[allow(clippy::needless_range_loop)]
    for g in 0..params.groups {
        // View this group's `in_per_group` channels: ne1-slice of [T, in_channels].
        let in_view = graph
            .view_2d(
                data,
                t,
                params.in_per_group,
                t * element,
                g * params.in_per_group * t * element,
            )
            .map_err(|source| map_err(step, source))?;
        let in_view = graph
            .cont(in_view)
            .map_err(|source| map_err(step, source))?;
        let conv = graph
            .conv_1d(
                group_kernels[g],
                in_view,
                params.stride,
                params.padding,
                params.dilation,
            )
            .map_err(|source| map_err(step, source))?;
        let conv = graph.cont(conv).map_err(|source| map_err(step, source))?;
        group_outputs.push(conv);
    }
    let mut grouped = group_outputs[0];
    for &next in &group_outputs[1..] {
        grouped = graph
            .concat(grouped, next, 1)
            .map_err(|source| map_err(step, source))?;
    }
    Ok(grouped)
}
