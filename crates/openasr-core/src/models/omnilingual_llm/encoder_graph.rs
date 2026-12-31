//! OmniASR LLM encoder graph (diagnostic all-F32 path).
//!
//! Dedicated graph for the encoder subset: one global waveform layer norm,
//! the 7-layer conv frontend (per-frame LayerNorm over channels), feature
//! projection, grouped positional conv, the 24 pre-norm transformer layers
//! (shared `wav2vec2_stable_layer_norm_encoder_layer`), final encoder norm,
//! hidden-state output, and the linear projection to decoder dimension with
//! bias and no activation. There is no CTC head and no decoder.
//!
//! All pack tensors are loaded arena-resident as F32 (dequantized host copy),
//! so parity runs from exact fp32 weights on the diagnostic path.
//! ggml layout convention: conv stages use `[T, channels]` (time fastest);
//! the transformer and norms use `[features, T]` (features fastest), which
//! makes both outputs frame-major in memory, matching the golden buffers.

use crate::VerifiedPack;
use crate::ggml_runtime::{
    ArenaAllocError, GGML_TYPE_F16, GGML_TYPE_F32, GgmlCpuGraphBackend, GgmlCpuGraphConfig,
    GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlCpuTensor, GgmlStaticTensor, GgmlStaticTensorArena,
    GgufTensorDataReader, alloc_static_f32 as arena_alloc_static_f32,
    build_runtime_tensor_reader_from_preflight, upload_static_f32 as arena_upload_static_f32,
};
use crate::models::runtime_contract::optional_u64_scalar;
use crate::models::wav2vec2_ctc::graph_config::wav2vec2_ctc_encoder_graph_config;
use crate::nn::norm::{AffineLayerNormSteps, apply_affine_layer_norm};
use crate::nn::wav2vec2::{
    Wav2Vec2EncoderLayerConfig, Wav2Vec2EncoderLayerWeights,
    wav2vec2_stable_layer_norm_encoder_layer,
};

const LAYER_NORM_EPSILON: f32 = 1.0e-5;
const WAVEFORM_NORM_EPSILON: f64 = 1.0e-5;
const GRAPH_NODES_PER_LAYER_UPPER_BOUND: usize = 256;
const GRAPH_FIXED_NODE_UPPER_BOUND: usize = 2_048;
/// Strides of the fixed 7-layer wav2vec2 feature extractor. Kernels are read
/// from the pack tensors; strides are architectural constants of the family.
const FEATURE_EXTRACTOR_CONV_STRIDE: [usize; 7] = [5, 2, 2, 2, 2, 2, 2];

#[derive(Debug, thiserror::Error)]
pub(crate) enum OmnilingualLlmEncoderError {
    #[error("omnilingual-llm encoder graph build failed at '{step}': {source}")]
    GraphBuildFailed {
        step: &'static str,
        source: GgmlCpuGraphError,
    },
    #[error("omnilingual-llm encoder graph execution failed: {reason}")]
    GraphExecutionFailed { reason: String },
    #[error("omnilingual-llm encoder shape error: {reason}")]
    Shape { reason: String },
    #[error("omnilingual-llm encoder pack read failed: {reason}")]
    Load { reason: String },
}

fn bf(step: &'static str) -> impl Fn(GgmlCpuGraphError) -> OmnilingualLlmEncoderError {
    move |source| OmnilingualLlmEncoderError::GraphBuildFailed { step, source }
}

fn bf2(step: &'static str, source: GgmlCpuGraphError) -> OmnilingualLlmEncoderError {
    OmnilingualLlmEncoderError::GraphBuildFailed { step, source }
}

fn shape_err(reason: impl Into<String>) -> OmnilingualLlmEncoderError {
    OmnilingualLlmEncoderError::Shape {
        reason: reason.into(),
    }
}

/// Attention geometry (heads x head_dim must equal the hidden size). The
/// importer stores the geometry as pack metadata and the graph reads it
/// from there. This caller configuration is the fallback for packs that
/// carry no such metadata (direct writer packs in tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OmnilingualLlmAttentionConfig {
    pub attention_heads: usize,
    pub head_dim: usize,
}

/// Frame-major outputs: `hidden_states[frame * hidden_dim + h]` and
/// `projected[frame * projection_dim + p]`.
#[derive(Debug, Clone)]
pub(crate) struct OmnilingualLlmEncoderOutput {
    pub frames: usize,
    pub hidden_dim: usize,
    pub projection_dim: usize,
    pub hidden_states: Vec<f32>,
    pub projected: Vec<f32>,
}

/// One global layer norm over the whole waveform: population variance,
/// epsilon 1e-5, computed in f64 (mirrors the upstream inference pipeline
/// preprocessing; distinct from the wav2vec2 frontend epsilon).
pub(crate) fn normalize_waveform_global(
    samples: &[f32],
) -> Result<Vec<f32>, OmnilingualLlmEncoderError> {
    if samples.is_empty() {
        return Err(shape_err("waveform normalization received no samples"));
    }
    let n = samples.len() as f64;
    let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let var = samples
        .iter()
        .map(|&x| {
            let d = f64::from(x) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / (var + WAVEFORM_NORM_EPSILON).sqrt();
    Ok(samples
        .iter()
        .map(|&x| ((f64::from(x) - mean) * inv_std) as f32)
        .collect())
}

struct HostTensor {
    dims: Vec<usize>,
    values: Vec<f32>,
}

fn meta_dims(
    reader: &GgufTensorDataReader,
    name: &str,
) -> Result<Vec<usize>, OmnilingualLlmEncoderError> {
    let tensor = reader
        .tensor_index()
        .get(name)
        .ok_or_else(|| shape_err(format!("pack is missing tensor '{name}'")))?;
    tensor
        .dims
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| shape_err(format!("tensor '{name}' dim {d} overflows usize")))
        })
        .collect()
}

fn load_named(
    reader: &GgufTensorDataReader,
    name: &str,
    expected_dims: &[usize],
) -> Result<HostTensor, OmnilingualLlmEncoderError> {
    let tensor = reader
        .tensor_index()
        .get(name)
        .ok_or_else(|| shape_err(format!("pack is missing tensor '{name}'")))?;
    // The fixture runs the diagnostic path only: stored F32 or F16,
    // dequantized to an exact host F32 copy. Quantized storage execution
    // belongs to a later production change.
    if tensor.ggml_type != GGML_TYPE_F32 && tensor.ggml_type != GGML_TYPE_F16 {
        return Err(shape_err(format!(
            "tensor '{name}' stored type {} is outside the diagnostic {{F32, F16}} set",
            tensor.type_name
        )));
    }
    if tensor.dims.len() != expected_dims.len()
        || tensor
            .dims
            .iter()
            .zip(expected_dims)
            .any(|(&stored, &expected)| stored != expected as u64)
    {
        return Err(shape_err(format!(
            "tensor '{name}' dims {:?} do not match expected {expected_dims:?}",
            tensor.dims
        )));
    }
    let expected_shape: Vec<u64> = expected_dims.iter().map(|&d| d as u64).collect();
    let values = reader
        .host_tensor_f32_copy_dequantized_by_name(name, &expected_shape)
        .map_err(|e| OmnilingualLlmEncoderError::Load {
            reason: format!("tensor '{name}': {e}"),
        })?;
    let count: usize = expected_dims.iter().product();
    if values.len() != count {
        return Err(shape_err(format!(
            "tensor '{name}' decoded {} values for {count} elements",
            values.len()
        )));
    }
    Ok(HostTensor {
        dims: expected_dims.to_vec(),
        values,
    })
}

fn alloc_static(
    arena: &GgmlStaticTensorArena,
    tensor: &HostTensor,
    name: &str,
    step: &'static str,
) -> Result<GgmlStaticTensor, OmnilingualLlmEncoderError> {
    arena_alloc_static_f32(arena, &tensor.dims, tensor.values.len(), step, false).map_err(|e| {
        match e {
            ArenaAllocError::Graph(source) => {
                OmnilingualLlmEncoderError::GraphBuildFailed { step, source }
            }
            ArenaAllocError::UnsupportedRank(dims) => {
                shape_err(format!("tensor '{name}' has unsupported rank {dims:?}"))
            }
        }
    })
}

fn upload_static(
    arena: &mut GgmlStaticTensorArena,
    tensor: GgmlStaticTensor,
    host: &HostTensor,
    step: &'static str,
) -> Result<(), OmnilingualLlmEncoderError> {
    arena_upload_static_f32(arena, tensor, &host.values, step)
        .map_err(|source| OmnilingualLlmEncoderError::GraphBuildFailed { step, source })
}

struct FeHandles {
    conv_weight: GgmlStaticTensor,
    conv_bias: GgmlStaticTensor,
    norm_weight: GgmlStaticTensor,
    norm_bias: GgmlStaticTensor,
    kernel: usize,
    in_channels: usize,
    out_channels: usize,
}

struct LayerHandles {
    q_weight: GgmlStaticTensor,
    q_bias: GgmlStaticTensor,
    k_weight: GgmlStaticTensor,
    k_bias: GgmlStaticTensor,
    v_weight: GgmlStaticTensor,
    v_bias: GgmlStaticTensor,
    out_weight: GgmlStaticTensor,
    out_bias: GgmlStaticTensor,
    attn_norm_weight: GgmlStaticTensor,
    attn_norm_bias: GgmlStaticTensor,
    ffn_up_weight: GgmlStaticTensor,
    ffn_up_bias: GgmlStaticTensor,
    ffn_down_weight: GgmlStaticTensor,
    ffn_down_bias: GgmlStaticTensor,
    final_norm_weight: GgmlStaticTensor,
    final_norm_bias: GgmlStaticTensor,
}

pub(crate) struct OmnilingualLlmEncoderGraph {
    runner: GgmlCpuGraphRunner,
    arena: GgmlStaticTensorArena,
    hidden_dim: usize,
    proj_out_dim: usize,
    attention_heads: usize,
    head_dim: usize,
    feature_extractor: Vec<FeHandles>,
    fp_norm_weight: GgmlStaticTensor,
    fp_norm_bias: GgmlStaticTensor,
    fp_proj_weight: GgmlStaticTensor,
    fp_proj_bias: GgmlStaticTensor,
    posconv_weight: GgmlStaticTensor,
    posconv_bias: GgmlStaticTensor,
    pos_kernel: usize,
    pos_in_per_group: usize,
    pos_groups: usize,
    encoder_norm_weight: GgmlStaticTensor,
    encoder_norm_bias: GgmlStaticTensor,
    layers: Vec<LayerHandles>,
    proj_weight: GgmlStaticTensor,
    proj_bias: GgmlStaticTensor,
}

impl OmnilingualLlmEncoderGraph {
    /// Load every runtime tensor from a verified pack as arena-resident F32.
    /// Dimensions are inferred from the pack tensor shapes; attention
    /// geometry comes from pack metadata when present and from the caller
    /// configuration otherwise.
    pub(crate) fn new(
        pack: &VerifiedPack,
        backend: GgmlCpuGraphBackend,
        attention: OmnilingualLlmAttentionConfig,
    ) -> Result<Self, OmnilingualLlmEncoderError> {
        let reader = build_runtime_tensor_reader_from_preflight(pack.preflight()).map_err(|e| {
            OmnilingualLlmEncoderError::Load {
                reason: format!("runtime tensor reader: {e}"),
            }
        })?;

        // ----- infer dimensions from pack tensor shapes -----
        let hidden_dim = meta_dims(&reader, "enc.norm.weight")?;
        let hidden_dim = match hidden_dim.as_slice() {
            [h] => *h,
            other => {
                return Err(shape_err(format!(
                    "enc.norm.weight dims {other:?} != [hidden]"
                )));
            }
        };
        let fe_single = |name: &str| -> Result<usize, OmnilingualLlmEncoderError> {
            match meta_dims(&reader, name)?.as_slice() {
                [v] => Ok(*v),
                other => Err(shape_err(format!("'{name}' dims {other:?} != [n]"))),
            }
        };
        let fe_channels = fe_single("enc.fp.norm.weight")?;
        let proj_out_dim = fe_single("enc.proj.bias")?;

        let pos_dims = meta_dims(&reader, "enc.posconv.weight")?;
        let (pos_kernel, pos_in_per_group) = match pos_dims.as_slice() {
            [kernel, in_per_group, out] if *out == hidden_dim => (*kernel, *in_per_group),
            other => {
                return Err(shape_err(format!(
                    "enc.posconv.weight dims {other:?} != [kernel, in_per_group, hidden={hidden_dim}]"
                )));
            }
        };
        if pos_in_per_group == 0 || hidden_dim % pos_in_per_group != 0 {
            return Err(shape_err(format!(
                "hidden {hidden_dim} is not a multiple of pos-conv in_per_group {pos_in_per_group}"
            )));
        }
        let pos_groups = hidden_dim / pos_in_per_group;

        let mut fe_layers = 0usize;
        while reader
            .tensor_index()
            .get(&format!("enc.fe.{fe_layers}.conv.weight"))
            .is_some()
        {
            fe_layers += 1;
        }
        if fe_layers == 0 || fe_layers > FEATURE_EXTRACTOR_CONV_STRIDE.len() {
            return Err(shape_err(format!(
                "frontend conv layer count {fe_layers} is outside 1..={}",
                FEATURE_EXTRACTOR_CONV_STRIDE.len()
            )));
        }
        let mut n_layers = 0usize;
        while reader
            .tensor_index()
            .get(&format!("enc.blk.{n_layers}.attn.q.weight"))
            .is_some()
        {
            n_layers += 1;
        }
        if n_layers == 0 {
            return Err(shape_err("pack has no encoder layers"));
        }
        let ffn_dim = match meta_dims(&reader, "enc.blk.0.ffn.up.weight")?.as_slice() {
            [in_dim, out_dim] if *in_dim == hidden_dim => *out_dim,
            other => {
                return Err(shape_err(format!(
                    "enc.blk.0.ffn.up.weight dims {other:?} != [hidden={hidden_dim}, ffn]"
                )));
            }
        };
        let metadata = pack.preflight().metadata();
        let pack_heads = optional_u64_scalar(metadata, "omnilingual_llm.n_heads")
            .map_err(|error| shape_err(format!("omnilingual_llm.n_heads metadata: {error}")))?;
        let pack_head_dim = optional_u64_scalar(metadata, "omnilingual_llm.head_dim")
            .map_err(|error| shape_err(format!("omnilingual_llm.head_dim metadata: {error}")))?;
        let attention = match (pack_heads, pack_head_dim) {
            (Some(heads), Some(head_dim)) => OmnilingualLlmAttentionConfig {
                attention_heads: usize::try_from(heads).map_err(|_| {
                    shape_err("omnilingual_llm.n_heads metadata overflows usize".to_string())
                })?,
                head_dim: usize::try_from(head_dim).map_err(|_| {
                    shape_err("omnilingual_llm.head_dim metadata overflows usize".to_string())
                })?,
            },
            (None, None) => attention,
            _ => {
                return Err(shape_err(
                    "pack metadata carries only one of omnilingual_llm.n_heads and \
                     omnilingual_llm.head_dim"
                        .to_string(),
                ));
            }
        };
        if attention.attention_heads == 0
            || attention.head_dim == 0
            || attention.attention_heads * attention.head_dim != hidden_dim
        {
            return Err(shape_err(format!(
                "attention {}x{} does not cover hidden {hidden_dim}",
                attention.attention_heads, attention.head_dim
            )));
        }
        // Cross-validate every declared pack dimension against the tensor
        // shapes when the pack carries metadata. Direct-writer test packs
        // may omit metadata; importer packs always carry the full set.
        for (key, expected) in [
            ("omnilingual_llm.n_layers", n_layers),
            ("omnilingual_llm.hidden_size", hidden_dim),
            ("omnilingual_llm.ffn_dim", ffn_dim),
            ("omnilingual_llm.n_fe_layers", fe_layers),
            ("omnilingual_llm.fe_channels", fe_channels),
            ("omnilingual_llm.proj_out_dim", proj_out_dim),
            ("omnilingual_llm.pos_conv_kernel", pos_kernel),
            ("omnilingual_llm.pos_conv_in_per_group", pos_in_per_group),
            ("omnilingual_llm.pos_conv_groups", pos_groups),
        ] {
            let declared = optional_u64_scalar(metadata, key)
                .map_err(|error| shape_err(format!("{key} metadata: {error}")))?;
            if let Some(declared) = declared
                && declared != expected as u64
            {
                return Err(shape_err(format!(
                    "{key} metadata {declared} != tensor-derived {expected}"
                )));
            }
        }

        // ----- load host tensors (exact F32 copies) -----
        struct FeHost {
            conv: HostTensor,
            conv_bias: HostTensor,
            norm_weight: HostTensor,
            norm_bias: HostTensor,
            kernel: usize,
            in_channels: usize,
        }
        let mut fe_hosts = Vec::with_capacity(fe_layers);
        for i in 0..fe_layers {
            let in_channels = if i == 0 { 1 } else { fe_channels };
            let kernel = match meta_dims(&reader, &format!("enc.fe.{i}.conv.weight"))?.as_slice() {
                [k, _, _] => *k,
                other => {
                    return Err(shape_err(format!(
                        "enc.fe.{i}.conv.weight dims {other:?} != [kernel, in, out]"
                    )));
                }
            };
            fe_hosts.push(FeHost {
                conv: load_named(
                    &reader,
                    &format!("enc.fe.{i}.conv.weight"),
                    &[kernel, in_channels, fe_channels],
                )?,
                conv_bias: load_named(&reader, &format!("enc.fe.{i}.conv.bias"), &[fe_channels])?,
                norm_weight: load_named(&reader, &format!("enc.fe.{i}.gn.weight"), &[fe_channels])?,
                norm_bias: load_named(&reader, &format!("enc.fe.{i}.gn.bias"), &[fe_channels])?,
                kernel,
                in_channels,
            });
        }
        let fp_norm_weight = load_named(&reader, "enc.fp.norm.weight", &[fe_channels])?;
        let fp_norm_bias = load_named(&reader, "enc.fp.norm.bias", &[fe_channels])?;
        let fp_proj_weight = load_named(&reader, "enc.fp.proj.weight", &[fe_channels, hidden_dim])?;
        let fp_proj_bias = load_named(&reader, "enc.fp.proj.bias", &[hidden_dim])?;
        let posconv_weight = load_named(
            &reader,
            "enc.posconv.weight",
            &[pos_kernel, pos_in_per_group, hidden_dim],
        )?;
        let posconv_bias = load_named(&reader, "enc.posconv.bias", &[hidden_dim])?;
        let encoder_norm_weight = load_named(&reader, "enc.norm.weight", &[hidden_dim])?;
        let encoder_norm_bias = load_named(&reader, "enc.norm.bias", &[hidden_dim])?;

        struct LayerHost {
            q_weight: HostTensor,
            q_bias: HostTensor,
            k_weight: HostTensor,
            k_bias: HostTensor,
            v_weight: HostTensor,
            v_bias: HostTensor,
            out_weight: HostTensor,
            out_bias: HostTensor,
            attn_norm_weight: HostTensor,
            attn_norm_bias: HostTensor,
            ffn_up_weight: HostTensor,
            ffn_up_bias: HostTensor,
            ffn_down_weight: HostTensor,
            ffn_down_bias: HostTensor,
            final_norm_weight: HostTensor,
            final_norm_bias: HostTensor,
        }
        let mut layer_hosts = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let n = |suffix: &str| format!("enc.blk.{i}.{suffix}");
            let square = [hidden_dim, hidden_dim];
            layer_hosts.push(LayerHost {
                q_weight: load_named(&reader, &n("attn.q.weight"), &square)?,
                q_bias: load_named(&reader, &n("attn.q.bias"), &[hidden_dim])?,
                k_weight: load_named(&reader, &n("attn.k.weight"), &square)?,
                k_bias: load_named(&reader, &n("attn.k.bias"), &[hidden_dim])?,
                v_weight: load_named(&reader, &n("attn.v.weight"), &square)?,
                v_bias: load_named(&reader, &n("attn.v.bias"), &[hidden_dim])?,
                out_weight: load_named(&reader, &n("attn.out.weight"), &square)?,
                out_bias: load_named(&reader, &n("attn.out.bias"), &[hidden_dim])?,
                attn_norm_weight: load_named(&reader, &n("attn.norm.weight"), &[hidden_dim])?,
                attn_norm_bias: load_named(&reader, &n("attn.norm.bias"), &[hidden_dim])?,
                ffn_up_weight: load_named(&reader, &n("ffn.up.weight"), &[hidden_dim, ffn_dim])?,
                ffn_up_bias: load_named(&reader, &n("ffn.up.bias"), &[ffn_dim])?,
                ffn_down_weight: load_named(
                    &reader,
                    &n("ffn.down.weight"),
                    &[ffn_dim, hidden_dim],
                )?,
                ffn_down_bias: load_named(&reader, &n("ffn.down.bias"), &[hidden_dim])?,
                final_norm_weight: load_named(&reader, &n("final.norm.weight"), &[hidden_dim])?,
                final_norm_bias: load_named(&reader, &n("final.norm.bias"), &[hidden_dim])?,
            });
        }
        let proj_weight = load_named(&reader, "enc.proj.weight", &[hidden_dim, proj_out_dim])?;
        let proj_bias = load_named(&reader, "enc.proj.bias", &[proj_out_dim])?;

        // ----- runner + arena (allocate all first; first upload freezes) -----
        let mut config = wav2vec2_ctc_encoder_graph_config(backend);
        let topology_graph_size = n_layers
            .checked_mul(GRAPH_NODES_PER_LAYER_UPPER_BOUND)
            .and_then(|nodes| nodes.checked_add(GRAPH_FIXED_NODE_UPPER_BOUND))
            .ok_or_else(|| shape_err("graph node capacity overflows usize"))?;
        config.set_graph_node_capacity(config.graph_size.max(topology_graph_size));
        let runner = GgmlCpuGraphRunner::new(config).map_err(|source| {
            OmnilingualLlmEncoderError::GraphBuildFailed {
                step: "runner_init",
                source,
            }
        })?;

        let arena_tensor_count = fe_layers
            .checked_mul(4)
            .and_then(|c| c.checked_add(4)) // fp norm + fp proj
            .and_then(|c| c.checked_add(2)) // pos-conv weight + bias
            .and_then(|c| c.checked_add(2)) // encoder norm
            .and_then(|c| n_layers.checked_mul(16).and_then(|l| c.checked_add(l)))
            .and_then(|c| c.checked_add(2)) // projection
            .ok_or_else(|| shape_err("arena tensor count overflows usize"))?;
        let mut arena = runner
            .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(
                arena_tensor_count,
            ))
            .map_err(|source| OmnilingualLlmEncoderError::GraphBuildFailed {
                step: "static_tensor_arena",
                source,
            })?;

        let mut fe_handles = Vec::with_capacity(fe_layers);
        for host in &fe_hosts {
            fe_handles.push(FeHandles {
                conv_weight: alloc_static(&arena, &host.conv, "fe conv weight", "fe_conv")?,
                conv_bias: alloc_static(&arena, &host.conv_bias, "fe conv bias", "fe_conv_b")?,
                norm_weight: alloc_static(&arena, &host.norm_weight, "fe gn weight", "fe_gn_w")?,
                norm_bias: alloc_static(&arena, &host.norm_bias, "fe gn bias", "fe_gn_b")?,
                kernel: host.kernel,
                in_channels: host.in_channels,
                out_channels: fe_channels,
            });
        }
        let fp_norm_w = alloc_static(&arena, &fp_norm_weight, "fp norm weight", "fp_norm_w")?;
        let fp_norm_b = alloc_static(&arena, &fp_norm_bias, "fp norm bias", "fp_norm_b")?;
        let fp_proj_w = alloc_static(&arena, &fp_proj_weight, "fp proj weight", "fp_proj")?;
        let fp_proj_b = alloc_static(&arena, &fp_proj_bias, "fp proj bias", "fp_proj_b")?;
        let posconv_w = alloc_static(&arena, &posconv_weight, "posconv weight", "posconv_w")?;
        let posconv_b = alloc_static(&arena, &posconv_bias, "posconv bias", "posconv_b")?;
        let enc_norm_w = alloc_static(
            &arena,
            &encoder_norm_weight,
            "encoder norm weight",
            "enc_norm_w",
        )?;
        let enc_norm_b = alloc_static(
            &arena,
            &encoder_norm_bias,
            "encoder norm bias",
            "enc_norm_b",
        )?;
        let mut layer_handles = Vec::with_capacity(n_layers);
        for host in &layer_hosts {
            layer_handles.push(LayerHandles {
                q_weight: alloc_static(&arena, &host.q_weight, "q weight", "q_w")?,
                q_bias: alloc_static(&arena, &host.q_bias, "q bias", "q_b")?,
                k_weight: alloc_static(&arena, &host.k_weight, "k weight", "k_w")?,
                k_bias: alloc_static(&arena, &host.k_bias, "k bias", "k_b")?,
                v_weight: alloc_static(&arena, &host.v_weight, "v weight", "v_w")?,
                v_bias: alloc_static(&arena, &host.v_bias, "v bias", "v_b")?,
                out_weight: alloc_static(&arena, &host.out_weight, "out weight", "out_w")?,
                out_bias: alloc_static(&arena, &host.out_bias, "out bias", "out_b")?,
                attn_norm_weight: alloc_static(
                    &arena,
                    &host.attn_norm_weight,
                    "attn norm weight",
                    "attn_norm_w",
                )?,
                attn_norm_bias: alloc_static(
                    &arena,
                    &host.attn_norm_bias,
                    "attn norm bias",
                    "attn_norm_b",
                )?,
                ffn_up_weight: alloc_static(
                    &arena,
                    &host.ffn_up_weight,
                    "ffn up weight",
                    "ffn_up_w",
                )?,
                ffn_up_bias: alloc_static(&arena, &host.ffn_up_bias, "ffn up bias", "ffn_up_b")?,
                ffn_down_weight: alloc_static(
                    &arena,
                    &host.ffn_down_weight,
                    "ffn down weight",
                    "ffn_down_w",
                )?,
                ffn_down_bias: alloc_static(
                    &arena,
                    &host.ffn_down_bias,
                    "ffn down bias",
                    "ffn_down_b",
                )?,
                final_norm_weight: alloc_static(
                    &arena,
                    &host.final_norm_weight,
                    "final norm weight",
                    "final_norm_w",
                )?,
                final_norm_bias: alloc_static(
                    &arena,
                    &host.final_norm_bias,
                    "final norm bias",
                    "final_norm_b",
                )?,
            });
        }
        let proj_w = alloc_static(&arena, &proj_weight, "projection weight", "proj_w")?;
        let proj_b = alloc_static(&arena, &proj_bias, "projection bias", "proj_b")?;

        // ----- upload all values -----
        for (host, handle) in fe_hosts.iter().zip(&fe_handles) {
            upload_static(&mut arena, handle.conv_weight, &host.conv, "fe_conv")?;
            upload_static(&mut arena, handle.conv_bias, &host.conv_bias, "fe_conv_b")?;
            upload_static(&mut arena, handle.norm_weight, &host.norm_weight, "fe_gn_w")?;
            upload_static(&mut arena, handle.norm_bias, &host.norm_bias, "fe_gn_b")?;
        }
        upload_static(&mut arena, fp_norm_w, &fp_norm_weight, "fp_norm_w")?;
        upload_static(&mut arena, fp_norm_b, &fp_norm_bias, "fp_norm_b")?;
        upload_static(&mut arena, fp_proj_w, &fp_proj_weight, "fp_proj")?;
        upload_static(&mut arena, fp_proj_b, &fp_proj_bias, "fp_proj_b")?;
        upload_static(&mut arena, posconv_w, &posconv_weight, "posconv_w")?;
        upload_static(&mut arena, posconv_b, &posconv_bias, "posconv_b")?;
        upload_static(&mut arena, enc_norm_w, &encoder_norm_weight, "enc_norm_w")?;
        upload_static(&mut arena, enc_norm_b, &encoder_norm_bias, "enc_norm_b")?;
        for (host, handle) in layer_hosts.iter().zip(&layer_handles) {
            upload_static(&mut arena, handle.q_weight, &host.q_weight, "q_w")?;
            upload_static(&mut arena, handle.q_bias, &host.q_bias, "q_b")?;
            upload_static(&mut arena, handle.k_weight, &host.k_weight, "k_w")?;
            upload_static(&mut arena, handle.k_bias, &host.k_bias, "k_b")?;
            upload_static(&mut arena, handle.v_weight, &host.v_weight, "v_w")?;
            upload_static(&mut arena, handle.v_bias, &host.v_bias, "v_b")?;
            upload_static(&mut arena, handle.out_weight, &host.out_weight, "out_w")?;
            upload_static(&mut arena, handle.out_bias, &host.out_bias, "out_b")?;
            upload_static(
                &mut arena,
                handle.attn_norm_weight,
                &host.attn_norm_weight,
                "attn_norm_w",
            )?;
            upload_static(
                &mut arena,
                handle.attn_norm_bias,
                &host.attn_norm_bias,
                "attn_norm_b",
            )?;
            upload_static(
                &mut arena,
                handle.ffn_up_weight,
                &host.ffn_up_weight,
                "ffn_up_w",
            )?;
            upload_static(
                &mut arena,
                handle.ffn_up_bias,
                &host.ffn_up_bias,
                "ffn_up_b",
            )?;
            upload_static(
                &mut arena,
                handle.ffn_down_weight,
                &host.ffn_down_weight,
                "ffn_down_w",
            )?;
            upload_static(
                &mut arena,
                handle.ffn_down_bias,
                &host.ffn_down_bias,
                "ffn_down_b",
            )?;
            upload_static(
                &mut arena,
                handle.final_norm_weight,
                &host.final_norm_weight,
                "final_norm_w",
            )?;
            upload_static(
                &mut arena,
                handle.final_norm_bias,
                &host.final_norm_bias,
                "final_norm_b",
            )?;
        }
        upload_static(&mut arena, proj_w, &proj_weight, "proj_w")?;
        upload_static(&mut arena, proj_b, &proj_bias, "proj_b")?;

        Ok(Self {
            runner,
            arena,
            hidden_dim,
            proj_out_dim,
            attention_heads: attention.attention_heads,
            head_dim: attention.head_dim,
            feature_extractor: fe_handles,
            fp_norm_weight: fp_norm_w,
            fp_norm_bias: fp_norm_b,
            fp_proj_weight: fp_proj_w,
            fp_proj_bias: fp_proj_b,
            posconv_weight: posconv_w,
            posconv_bias: posconv_b,
            pos_kernel,
            pos_in_per_group,
            pos_groups,
            encoder_norm_weight: enc_norm_w,
            encoder_norm_bias: enc_norm_b,
            layers: layer_handles,
            proj_weight: proj_w,
            proj_bias: proj_b,
        })
    }

    fn frame_count(&self, n_samples: usize) -> Result<usize, OmnilingualLlmEncoderError> {
        let mut t = n_samples;
        for (idx, fe) in self.feature_extractor.iter().enumerate() {
            if t < fe.kernel {
                return Err(shape_err(format!(
                    "frontend layer {idx} kernel {} exceeds {t} remaining samples",
                    fe.kernel
                )));
            }
            t = (t - fe.kernel) / FEATURE_EXTRACTOR_CONV_STRIDE[idx] + 1;
        }
        if t == 0 {
            return Err(shape_err("feature extractor produced zero frames"));
        }
        Ok(t)
    }

    /// Normalize the raw waveform once (global layer norm) and run the full
    /// encoder plus projection in one graph with two outputs.
    pub(crate) fn encode(
        &mut self,
        samples: &[f32],
    ) -> Result<OmnilingualLlmEncoderOutput, OmnilingualLlmEncoderError> {
        let frames = self.frame_count(samples.len())?;
        let normalized = normalize_waveform_global(samples)?;
        let hidden_dim = self.hidden_dim;

        let mut graph = self.runner.start_graph();

        // ----- raw waveform input as [n_samples, 1] (time, in_channel) -----
        let input = graph
            .new_tensor_2d_f32(normalized.len(), 1, "omni_pcm")
            .map_err(bf("new_pcm"))?;
        graph.set_input(input).map_err(bf("set_input_pcm"))?;

        // ----- conv feature extractor ([T, C] stages) -----
        let mut state = input;
        let mut cur_time = normalized.len();
        for (idx, fe) in self.feature_extractor.iter().enumerate() {
            let stride = FEATURE_EXTRACTOR_CONV_STRIDE[idx];
            let kernel_tensor = self.arena.graph_tensor(fe.conv_weight);
            let kernel4 = graph
                .reshape_4d(kernel_tensor, fe.kernel, 1, fe.in_channels, fe.out_channels)
                .map_err(bf("fe_kernel_reshape"))?;
            let data_state = graph.cont(state).map_err(bf("fe_data_cont"))?;
            let data4 = graph
                .reshape_4d(data_state, cur_time, 1, fe.in_channels, 1)
                .map_err(bf("fe_data_reshape"))?;
            let conv = graph
                .conv_1d_valid_f32(kernel4, data4, stride)
                .map_err(bf("fe_conv"))?;
            cur_time = (cur_time - fe.kernel) / stride + 1;

            // Conv bias [out_channels]: broadcast over time via transpose dance.
            let feat_major = transpose_to_feature_major(&graph, conv)?;
            let biased = graph
                .add(feat_major, self.arena.graph_tensor(fe.conv_bias))
                .map_err(bf("fe_conv_bias"))?;
            let back = graph.transpose(biased).map_err(bf("fe_conv_bias_t"))?;
            let biased = graph.cont(back).map_err(bf("fe_conv_bias_cont"))?;

            // Per-frame LayerNorm over channels (every frontend layer).
            state = apply_fe_layer_norm(
                &graph,
                biased,
                self.arena.graph_tensor(fe.norm_weight),
                self.arena.graph_tensor(fe.norm_bias),
            )?;
            state = graph.gelu_erf(state).map_err(bf("fe_gelu"))?;
        }
        debug_assert_eq!(cur_time, frames);

        // ----- feature projection: transpose to [fe, T], LN, Linear -----
        let mut hidden = transpose_to_feature_major(&graph, state)?;
        hidden = apply_affine_layer_norm(
            &graph,
            hidden,
            LAYER_NORM_EPSILON,
            self.arena.graph_tensor(self.fp_norm_weight),
            self.arena.graph_tensor(self.fp_norm_bias),
            AffineLayerNormSteps {
                norm: "fp_norm",
                scale: "fp_norm_scale",
                bias: "fp_norm_bias",
            },
            bf2,
        )?;
        hidden = graph
            .mul_mat(self.arena.graph_tensor(self.fp_proj_weight), hidden)
            .map_err(bf("fp_proj"))?;
        hidden = graph
            .add(hidden, self.arena.graph_tensor(self.fp_proj_bias))
            .map_err(bf("fp_proj_bias"))?;

        // ----- grouped positional conv (pad = kernel/2 both sides) -----
        let pad = self.pos_kernel / 2;
        let zero_pad = if pad > 0 {
            let zeros = graph
                .new_tensor_2d_f32(pad, self.pos_in_per_group, "omni_posconv_zero_pad")
                .map_err(bf("posconv_zero_pad_new"))?;
            graph
                .set_input(zeros)
                .map_err(bf("posconv_zero_pad_input"))?;
            Some(zeros)
        } else {
            None
        };
        let pos = positional_conv_embedding_f32(
            &graph,
            &self.arena,
            self.posconv_weight,
            self.posconv_bias,
            hidden,
            frames,
            hidden_dim,
            self.pos_groups,
            self.pos_kernel,
            self.pos_in_per_group,
            zero_pad,
        )?;
        let mut state = graph.add(hidden, pos).map_err(bf("pos_add"))?;

        // ----- pre-norm transformer layers -----
        let layer_config = Wav2Vec2EncoderLayerConfig {
            d_model: hidden_dim,
            attention_heads: self.attention_heads,
            head_dim: self.head_dim,
            sequence_len: frames,
            layer_norm_epsilon: LAYER_NORM_EPSILON,
        };
        for handle in &self.layers {
            let weights = layer_weights(&self.arena, handle);
            state = wav2vec2_stable_layer_norm_encoder_layer(
                &mut graph,
                state,
                layer_config,
                &weights,
                bf2,
            )?;
        }

        // ----- final encoder norm, then the linear projection -----
        state = apply_affine_layer_norm(
            &graph,
            state,
            LAYER_NORM_EPSILON,
            self.arena.graph_tensor(self.encoder_norm_weight),
            self.arena.graph_tensor(self.encoder_norm_bias),
            AffineLayerNormSteps {
                norm: "enc_norm",
                scale: "enc_norm_scale",
                bias: "enc_norm_bias",
            },
            bf2,
        )?;
        let hidden_out = graph.cont(state).map_err(bf("hidden_cont"))?;
        let mut projected = graph
            .mul_mat(self.arena.graph_tensor(self.proj_weight), state)
            .map_err(bf("proj"))?;
        projected = graph
            .add(projected, self.arena.graph_tensor(self.proj_bias))
            .map_err(bf("proj_bias"))?;
        let projected = graph.cont(projected).map_err(bf("proj_cont"))?;

        graph
            .set_output(hidden_out)
            .map_err(bf("set_output_hidden"))?;
        graph.set_output(projected).map_err(bf("set_output_proj"))?;
        graph
            .prepare_outputs_for_upload(&[hidden_out, projected])
            .map_err(bf("prepare_outputs"))?;
        graph
            .set_f32_slice(input, &normalized, "omni_pcm")
            .map_err(bf("upload_pcm"))?;
        if let Some(zeros) = zero_pad {
            let pad_values = vec![0.0_f32; pad * self.pos_in_per_group];
            graph
                .set_f32_slice(zeros, &pad_values, "omni_posconv_zero_pad")
                .map_err(bf("upload_zero_pad"))?;
        }

        let hidden_len = frames * hidden_dim;
        let proj_len = frames * self.proj_out_dim;
        let outputs = graph
            .compute_outputs_f32(&[(hidden_out, hidden_len), (projected, proj_len)])
            .map_err(|error| OmnilingualLlmEncoderError::GraphExecutionFailed {
                reason: error.to_string(),
            })?;
        let mut outputs = outputs.into_iter();
        let hidden_states =
            outputs
                .next()
                .ok_or_else(|| OmnilingualLlmEncoderError::GraphExecutionFailed {
                    reason: "missing hidden-state output".to_string(),
                })?;
        let projected =
            outputs
                .next()
                .ok_or_else(|| OmnilingualLlmEncoderError::GraphExecutionFailed {
                    reason: "missing projection output".to_string(),
                })?;

        Ok(OmnilingualLlmEncoderOutput {
            frames,
            hidden_dim,
            projection_dim: self.proj_out_dim,
            hidden_states,
            projected,
        })
    }
}

fn layer_weights<'a>(
    arena: &GgmlStaticTensorArena,
    handle: &LayerHandles,
) -> Wav2Vec2EncoderLayerWeights<'a> {
    Wav2Vec2EncoderLayerWeights {
        q_weight: arena.graph_tensor(handle.q_weight),
        q_bias: arena.graph_tensor(handle.q_bias),
        k_weight: arena.graph_tensor(handle.k_weight),
        k_bias: arena.graph_tensor(handle.k_bias),
        v_weight: arena.graph_tensor(handle.v_weight),
        v_bias: arena.graph_tensor(handle.v_bias),
        out_weight: arena.graph_tensor(handle.out_weight),
        out_bias: arena.graph_tensor(handle.out_bias),
        layer_norm_weight: arena.graph_tensor(handle.attn_norm_weight),
        layer_norm_bias: arena.graph_tensor(handle.attn_norm_bias),
        ff_intermediate_weight: arena.graph_tensor(handle.ffn_up_weight),
        ff_intermediate_bias: arena.graph_tensor(handle.ffn_up_bias),
        ff_output_weight: arena.graph_tensor(handle.ffn_down_weight),
        ff_output_bias: arena.graph_tensor(handle.ffn_down_bias),
        final_layer_norm_weight: arena.graph_tensor(handle.final_norm_weight),
        final_layer_norm_bias: arena.graph_tensor(handle.final_norm_bias),
    }
}

/// Grouped positional-conv embedding in F32: hidden `[H, T]` -> transpose to
/// `[T, H]` -> per-group valid conv on zero-padded (pad = K/2 both sides)
/// channel slices -> concat -> `[H, T_out]` -> + bias -> crop last frame
/// (even kernel) -> GELU-erf. Returns `[H, T]`; the caller adds the residual.
/// The shared `grouped_conv_1d` helper is deliberately not used: it routes
/// through `ggml_conv_1d`, whose im2col patches are F16 even for F32
/// weights (see `conv_1d_valid_f32`), which would break the all-F32
/// diagnostic path. Explicit zero padding plus the valid F32 conv keeps
/// every intermediate in F32.
#[allow(clippy::too_many_arguments)]
fn positional_conv_embedding_f32<'a>(
    graph: &crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
    arena: &GgmlStaticTensorArena,
    pos_conv_weight: GgmlStaticTensor,
    pos_conv_bias: GgmlStaticTensor,
    hidden: GgmlCpuTensor<'a>,
    frames: usize,
    hidden_dim: usize,
    groups: usize,
    kernel: usize,
    in_per_group: usize,
    zero_pad: Option<GgmlCpuTensor<'a>>,
) -> Result<GgmlCpuTensor<'a>, OmnilingualLlmEncoderError> {
    let out_per_group = hidden_dim / groups;
    let padding = kernel / 2;
    let element = std::mem::size_of::<f32>();

    // hidden [H, T] -> [T, H] (time fastest) for conv data.
    let data = graph
        .transpose(hidden)
        .map_err(bf("posconv_transpose_in"))?;
    let data = graph.cont(data).map_err(bf("posconv_cont_in"))?;

    // Per-group kernel views: enc.posconv.weight is [K, in/g, out] F32; group
    // g uses the out-channel slice along ne2. Strides are 4-byte F32 widths.
    let kernel_tensor = arena.graph_tensor(pos_conv_weight);
    let mut group_outputs = Vec::with_capacity(groups);
    for g in 0..groups {
        // Channel-slice this group's [T, in/g] view of the contiguous data.
        let in_view = graph
            .view_2d(
                data,
                frames,
                in_per_group,
                frames * element,
                g * in_per_group * frames * element,
            )
            .map_err(bf("posconv_in_view"))?;
        let in_view = graph.cont(in_view).map_err(bf("posconv_in_cont"))?;

        // Symmetric zero padding along time (ne0): pad frames on both sides.
        let padded = if padding > 0 {
            let zeros = zero_pad.expect("zero pad tensor created for positive padding");
            let left = graph
                .concat(zeros, in_view, 0)
                .map_err(bf("posconv_pad_left"))?;
            graph
                .concat(left, zeros, 0)
                .map_err(bf("posconv_pad_right"))?
        } else {
            in_view
        };
        let padded_time = frames + 2 * padding;
        let data4 = graph
            .reshape_4d(padded, padded_time, 1, in_per_group, 1)
            .map_err(bf("posconv_data_reshape"))?;

        let view = graph
            .view_3d(
                kernel_tensor,
                kernel,
                in_per_group,
                out_per_group,
                kernel * element,
                kernel * in_per_group * element,
                g * out_per_group * kernel * in_per_group * element,
            )
            .map_err(bf("posconv_kernel_view"))?;
        let view = graph.cont(view).map_err(bf("posconv_kernel_cont"))?;
        let kernel4 = graph
            .reshape_4d(view, kernel, 1, in_per_group, out_per_group)
            .map_err(bf("posconv_kernel_reshape"))?;

        let conv = graph
            .conv_1d_valid_f32(kernel4, data4, 1)
            .map_err(bf("posconv_conv"))?;
        let conv = graph.cont(conv).map_err(bf("posconv_conv_cont"))?;
        group_outputs.push(conv);
    }

    let mut grouped = group_outputs[0];
    for &next in &group_outputs[1..] {
        grouped = graph
            .concat(grouped, next, 1)
            .map_err(bf("posconv_concat"))?;
    }

    // [T_out, H] -> [H, T_out], add bias, crop the last frame, GELU.
    let conv = graph
        .transpose(grouped)
        .map_err(bf("posconv_transpose_out"))?;
    let conv = graph.cont(conv).map_err(bf("posconv_cont_out"))?;
    let conv = graph
        .add(conv, arena.graph_tensor(pos_conv_bias))
        .map_err(bf("posconv_bias"))?;
    let cropped = graph
        .view_2d(conv, hidden_dim, frames, hidden_dim * element, 0)
        .map_err(bf("posconv_crop"))?;
    let cropped = graph.cont(cropped).map_err(bf("posconv_crop_cont"))?;
    graph.gelu_erf(cropped).map_err(bf("posconv_gelu"))
}

/// Feature-extractor LayerNorm OVER CHANNELS. The conv output is `[T, C]`;
/// transpose to `[C, T]` (channels-fastest = ne0), `norm` over ne0, scale by
/// gamma `[C]`, add beta `[C]`, transpose back to `[T, C]`.
fn apply_fe_layer_norm<'a>(
    graph: &crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
    conv: GgmlCpuTensor<'a>,  // [T, C]
    gamma: GgmlCpuTensor<'a>, // [C]
    beta: GgmlCpuTensor<'a>,  // [C]
) -> Result<GgmlCpuTensor<'a>, OmnilingualLlmEncoderError> {
    let feat_major = transpose_to_feature_major(graph, conv)?; // [C, T]
    let normed = graph
        .norm(feat_major, LAYER_NORM_EPSILON)
        .map_err(bf("fe_ln"))?;
    let scaled = graph.mul(normed, gamma).map_err(bf("fe_ln_scale"))?;
    let shifted = graph.add(scaled, beta).map_err(bf("fe_ln_shift"))?;
    let back = graph
        .transpose(shifted)
        .map_err(bf("fe_ln_transpose_back"))?;
    graph.cont(back).map_err(bf("fe_ln_cont_back"))
}

/// Transpose a `[ne0, ne1]` tensor to `[ne1, ne0]` (contiguous).
fn transpose_to_feature_major<'a>(
    graph: &crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
    t: GgmlCpuTensor<'a>,
) -> Result<GgmlCpuTensor<'a>, OmnilingualLlmEncoderError> {
    let transposed = graph.transpose(t).map_err(bf("transpose"))?;
    graph.cont(transposed).map_err(bf("transpose_cont"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use super::*;
    use crate::ggml_runtime::{GgufWriteTensor, GgufWriteTensorType};
    use crate::models::oasr_metadata::{OasrPackWriter, PackEnvelope};
    use crate::models::omnilingual_llm::omnilingual_llm_fixture_registry_for_test;
    use crate::models::pack_verifier::{PackCandidate, PackVerifier};

    const TINY_HIDDEN: usize = 8;
    const TINY_FE: usize = 4;
    const TINY_FFN: usize = 16;
    const TINY_PROJ: usize = 16;
    const TINY_LAYERS: usize = 24;
    const TINY_POS_KERNEL: usize = 4;
    const TINY_POS_IN_PER_GROUP: usize = 2;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn push_tensor(tensors: &mut Vec<GgufWriteTensor>, name: &str, dims: &[u64], fill: f32) {
        let count: u64 = dims.iter().product();
        let values = vec![fill; count as usize];
        tensors.push(GgufWriteTensor {
            name: name.to_string(),
            dims: dims.to_vec(),
            tensor_type: GgufWriteTensorType::F32,
            data: f32_bytes(&values),
        });
    }

    /// Tiny-dimension runtime pack (ggml dims, F32 storage) with the exact
    /// tensor inventory the importer emits for the real checkpoint.
    fn write_tiny_pack(output: &Path) {
        let mut tensors = Vec::new();
        for i in 0..7 {
            let in_channels = if i == 0 { 1 } else { TINY_FE as u64 };
            push_tensor(
                &mut tensors,
                &format!("enc.fe.{i}.conv.weight"),
                &[2, in_channels, TINY_FE as u64],
                0.01,
            );
            push_tensor(
                &mut tensors,
                &format!("enc.fe.{i}.conv.bias"),
                &[TINY_FE as u64],
                0.01,
            );
            push_tensor(
                &mut tensors,
                &format!("enc.fe.{i}.gn.weight"),
                &[TINY_FE as u64],
                1.0,
            );
            push_tensor(
                &mut tensors,
                &format!("enc.fe.{i}.gn.bias"),
                &[TINY_FE as u64],
                0.0,
            );
        }
        push_tensor(&mut tensors, "enc.fp.norm.weight", &[TINY_FE as u64], 1.0);
        push_tensor(&mut tensors, "enc.fp.norm.bias", &[TINY_FE as u64], 0.0);
        push_tensor(
            &mut tensors,
            "enc.fp.proj.weight",
            &[TINY_FE as u64, TINY_HIDDEN as u64],
            0.01,
        );
        push_tensor(
            &mut tensors,
            "enc.fp.proj.bias",
            &[TINY_HIDDEN as u64],
            0.01,
        );
        push_tensor(
            &mut tensors,
            "enc.posconv.weight",
            &[
                TINY_POS_KERNEL as u64,
                TINY_POS_IN_PER_GROUP as u64,
                TINY_HIDDEN as u64,
            ],
            0.01,
        );
        push_tensor(
            &mut tensors,
            "enc.posconv.bias",
            &[TINY_HIDDEN as u64],
            0.01,
        );
        push_tensor(&mut tensors, "enc.norm.weight", &[TINY_HIDDEN as u64], 1.0);
        push_tensor(&mut tensors, "enc.norm.bias", &[TINY_HIDDEN as u64], 0.0);
        for i in 0..TINY_LAYERS {
            let n = |suffix: &str| format!("enc.blk.{i}.{suffix}");
            push_tensor(
                &mut tensors,
                &n("attn.norm.weight"),
                &[TINY_HIDDEN as u64],
                1.0,
            );
            push_tensor(
                &mut tensors,
                &n("attn.norm.bias"),
                &[TINY_HIDDEN as u64],
                0.0,
            );
            for proj in ["q", "k", "v", "out"] {
                push_tensor(
                    &mut tensors,
                    &n(&format!("attn.{proj}.weight")),
                    &[TINY_HIDDEN as u64, TINY_HIDDEN as u64],
                    0.01,
                );
                push_tensor(
                    &mut tensors,
                    &n(&format!("attn.{proj}.bias")),
                    &[TINY_HIDDEN as u64],
                    0.01,
                );
            }
            push_tensor(
                &mut tensors,
                &n("final.norm.weight"),
                &[TINY_HIDDEN as u64],
                1.0,
            );
            push_tensor(
                &mut tensors,
                &n("final.norm.bias"),
                &[TINY_HIDDEN as u64],
                0.0,
            );
            push_tensor(
                &mut tensors,
                &n("ffn.up.weight"),
                &[TINY_HIDDEN as u64, TINY_FFN as u64],
                0.01,
            );
            push_tensor(&mut tensors, &n("ffn.up.bias"), &[TINY_FFN as u64], 0.01);
            push_tensor(
                &mut tensors,
                &n("ffn.down.weight"),
                &[TINY_FFN as u64, TINY_HIDDEN as u64],
                0.01,
            );
            push_tensor(
                &mut tensors,
                &n("ffn.down.bias"),
                &[TINY_HIDDEN as u64],
                0.01,
            );
        }
        push_tensor(
            &mut tensors,
            "enc.proj.weight",
            &[TINY_HIDDEN as u64, TINY_PROJ as u64],
            0.01,
        );
        push_tensor(&mut tensors, "enc.proj.bias", &[TINY_PROJ as u64], 0.01);
        assert_eq!(tensors.len(), 422);

        OasrPackWriter::write_with_registry_for_test(
            output,
            PackEnvelope::asr("omnilingual-llm"),
            BTreeMap::new(),
            &tensors,
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect("tiny pack must seal through the fixture registry");
    }

    fn tiny_frame_count(n_samples: usize) -> usize {
        let mut t = n_samples;
        for (kernel, stride) in [2usize; 7].iter().zip([5usize, 2, 2, 2, 2, 2, 2]) {
            t = (t - kernel) / stride + 1;
        }
        t
    }

    #[test]
    fn waveform_normalization_uses_population_variance_and_eps_1e5() {
        let out = normalize_waveform_global(&[1.0, 2.0, 3.0, 4.0]).expect("normalize");
        // mean 2.5, population variance 1.25, inv_std = 1/sqrt(1.25 + 1e-5).
        let inv_std = 1.0 / (1.25_f64 + 1.0e-5).sqrt();
        for (i, value) in out.iter().enumerate() {
            let expected = ((i as f64 + 1.0) - 2.5) * inv_std;
            assert!(
                (f64::from(*value) - expected).abs() < 1.0e-7,
                "index {i}: {value} != {expected}"
            );
        }
        assert!(normalize_waveform_global(&[]).is_err());
    }

    #[test]
    fn tiny_pack_encodes_with_expected_output_shapes() {
        let directory = tempfile::tempdir().expect("tempdir");
        let pack_path = directory.path().join("tiny-diagnostic.oasr");
        write_tiny_pack(&pack_path);
        let verified = PackVerifier
            .verify_candidate_with_registry_for_test(
                PackCandidate::new(&pack_path),
                omnilingual_llm_fixture_registry_for_test(),
            )
            .expect("tiny pack verifies");

        let mut graph = OmnilingualLlmEncoderGraph::new(
            &verified,
            GgmlCpuGraphBackend::Cpu,
            OmnilingualLlmAttentionConfig {
                attention_heads: 2,
                head_dim: 4,
            },
        )
        .expect("tiny graph builds from the pack");

        let samples: Vec<f32> = (0..8192)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin() * 0.3)
            .collect();
        let out = graph.encode(&samples).expect("tiny encode runs");
        let frames = tiny_frame_count(samples.len());
        assert_eq!(out.frames, frames);
        assert_eq!(out.hidden_dim, TINY_HIDDEN);
        assert_eq!(out.projection_dim, TINY_PROJ);
        assert_eq!(out.hidden_states.len(), frames * TINY_HIDDEN);
        assert_eq!(out.projected.len(), frames * TINY_PROJ);
        assert!(
            out.hidden_states.iter().all(|v| v.is_finite()),
            "hidden states must be finite"
        );
        assert!(
            out.projected.iter().all(|v| v.is_finite()),
            "projected embeddings must be finite"
        );
    }

    fn read_wav_mono_16k(path: &Path) -> Option<Vec<f32>> {
        let bytes = std::fs::read(path).ok()?;
        let mut i = 12;
        while i + 8 <= bytes.len() {
            let id = &bytes[i..i + 4];
            let size = u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]])
                as usize;
            if id == b"data" {
                let start = i + 8;
                let end = (start + size).min(bytes.len());
                return Some(
                    bytes[start..end]
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                        .collect(),
                );
            }
            i += 8 + size + (size & 1);
        }
        None
    }

    fn load_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
        let bytes = std::fs::read(path).expect("read npy");
        assert_eq!(&bytes[..6], b"\x93NUMPY", "npy magic");
        let major = bytes[6];
        let header_len = if major == 1 {
            u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize
        } else {
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize
        };
        let header_start = if major == 1 { 10 } else { 12 };
        let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
            .expect("npy header utf8");
        assert!(header.contains("'<f4'"), "expected <f4 npy, got {header}");
        assert!(
            header.contains("'fortran_order': False"),
            "expected C order"
        );

        let shape_start = header.find("'shape':").expect("shape key");
        let paren = header[shape_start..].find('(').unwrap() + shape_start;
        let close = header[paren..].find(')').unwrap() + paren;
        let shape: Vec<usize> = header[paren + 1..close]
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .collect();

        let data_start = header_start + header_len;
        let values: Vec<f32> = bytes[data_start..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (shape, values)
    }

    fn max_abs_and_min_frame_cosine(actual: &[f32], expected: &[f32], dim: usize) -> (f32, f64) {
        assert_eq!(actual.len(), expected.len(), "tensor length mismatch");
        assert_eq!(
            actual.len() % dim,
            0,
            "length must be a whole number of frames"
        );
        let mut max_abs = 0.0_f32;
        let mut min_cosine = f64::INFINITY;
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let error = (a - e).abs();
            assert!(
                error.is_finite(),
                "non-finite parity error at index {index}"
            );
            max_abs = max_abs.max(error);
        }
        for frame in actual.chunks_exact(dim).zip(expected.chunks_exact(dim)) {
            let (a, e) = frame;
            let mut dot = 0.0_f64;
            let mut norm_a = 0.0_f64;
            let mut norm_e = 0.0_f64;
            for (&av, &ev) in a.iter().zip(e) {
                dot += f64::from(av) * f64::from(ev);
                norm_a += f64::from(av) * f64::from(av);
                norm_e += f64::from(ev) * f64::from(ev);
            }
            let cosine = dot / (norm_a.sqrt() * norm_e.sqrt());
            min_cosine = min_cosine.min(cosine);
        }
        (max_abs, min_cosine)
    }

    /// Global relative L2 error over the whole tensor:
    /// `||actual - expected||_2 / ||expected||_2`, accumulated in f64.
    fn relative_l2_error(actual: &[f32], expected: &[f32]) -> f64 {
        assert_eq!(actual.len(), expected.len(), "tensor length mismatch");
        assert!(
            !actual.is_empty(),
            "relative L2 requires a non-empty tensor"
        );
        let mut squared_error = 0.0_f64;
        let mut squared_reference = 0.0_f64;
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let diff = f64::from(a) - f64::from(e);
            assert!(diff.is_finite(), "non-finite parity error at index {index}");
            squared_error += diff * diff;
            squared_reference += f64::from(e) * f64::from(e);
        }
        assert!(
            squared_reference > 0.0 && squared_reference.is_finite(),
            "relative L2 requires a finite non-zero reference norm"
        );
        let relative = (squared_error / squared_reference).sqrt();
        assert!(relative.is_finite(), "non-finite relative L2 error");
        relative
    }

    /// Encoder hidden states keep the frozen absolute ceiling.
    const PARITY_MAX_ABS_LIMIT: f32 = 0.001;
    const PARITY_MIN_COSINE_LIMIT: f64 = 0.9999;
    /// Projected embeddings are gated on the global relative L2 error over
    /// the whole tensor: `||rust - ref||_2 / ||ref||_2`. The per-frame maximum
    /// relative L2 is not the gate. Projected max-abs is reported only and is
    /// not gated.
    const PARITY_PROJECTED_RELATIVE_L2_LIMIT: f64 = 1e-4;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum ParityGateStatus {
        Pass,
        Unmet,
    }

    impl ParityGateStatus {
        fn as_str(self) -> &'static str {
            match self {
                Self::Pass => "pass",
                Self::Unmet => "unmet",
            }
        }
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct ParityGateClassification {
        encoder_max_abs: ParityGateStatus,
        encoder_cosine: ParityGateStatus,
        projected_relative_l2: ParityGateStatus,
        projected_cosine: ParityGateStatus,
        parity_gate: ParityGateStatus,
    }

    fn parity_gate_status(passes: bool) -> ParityGateStatus {
        if passes {
            ParityGateStatus::Pass
        } else {
            ParityGateStatus::Unmet
        }
    }

    fn parity_gate_output(max_abs: f32, min_cosine: f64) -> (ParityGateStatus, ParityGateStatus) {
        (
            parity_gate_status(max_abs <= PARITY_MAX_ABS_LIMIT),
            parity_gate_status(min_cosine >= PARITY_MIN_COSINE_LIMIT),
        )
    }

    fn classify_parity_gates(
        encoder_max_abs: f32,
        encoder_min_cosine: f64,
        projected_relative_l2: f64,
        projected_min_cosine: f64,
    ) -> ParityGateClassification {
        let (encoder_max_abs, encoder_cosine) =
            parity_gate_output(encoder_max_abs, encoder_min_cosine);
        let projected_relative_l2 =
            parity_gate_status(projected_relative_l2 <= PARITY_PROJECTED_RELATIVE_L2_LIMIT);
        let projected_cosine = parity_gate_status(projected_min_cosine >= PARITY_MIN_COSINE_LIMIT);
        let parity_gate = parity_gate_status(
            encoder_max_abs == ParityGateStatus::Pass
                && encoder_cosine == ParityGateStatus::Pass
                && projected_relative_l2 == ParityGateStatus::Pass
                && projected_cosine == ParityGateStatus::Pass,
        );
        ParityGateClassification {
            encoder_max_abs,
            encoder_cosine,
            projected_relative_l2,
            projected_cosine,
            parity_gate,
        }
    }

    fn parity_gate_status_lines(classification: &ParityGateClassification) -> [String; 6] {
        [
            "diagnostic_status=completed".to_string(),
            format!(
                "encoder_max_abs_gate={}",
                classification.encoder_max_abs.as_str()
            ),
            format!(
                "encoder_cosine_gate={}",
                classification.encoder_cosine.as_str()
            ),
            format!(
                "projected_relative_l2_gate={}",
                classification.projected_relative_l2.as_str()
            ),
            format!(
                "projected_cosine_gate={}",
                classification.projected_cosine.as_str()
            ),
            format!("parity_gate={}", classification.parity_gate.as_str()),
        ]
    }

    #[test]
    fn relative_l2_error_is_global_tensor_norm() {
        let expected = [3.0_f32, 4.0];
        let actual = [6.0_f32, 8.0];
        assert!((relative_l2_error(&actual, &expected) - 1.0).abs() < 1e-12);
        assert_eq!(relative_l2_error(&expected, &expected), 0.0);
    }

    #[test]
    fn parity_gate_classification_all_pass_with_real_metrics() {
        let classification = classify_parity_gates(
            0.0005787909,
            0.9999999744824308,
            2.7011014e-5,
            0.9999999694519055,
        );
        assert_eq!(
            classification,
            ParityGateClassification {
                encoder_max_abs: ParityGateStatus::Pass,
                encoder_cosine: ParityGateStatus::Pass,
                projected_relative_l2: ParityGateStatus::Pass,
                projected_cosine: ParityGateStatus::Pass,
                parity_gate: ParityGateStatus::Pass,
            }
        );
        assert_eq!(
            parity_gate_status_lines(&classification),
            [
                "diagnostic_status=completed".to_string(),
                "encoder_max_abs_gate=pass".to_string(),
                "encoder_cosine_gate=pass".to_string(),
                "projected_relative_l2_gate=pass".to_string(),
                "projected_cosine_gate=pass".to_string(),
                "parity_gate=pass".to_string(),
            ]
        );
    }

    #[test]
    fn parity_gate_classification_projected_relative_l2_limit_boundary() {
        let at_limit = classify_parity_gates(0.0005, 0.999999, 1.0e-4, 0.999999);
        assert_eq!(at_limit.projected_relative_l2, ParityGateStatus::Pass);
        assert_eq!(at_limit.parity_gate, ParityGateStatus::Pass);

        let over_limit = classify_parity_gates(0.0005, 0.999999, 1.0001e-4, 0.999999);
        assert_eq!(over_limit.projected_relative_l2, ParityGateStatus::Unmet);
        assert_eq!(over_limit.parity_gate, ParityGateStatus::Unmet);
    }

    #[test]
    fn parity_gate_classification_projected_relative_l2_unmet_only() {
        let classification = classify_parity_gates(0.00058, 0.99999997, 1.1e-4, 0.99999997);
        assert_eq!(
            classification,
            ParityGateClassification {
                encoder_max_abs: ParityGateStatus::Pass,
                encoder_cosine: ParityGateStatus::Pass,
                projected_relative_l2: ParityGateStatus::Unmet,
                projected_cosine: ParityGateStatus::Pass,
                parity_gate: ParityGateStatus::Unmet,
            }
        );
        assert_eq!(
            parity_gate_status_lines(&classification),
            [
                "diagnostic_status=completed".to_string(),
                "encoder_max_abs_gate=pass".to_string(),
                "encoder_cosine_gate=pass".to_string(),
                "projected_relative_l2_gate=unmet".to_string(),
                "projected_cosine_gate=pass".to_string(),
                "parity_gate=unmet".to_string(),
            ]
        );
    }

    #[test]
    fn parity_gate_classification_encoder_max_abs_unmet_only() {
        let classification = classify_parity_gates(0.0011, 0.99999997, 2.7e-5, 0.99999997);
        assert_eq!(
            classification,
            ParityGateClassification {
                encoder_max_abs: ParityGateStatus::Unmet,
                encoder_cosine: ParityGateStatus::Pass,
                projected_relative_l2: ParityGateStatus::Pass,
                projected_cosine: ParityGateStatus::Pass,
                parity_gate: ParityGateStatus::Unmet,
            }
        );
        assert_eq!(
            parity_gate_status_lines(&classification),
            [
                "diagnostic_status=completed".to_string(),
                "encoder_max_abs_gate=unmet".to_string(),
                "encoder_cosine_gate=pass".to_string(),
                "projected_relative_l2_gate=pass".to_string(),
                "projected_cosine_gate=pass".to_string(),
                "parity_gate=unmet".to_string(),
            ]
        );
    }

    #[test]
    fn parity_gate_classification_cosine_unmet() {
        let classification = classify_parity_gates(0.0005, 0.9998, 2.7e-5, 0.999999);
        assert_eq!(classification.encoder_cosine, ParityGateStatus::Unmet);
        assert_eq!(classification.parity_gate, ParityGateStatus::Unmet);
        assert_eq!(classification.projected_cosine, ParityGateStatus::Pass);

        let classification = classify_parity_gates(0.0005, 0.999999, 2.7e-5, 0.9998);
        assert_eq!(classification.projected_cosine, ParityGateStatus::Unmet);
        assert_eq!(classification.parity_gate, ParityGateStatus::Unmet);
        assert_eq!(classification.encoder_cosine, ParityGateStatus::Pass);
    }

    /// Real-checkpoint parity against the committed fp32 goldens. Opt-in:
    /// set `OMNILINGUAL_LLM_SAFETENSORS` to the encoder-subset safetensors
    /// file; the test imports a diagnostic F32 pack through the fixture
    /// importer, runs the graph on the committed waveform fixture, and
    /// reports encoder max-abs and min per-frame cosine plus projected
    /// max-abs, global relative L2, and min per-frame cosine.
    ///
    /// Frozen gate: encoder hidden states require max_abs <= 0.001 and min
    /// per-frame cosine >= 0.9999. Projected embeddings require global
    /// relative L2 `||rust - ref||_2 / ||ref||_2` over the whole tensor
    /// <= 1e-4 and min per-frame cosine >= 0.9999. Projected max-abs is
    /// reported only and does not affect `parity_gate`.
    ///
    /// Structured `key=value` lines separate a completed diagnostic
    /// (`diagnostic_status=completed`, metrics emitted) from the parity
    /// gate; the emitted classification is asserted against the measured
    /// metrics and frozen limits, so a classification error fails this test.
    #[test]
    #[ignore = "requires a local OmniASR checkpoint converted to encoder safetensors"]
    fn real_checkpoint_parity_reports_frozen_limit_metrics() {
        use crate::models::omnilingual_llm::package_import::{
            OmnilingualLlmImportRequest, convert_omnilingual_llm_safetensors_to_runtime_pack,
        };
        use crate::models::pack_quant::PackQuant;

        let safetensors_path = std::env::var_os("OMNILINGUAL_LLM_SAFETENSORS")
            .expect("set OMNILINGUAL_LLM_SAFETENSORS to the encoder-subset safetensors file");
        let directory = tempfile::tempdir().expect("tempdir");
        let pack_path = directory.path().join("diagnostic-f32.oasr");
        let imported = convert_omnilingual_llm_safetensors_to_runtime_pack(
            &OmnilingualLlmImportRequest {
                safetensors_path: safetensors_path.into(),
                output_root: pack_path.clone(),
                model_id: "omnilingual-llm-300m-v2".to_string(),
                quantization: PackQuant::Fp16,
                attention_heads: 16,
                head_dim: 64,
                diagnostic_f32_storage: true,
            },
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect("encoder safetensors imports as a diagnostic F32 pack");
        assert_eq!(imported.tensor_count, 422);

        let mut graph = OmnilingualLlmEncoderGraph::new(
            &imported.verified_pack,
            GgmlCpuGraphBackend::Cpu,
            OmnilingualLlmAttentionConfig {
                attention_heads: 16,
                head_dim: 64,
            },
        )
        .expect("real graph builds from the diagnostic pack");

        let base = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/models/omnilingual_llm/testdata"
        ));
        let samples = read_wav_mono_16k(&base.join("synth_speechlike.wav"))
            .expect("waveform fixture reads as mono 16 kHz PCM");
        assert_eq!(samples.len(), 32000);

        let out = graph.encode(&samples).expect("real encode runs");
        assert_eq!(out.frames, 99);
        assert_eq!(out.hidden_dim, 1024);
        assert_eq!(out.projection_dim, 4096);

        let (enc_shape, enc_golden) = load_npy_f32(&base.join("golden_encoder_out.npy"));
        let (proj_shape, proj_golden) = load_npy_f32(&base.join("golden_embed_audio.npy"));
        assert_eq!(enc_shape, vec![1, 99, 1024]);
        assert_eq!(proj_shape, vec![1, 99, 4096]);

        let (enc_max_abs, enc_min_cosine) =
            max_abs_and_min_frame_cosine(&out.hidden_states, &enc_golden, 1024);
        let (proj_max_abs, proj_min_cosine) =
            max_abs_and_min_frame_cosine(&out.projected, &proj_golden, 4096);
        let proj_relative_l2 = relative_l2_error(&out.projected, &proj_golden);
        eprintln!("encoder hidden: max_abs={enc_max_abs} min_frame_cosine={enc_min_cosine}");
        eprintln!(
            "projected embs: max_abs={proj_max_abs} (reported, not gated) \
             relative_l2={proj_relative_l2} (global ||rust - ref||_2 / ||ref||_2 over all elements) \
             min_frame_cosine={proj_min_cosine}"
        );

        let classification = classify_parity_gates(
            enc_max_abs,
            enc_min_cosine,
            proj_relative_l2,
            proj_min_cosine,
        );
        let emitted = parity_gate_status_lines(&classification);
        let gate_name = |passes: bool| if passes { "pass" } else { "unmet" };
        let expected = [
            "diagnostic_status=completed".to_string(),
            format!(
                "encoder_max_abs_gate={}",
                gate_name(enc_max_abs <= PARITY_MAX_ABS_LIMIT)
            ),
            format!(
                "encoder_cosine_gate={}",
                gate_name(enc_min_cosine >= PARITY_MIN_COSINE_LIMIT)
            ),
            format!(
                "projected_relative_l2_gate={}",
                gate_name(proj_relative_l2 <= PARITY_PROJECTED_RELATIVE_L2_LIMIT)
            ),
            format!(
                "projected_cosine_gate={}",
                gate_name(proj_min_cosine >= PARITY_MIN_COSINE_LIMIT)
            ),
            format!(
                "parity_gate={}",
                gate_name(
                    enc_max_abs <= PARITY_MAX_ABS_LIMIT
                        && enc_min_cosine >= PARITY_MIN_COSINE_LIMIT
                        && proj_relative_l2 <= PARITY_PROJECTED_RELATIVE_L2_LIMIT
                        && proj_min_cosine >= PARITY_MIN_COSINE_LIMIT
                )
            ),
        ];
        assert_eq!(
            emitted, expected,
            "emitted parity gate classification must match the measured metrics \
             against the frozen limits"
        );
        for line in &emitted {
            eprintln!("{line}");
        }

        assert!(
            enc_min_cosine >= PARITY_MIN_COSINE_LIMIT,
            "encoder min cosine {enc_min_cosine} below frozen limit {PARITY_MIN_COSINE_LIMIT}"
        );
        assert!(
            proj_min_cosine >= PARITY_MIN_COSINE_LIMIT,
            "projected min cosine {proj_min_cosine} below frozen limit {PARITY_MIN_COSINE_LIMIT}"
        );
        assert!(
            enc_max_abs <= PARITY_MAX_ABS_LIMIT,
            "encoder max_abs {enc_max_abs} above frozen limit {PARITY_MAX_ABS_LIMIT}"
        );
        assert!(
            proj_relative_l2 <= PARITY_PROJECTED_RELATIVE_L2_LIMIT,
            "projected global relative L2 {proj_relative_l2} above frozen limit {PARITY_PROJECTED_RELATIVE_L2_LIMIT}"
        );
        // Projected max_abs is reported only: the fp32-vs-fp64 baseline
        // (0.0237) already exceeds the encoder 0.001 ceiling, so projected
        // max_abs is not gated and does not affect parity_gate.
    }
}
