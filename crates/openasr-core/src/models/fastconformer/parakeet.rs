//! Shared Parakeet encoder. Only the linear projection is common to the
//! two heads; predictor sessions and placement stay with the TDT decoder.
use super::parakeet_frontend::ParakeetMelFeatures;
use super::{
    FastConformerEncoderCore, FastConformerGraphError, FastConformerLayerWeights,
    FastConformerStackConfig, FastConformerWeightsError, NamedTensor, graph::build_err,
};
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};
use crate::ggml_runtime::{
    GgmlStaticTensor, GgufRuntimeSourcePreflight, GgufTensorDataReader, WeightSlot,
};
use crate::models::graph_runtime_config::{
    ModelMetalRuntimeOverrides, configure_model_runtime_graph_config_from_env,
};
use crate::models::parakeet_runtime_memory::FastConformerMemoryTopology;
use crate::models::tensor_binding::TensorReadGuard;

pub(crate) fn encoder_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    configure_model_runtime_graph_config_from_env(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
        ModelMetalRuntimeOverrides {
            default_use_scheduler_when_unset: None,
            default_n_threads_when_unset: None,
        },
    )
}

#[derive(Clone, Copy)]
pub(crate) enum Parakeet {
    Ctc,
    Tdt,
}

impl Parakeet {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Ctc => "parakeet-ctc",
            Self::Tdt => "parakeet-tdt",
        }
    }

    /// Admission and the actual loader must agree on bound vs retained tensors.
    pub(crate) fn topology(
        self,
        n_layers: usize,
        hidden_size: usize,
    ) -> FastConformerMemoryTopology<'static> {
        let (checkpoint_has_projection_biases, bound_tail_weight, retained_tail_bias) = match self {
            Self::Ctc => (true, "ctc.head.weight", "ctc.head.bias"),
            Self::Tdt => (false, "enc.proj.weight", "enc.proj.bias"),
        };
        FastConformerMemoryTopology {
            n_layers,
            hidden_size,
            checkpoint_has_projection_biases,
            bound_tail_weight,
            retained_tail_bias,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ParakeetEncoderWeights {
    pub subsampling: Vec<NamedTensor>,
    pub layers: Vec<FastConformerLayerWeights>,
    pub weight: NamedTensor,
    pub bias: NamedTensor,
}

impl ParakeetEncoderWeights {
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        crate::models::parakeet_runtime_memory::fastconformer_weights_retained_bytes(
            &self.subsampling,
            &self.layers,
            &[&self.weight, &self.bias],
        )
    }

    pub(crate) fn load<E: FastConformerWeightsError>(
        reader: &GgufTensorDataReader,
        guard: &TensorReadGuard,
        n_layers: usize,
        hidden_size: usize,
        variant: Parakeet,
    ) -> Result<Self, E> {
        let topology = variant.topology(n_layers, hidden_size);
        let subsampling = super::load_fastconformer_subsampling::<E>(reader, guard)?;
        let mut layers = Vec::with_capacity(n_layers);
        for layer in 0..n_layers {
            layers.push(super::load_fastconformer_layer::<E>(
                reader,
                guard,
                layer,
                hidden_size,
                topology.checkpoint_has_projection_biases,
            )?);
        }
        // The caller checks family-specific element counts before dropping
        // the bound weight payload. The bias stays in the static arena.
        Ok(Self {
            subsampling,
            layers,
            weight: super::load_named::<E>(reader, guard, topology.bound_tail_weight)?,
            bias: super::load_named::<E>(reader, guard, topology.retained_tail_bias)?,
        })
    }
}

pub(crate) struct ParakeetEncoder {
    pub core: FastConformerEncoderCore,
    weight: WeightSlot,
    bias: GgmlStaticTensor,
    variant: Parakeet,
}

impl ParakeetEncoder {
    pub(crate) fn build<E: FastConformerGraphError>(
        config: GgmlCpuGraphConfig,
        hidden_size: usize,
        preflight: &GgufRuntimeSourcePreflight,
        weights: &ParakeetEncoderWeights,
        variant: Parakeet,
    ) -> Result<Self, E> {
        let bias_name = match variant {
            Parakeet::Ctc => "ctc_head_b",
            Parakeet::Tdt => "enc_proj_b",
        };
        let (core, (weight, bias)) = FastConformerEncoderCore::build::<E, _>(
            config,
            1,
            hidden_size,
            preflight,
            &weights.subsampling,
            &weights.layers,
            |arena, loaded| {
                let weight = super::bind_loaded::<E>(loaded, &weights.weight.name)?;
                let bias = super::alloc_static::<E>(arena, &weights.bias, bias_name)?;
                Ok((weight, bias))
            },
            |arena, &(_, bias)| super::upload_static(arena, bias, &weights.bias, bias_name),
        )?;
        Ok(Self {
            core,
            weight,
            bias,
            variant,
        })
    }

    pub(crate) fn encode<E: FastConformerGraphError>(
        &mut self,
        mel: &ParakeetMelFeatures,
        config: FastConformerStackConfig,
        n_mels: usize,
        width: usize,
        execution_failed: fn(String) -> E,
    ) -> Result<(usize, Vec<f32>), E> {
        let (mel_name, pos_name, reshape, matmul, bias, output, overflow) = match self.variant {
            Parakeet::Ctc => (
                "parakeet_mel",
                "parakeet_rel_pos",
                "ctc_head_reshape",
                "ctc_head_matmul",
                "ctc_head_bias",
                "set_output_logits",
                "logits overflow",
            ),
            Parakeet::Tdt => (
                "parakeet_tdt_mel",
                "parakeet_tdt_rel_pos",
                "enc_proj_reshape",
                "enc_proj_matmul",
                "enc_proj_bias",
                "set_output_features",
                "features overflow",
            ),
        };
        let core = &mut self.core;
        let mut graph = core.runner.start_graph();
        let stack = super::build_conformer_stack::<E>(
            &mut graph,
            &core.arena,
            core.relative_position_inverse_timescales,
            &core.sub,
            &core.layers,
            config,
            n_mels,
            mel.n_mels,
            mel.n_frames,
            mel_name,
            pos_name,
        )?;
        // The final block already applied out_norm. Both heads consume it directly.
        let head = graph
            .reshape_2d(self.weight.graph(&core.arena), config.hidden_size, width)
            .map_err(build_err::<E>(reshape))?;
        let projected = graph
            .mul_mat(head, stack.state)
            .map_err(build_err::<E>(matmul))?;
        let projected = graph
            .add(projected, core.arena.graph_tensor(self.bias))
            .map_err(build_err::<E>(bias))?;
        graph
            .set_output(projected)
            .map_err(build_err::<E>(output))?;
        // Prepare before upload so the scheduler can reuse layer buffers.
        graph
            .prepare_outputs_for_upload(&[projected])
            .map_err(build_err::<E>("prepare_outputs"))?;
        super::upload_graph_f32::<E>(&mut graph, stack.mel_t, &mel.data, "upload_mel")?;
        super::upload_graph_f32::<E>(
            &mut graph,
            stack.positions_t,
            &stack.positions,
            "upload_positions",
        )?;
        let want = width
            .checked_mul(stack.subsampled_frames)
            .ok_or_else(|| E::shape(overflow.into()))?;
        let values = graph
            .compute_output_f32(projected, want)
            .map_err(|error| execution_failed(error.to_string()))?;
        Ok((stack.subsampled_frames, values))
    }
}
