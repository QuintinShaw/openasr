use super::ggml_tensor_binding::{
    WhisperGgufDecoderLayerTensorBindings, WhisperGgufTensorBindings,
};
use super::ggml_weight::{WeightLoadError, WhisperMaterializedTensor, materialize_binding};
use crate::GgufTensorDataReader;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WhisperDecoderLayerWeightBundle {
    pub layer_idx: usize,
    pub self_attn_layer_norm_weight: WhisperMaterializedTensor,
    pub self_attn_layer_norm_bias: WhisperMaterializedTensor,
    pub self_attn_q_weight: WhisperMaterializedTensor,
    pub self_attn_q_bias: WhisperMaterializedTensor,
    pub self_attn_k_weight: WhisperMaterializedTensor,
    pub self_attn_v_weight: WhisperMaterializedTensor,
    pub self_attn_v_bias: WhisperMaterializedTensor,
    pub self_attn_out_weight: WhisperMaterializedTensor,
    pub self_attn_out_bias: WhisperMaterializedTensor,
    pub cross_attn_layer_norm_weight: WhisperMaterializedTensor,
    pub cross_attn_layer_norm_bias: WhisperMaterializedTensor,
    pub cross_attn_q_weight: WhisperMaterializedTensor,
    pub cross_attn_q_bias: WhisperMaterializedTensor,
    pub cross_attn_k_weight: WhisperMaterializedTensor,
    pub cross_attn_v_weight: WhisperMaterializedTensor,
    pub cross_attn_v_bias: WhisperMaterializedTensor,
    pub cross_attn_out_weight: WhisperMaterializedTensor,
    pub cross_attn_out_bias: WhisperMaterializedTensor,
    pub mlp_norm_weight: WhisperMaterializedTensor,
    pub mlp_norm_bias: WhisperMaterializedTensor,
    pub fc1_weight: WhisperMaterializedTensor,
    pub fc1_bias: WhisperMaterializedTensor,
    pub fc2_weight: WhisperMaterializedTensor,
    pub fc2_bias: WhisperMaterializedTensor,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WhisperDecoderWeightBundle {
    pub token_embedding: WhisperMaterializedTensor,
    pub positional_embedding: WhisperMaterializedTensor,
    pub layers: Vec<WhisperDecoderLayerWeightBundle>,
    pub final_layer_norm_weight: WhisperMaterializedTensor,
    pub final_layer_norm_bias: WhisperMaterializedTensor,
    pub output_projection_weight: Option<WhisperMaterializedTensor>,
}

impl WhisperDecoderWeightBundle {
    pub(crate) fn materialized_tensor_count(&self) -> usize {
        let output_projection_count = usize::from(self.output_projection_weight.is_some());
        let global_count = 4 + output_projection_count;
        let layer_count = self.layers.len().saturating_mul(26);
        global_count + layer_count
    }
}

pub(super) fn materialize_whisper_decoder_weight_bundle(
    bindings: &WhisperGgufTensorBindings,
    reader: &GgufTensorDataReader,
) -> Result<WhisperDecoderWeightBundle, WeightLoadError> {
    let decoder = bindings.decoder();
    if decoder.layers.len() != decoder.n_text_layer {
        return Err(WeightLoadError::BindingInvariant {
            reason: format!(
                "decoder layer count mismatch: expected {}, got {}",
                decoder.n_text_layer,
                decoder.layers.len()
            ),
        });
    }

    let mut layers = Vec::with_capacity(decoder.layers.len());
    for layer in &decoder.layers {
        layers.push(materialize_layer(layer, reader)?);
    }

    let token_embedding = materialize_binding(&decoder.token_embedding, reader)?;
    let output_projection_weight = if decoder.output_projection_weight.resolved_name
        == decoder.token_embedding.resolved_name
    {
        None
    } else {
        Some(materialize_binding(
            &decoder.output_projection_weight,
            reader,
        )?)
    };

    Ok(WhisperDecoderWeightBundle {
        token_embedding,
        positional_embedding: materialize_binding(&decoder.positional_embedding, reader)?,
        layers,
        final_layer_norm_weight: materialize_binding(&decoder.final_layer_norm_weight, reader)?,
        final_layer_norm_bias: materialize_binding(&decoder.final_layer_norm_bias, reader)?,
        output_projection_weight,
    })
}

fn materialize_layer(
    layer: &WhisperGgufDecoderLayerTensorBindings,
    reader: &GgufTensorDataReader,
) -> Result<WhisperDecoderLayerWeightBundle, WeightLoadError> {
    Ok(WhisperDecoderLayerWeightBundle {
        layer_idx: layer.layer_idx,
        self_attn_layer_norm_weight: materialize_binding(
            &layer.self_attn_layer_norm_weight,
            reader,
        )?,
        self_attn_layer_norm_bias: materialize_binding(&layer.self_attn_layer_norm_bias, reader)?,
        self_attn_q_weight: materialize_binding(&layer.self_attn_q_weight, reader)?,
        self_attn_q_bias: materialize_binding(&layer.self_attn_q_bias, reader)?,
        self_attn_k_weight: materialize_binding(&layer.self_attn_k_weight, reader)?,
        self_attn_v_weight: materialize_binding(&layer.self_attn_v_weight, reader)?,
        self_attn_v_bias: materialize_binding(&layer.self_attn_v_bias, reader)?,
        self_attn_out_weight: materialize_binding(&layer.self_attn_out_weight, reader)?,
        self_attn_out_bias: materialize_binding(&layer.self_attn_out_bias, reader)?,
        cross_attn_layer_norm_weight: materialize_binding(
            &layer.cross_attn_layer_norm_weight,
            reader,
        )?,
        cross_attn_layer_norm_bias: materialize_binding(&layer.cross_attn_layer_norm_bias, reader)?,
        cross_attn_q_weight: materialize_binding(&layer.cross_attn_q_weight, reader)?,
        cross_attn_q_bias: materialize_binding(&layer.cross_attn_q_bias, reader)?,
        cross_attn_k_weight: materialize_binding(&layer.cross_attn_k_weight, reader)?,
        cross_attn_v_weight: materialize_binding(&layer.cross_attn_v_weight, reader)?,
        cross_attn_v_bias: materialize_binding(&layer.cross_attn_v_bias, reader)?,
        cross_attn_out_weight: materialize_binding(&layer.cross_attn_out_weight, reader)?,
        cross_attn_out_bias: materialize_binding(&layer.cross_attn_out_bias, reader)?,
        mlp_norm_weight: materialize_binding(&layer.mlp_norm_weight, reader)?,
        mlp_norm_bias: materialize_binding(&layer.mlp_norm_bias, reader)?,
        fc1_weight: materialize_binding(&layer.fc1_weight, reader)?,
        fc1_bias: materialize_binding(&layer.fc1_bias, reader)?,
        fc2_weight: materialize_binding(&layer.fc2_weight, reader)?,
        fc2_bias: materialize_binding(&layer.fc2_bias, reader)?,
    })
}

#[cfg(test)]
mod tests {
    use tempfile::NamedTempFile;

    use super::super::ggml_weight::WhisperMaterializedTensorPayload;
    use super::*;
    use crate::GgufTensorDataReadError;
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
    use crate::{GgufTensorDataReader, read_gguf_tensor_index};

    #[test]
    fn tiny_valid_bundle_materializes_successfully() {
        let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
        let file = write_spec(&spec);
        let bindings = bind_for_test(file.path(), &one_layer_context());
        let reader = GgufTensorDataReader::from_path(file.path()).expect("create tensor reader");

        let bundle =
            materialize_whisper_decoder_weight_bundle(&bindings, &reader).expect("materialize");

        assert_eq!(bundle.layers.len(), 1);
        assert_eq!(bundle.materialized_tensor_count(), 30);
        assert!(
            bundle.output_projection_weight.is_none(),
            "decoder output projection should alias token embedding when bindings share tensor name"
        );
        match &bundle.token_embedding.payload {
            WhisperMaterializedTensorPayload::F32(values) => assert_eq!(values.len(), 512),
            payload => panic!("unexpected payload kind: {payload:?}"),
        }
    }

    #[test]
    fn missing_tensor_fails_with_read_error() {
        let base_spec =
            TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
        let binding_file = write_spec(&base_spec);
        let bindings = bind_for_test(binding_file.path(), &one_layer_context());
        let reader_file = write_spec(&base_spec.with_whisper_missing_required_tensor(
            "model.decoder.layers.0.encoder_attn.k_proj.weight",
        ));
        let reader =
            GgufTensorDataReader::from_path(reader_file.path()).expect("create tensor reader");

        let error = materialize_whisper_decoder_weight_bundle(&bindings, &reader)
            .expect_err("missing tensor must fail closed");
        assert!(matches!(
            error,
            WeightLoadError::TensorRead {
                source,
                ..
            } if matches!(source.as_ref(), GgufTensorDataReadError::TensorNotFound { .. })
        ));
    }

    #[test]
    fn shape_mismatch_fails_with_binding_shape_error() {
        let base_spec =
            TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
        let binding_file = write_spec(&base_spec);
        let bindings = bind_for_test(binding_file.path(), &one_layer_context());
        let reader_file = write_spec(&base_spec.with_whisper_required_tensor_shape_mismatch(
            "model.decoder.layers.0.fc2.weight",
            [8_u64, 8],
        ));
        let reader =
            GgufTensorDataReader::from_path(reader_file.path()).expect("create tensor reader");

        let error = materialize_whisper_decoder_weight_bundle(&bindings, &reader)
            .expect_err("shape mismatch must fail closed");
        assert!(matches!(
            error,
            WeightLoadError::BindingShapeMismatch { .. }
        ));
    }

    #[test]
    fn vocab_embedding_mismatch_fails_closed() {
        let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
        let file = write_spec(&spec);
        let index = read_gguf_tensor_index(file.path()).expect("read tensor index");
        let context = super::super::ggml_tensor_binding::WhisperGgufTensorBindingContext {
            n_vocab: 65,
            ..one_layer_context()
        };

        let error = super::super::ggml_tensor_binding::bind_whisper_gguf_tensors(&context, &index)
            .expect_err("vocab mismatch must fail closed");
        assert!(matches!(
            error,
            super::super::ggml_tensor_binding::WhisperGgufTensorBindingError::TensorShapeMismatch { .. }
                | super::super::ggml_tensor_binding::WhisperGgufTensorBindingError::DecoderInvariant { .. }
        ));
    }

    fn bind_for_test(
        path: &std::path::Path,
        context: &super::super::ggml_tensor_binding::WhisperGgufTensorBindingContext,
    ) -> WhisperGgufTensorBindings {
        let index = read_gguf_tensor_index(path).expect("read tensor index");
        super::super::ggml_tensor_binding::bind_whisper_gguf_tensors(context, &index)
            .expect("bind whisper tensors")
    }

    fn one_layer_context() -> super::super::ggml_tensor_binding::WhisperGgufTensorBindingContext {
        super::super::ggml_tensor_binding::WhisperGgufTensorBindingContext {
            n_audio_layer: 1,
            n_audio_state: 8,
            n_audio_head: 4,
            n_mels: 4,
            n_audio_ctx: 128,
            n_text_layer: 1,
            n_text_state: 8,
            n_text_head: 4,
            n_text_ctx: 128,
            n_vocab: 64,
        }
    }

    fn write_spec(spec: &TinyGgufFixtureSpec) -> NamedTempFile {
        let file = NamedTempFile::new().expect("temp file");
        write_tiny_gguf_runtime_source(file.path(), spec).expect("write gguf fixture");
        file
    }
}
