use super::ggml_tensor_binding::{
    WhisperGgufEncoderLayerTensorBindings, WhisperGgufTensorBindings,
};
use super::ggml_weight::{WeightLoadError, WhisperMaterializedTensor, materialize_binding};
use crate::GgufTensorDataReader;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WhisperEncoderPreludeWeightBundle {
    pub conv1_weight: WhisperMaterializedTensor,
    pub conv1_bias: WhisperMaterializedTensor,
    pub conv2_weight: WhisperMaterializedTensor,
    pub conv2_bias: WhisperMaterializedTensor,
    pub positional_embedding: WhisperMaterializedTensor,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WhisperEncoderLayerWeightBundle {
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
    pub mlp_norm_weight: WhisperMaterializedTensor,
    pub mlp_norm_bias: WhisperMaterializedTensor,
    pub fc1_weight: WhisperMaterializedTensor,
    pub fc1_bias: WhisperMaterializedTensor,
    pub fc2_weight: WhisperMaterializedTensor,
    pub fc2_bias: WhisperMaterializedTensor,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WhisperEncoderFinalNormWeightBundle {
    pub weight: WhisperMaterializedTensor,
    pub bias: WhisperMaterializedTensor,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WhisperEncoderWeightBundle {
    pub prelude: WhisperEncoderPreludeWeightBundle,
    pub layers: Vec<WhisperEncoderLayerWeightBundle>,
    pub final_norm: WhisperEncoderFinalNormWeightBundle,
}

impl WhisperEncoderWeightBundle {
    pub(crate) fn materialized_tensor_count(&self) -> usize {
        let prelude_count = 5;
        let layer_count = self.layers.len().saturating_mul(15);
        let final_norm_count = 2;
        prelude_count + layer_count + final_norm_count
    }

    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        for tensor in [
            &self.prelude.conv1_weight,
            &self.prelude.conv1_bias,
            &self.prelude.conv2_weight,
            &self.prelude.conv2_bias,
            &self.prelude.positional_embedding,
            &self.final_norm.weight,
            &self.final_norm.bias,
        ] {
            tensor.add_retained_system_memory(&mut bytes, "whisper encoder tensor")?;
        }
        bytes.add_vec(&self.layers, "whisper encoder layers")?;
        for layer in &self.layers {
            for tensor in [
                &layer.self_attn_layer_norm_weight,
                &layer.self_attn_layer_norm_bias,
                &layer.self_attn_q_weight,
                &layer.self_attn_q_bias,
                &layer.self_attn_k_weight,
                &layer.self_attn_v_weight,
                &layer.self_attn_v_bias,
                &layer.self_attn_out_weight,
                &layer.self_attn_out_bias,
                &layer.mlp_norm_weight,
                &layer.mlp_norm_bias,
                &layer.fc1_weight,
                &layer.fc1_bias,
                &layer.fc2_weight,
                &layer.fc2_bias,
            ] {
                tensor.add_retained_system_memory(&mut bytes, "whisper encoder layer tensor")?;
            }
        }
        Ok(bytes.finish())
    }
}

pub(super) fn materialize_whisper_encoder_weight_bundle(
    bindings: &WhisperGgufTensorBindings,
    reader: &GgufTensorDataReader,
) -> Result<WhisperEncoderWeightBundle, WeightLoadError> {
    let encoder = bindings.encoder();
    if encoder.layers.len() != encoder.n_audio_layer {
        return Err(WeightLoadError::BindingInvariant {
            reason: format!(
                "encoder layer count mismatch: expected {}, got {}",
                encoder.n_audio_layer,
                encoder.layers.len()
            ),
        });
    }
    let prelude = WhisperEncoderPreludeWeightBundle {
        conv1_weight: materialize_binding(&encoder.prelude.conv1_weight, reader)?,
        conv1_bias: materialize_binding(&encoder.prelude.conv1_bias, reader)?,
        conv2_weight: materialize_binding(&encoder.prelude.conv2_weight, reader)?,
        conv2_bias: materialize_binding(&encoder.prelude.conv2_bias, reader)?,
        positional_embedding: materialize_binding(&encoder.prelude.positional_embedding, reader)?,
    };

    let mut layers = Vec::with_capacity(encoder.layers.len());
    for layer in &encoder.layers {
        layers.push(materialize_layer(layer, reader)?);
    }

    let final_norm = WhisperEncoderFinalNormWeightBundle {
        weight: materialize_binding(&encoder.final_layer_norm_weight, reader)?,
        bias: materialize_binding(&encoder.final_layer_norm_bias, reader)?,
    };
    Ok(WhisperEncoderWeightBundle {
        prelude,
        layers,
        final_norm,
    })
}

fn materialize_layer(
    layer: &WhisperGgufEncoderLayerTensorBindings,
    reader: &GgufTensorDataReader,
) -> Result<WhisperEncoderLayerWeightBundle, WeightLoadError> {
    Ok(WhisperEncoderLayerWeightBundle {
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
            materialize_whisper_encoder_weight_bundle(&bindings, &reader).expect("materialize");

        assert_eq!(bundle.layers.len(), 1);
        assert_eq!(bundle.materialized_tensor_count(), 22);
        match &bundle.prelude.conv1_weight.payload {
            WhisperMaterializedTensorPayload::F32(values) => assert_eq!(values.len(), 96),
            payload => panic!("unexpected payload kind: {payload:?}"),
        }
    }

    #[test]
    fn missing_tensor_fails_with_read_error() {
        let base_spec =
            TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
        let binding_file = write_spec(&base_spec);
        let bindings = bind_for_test(binding_file.path(), &one_layer_context());
        let reader_file = write_spec(
            &base_spec.with_whisper_missing_required_tensor("model.encoder.layers.0.fc2.weight"),
        );
        let reader =
            GgufTensorDataReader::from_path(reader_file.path()).expect("create tensor reader");

        let error = materialize_whisper_encoder_weight_bundle(&bindings, &reader)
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
            "model.encoder.layers.0.fc2.weight",
            [8_u64, 8],
        ));
        let reader =
            GgufTensorDataReader::from_path(reader_file.path()).expect("create tensor reader");

        let error = materialize_whisper_encoder_weight_bundle(&bindings, &reader)
            .expect_err("shape mismatch must fail closed");
        assert!(matches!(
            error,
            WeightLoadError::BindingShapeMismatch { .. }
        ));
    }

    #[test]
    fn type_mismatch_fails_with_binding_type_error() {
        let base_spec =
            TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
        let binding_file = write_spec(&base_spec);
        let bindings = bind_for_test(binding_file.path(), &one_layer_context());
        let reader_file =
            write_spec(&base_spec.with_tensor_f16("model.encoder.layers.0.fc2.weight"));
        let reader =
            GgufTensorDataReader::from_path(reader_file.path()).expect("create tensor reader");

        let error = materialize_whisper_encoder_weight_bundle(&bindings, &reader)
            .expect_err("type mismatch must fail closed");
        assert!(matches!(error, WeightLoadError::BindingTypeMismatch { .. }));
    }

    #[test]
    fn unsupported_tensor_type_fails_closed() {
        let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture")
            .with_tensor_type("model.encoder.layers.0.self_attn.q_proj.weight", 26);
        let file = write_spec(&spec);
        let bindings = bind_for_test(file.path(), &one_layer_context());
        let reader = GgufTensorDataReader::from_path(file.path()).expect("create tensor reader");

        let error = materialize_whisper_encoder_weight_bundle(&bindings, &reader)
            .expect_err("unsupported type must fail closed");
        assert!(matches!(
            error,
            WeightLoadError::UnsupportedTensorType { .. }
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
