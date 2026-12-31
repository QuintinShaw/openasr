//! End-to-end conformance for the encoder fixture.
//!
//! Default (weight-free) chain: tiny encoder-subset safetensors -> importer
//! over the test pack seam -> verified pack -> verifier re-acceptance ->
//! encoder graph built from the verified pack tensors. The real-checkpoint
//! metric run against the committed goldens lives in
//! `encoder_graph::tests::real_checkpoint_parity_reports_frozen_limit_metrics`
//! (ignored/opt-in). It gates encoder hidden states on max_abs <= 0.001 and
//! min per-frame cosine >= 0.9999, and projected embeddings on global
//! relative L2 <= 1e-4 and min per-frame cosine >= 0.9999. Projected max_abs
//! is reported only and is not gated.

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::ggml_runtime::GgmlCpuGraphBackend;
    use crate::models::omnilingual_llm::encoder_graph::{
        OmnilingualLlmAttentionConfig, OmnilingualLlmEncoderGraph,
    };
    use crate::models::omnilingual_llm::package_import::{
        OmnilingualLlmImportRequest, convert_omnilingual_llm_safetensors_to_runtime_pack,
    };
    use crate::models::omnilingual_llm::{
        FIXTURE_ADAPTER_ID, FIXTURE_MODEL_ARCHITECTURE, FIXTURE_MODEL_FAMILY,
        omnilingual_llm_fixture_registry_for_test,
    };
    use crate::models::pack_quant::PackQuant;
    use crate::models::pack_verifier::{PackCandidate, PackRoute, PackVerifier};

    fn values_for(shape: &[u64]) -> Vec<f32> {
        let count: u64 = shape.iter().product();
        vec![0.01; count as usize]
    }

    fn push(tensors: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: &str, shape: &[u64]) {
        tensors.push((name.to_string(), shape.to_vec(), values_for(shape)));
    }

    /// Minimal on-disk F32 safetensors writer (same shape as the importer
    /// test helper): 8-byte LE header length, JSON header, raw bytes.
    fn write_minimal_safetensors(path: &Path, tensors: &[(&str, Vec<u64>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut blob = Vec::new();
        for (name, shape, values) in tensors {
            let start = blob.len();
            for value in values {
                blob.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, blob.len()],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&blob);
        std::fs::write(path, file_bytes).unwrap();
    }

    /// Tiny-dimension analogue of the 423-tensor encoder subset:
    /// fe_channels=4, hidden=8, ffn=16, proj=16, 7 frontend layers,
    /// 24 encoder layers, pos-conv kernel 4 with 2 inputs per group.
    fn synthetic_inventory() -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        for layer in 0..7 {
            let in_channels = if layer == 0 { 1 } else { 4 };
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.conv.weight"),
                &[4, in_channels, 2],
            );
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.conv.bias"),
                &[4],
            );
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.layer_norm.weight"),
                &[4],
            );
            push(
                &mut tensors,
                &format!("encoder_frontend.feature_extractor.layers.{layer}.layer_norm.bias"),
                &[4],
            );
        }
        push(
            &mut tensors,
            "encoder_frontend.post_extract_layer_norm.weight",
            &[4],
        );
        push(
            &mut tensors,
            "encoder_frontend.post_extract_layer_norm.bias",
            &[4],
        );
        push(
            &mut tensors,
            "encoder_frontend.model_dim_proj.weight",
            &[8, 4],
        );
        push(&mut tensors, "encoder_frontend.model_dim_proj.bias", &[8]);
        push(&mut tensors, "encoder_frontend.pos_encoder.conv.bias", &[8]);
        push(
            &mut tensors,
            "encoder_frontend.pos_encoder.conv.weight_g",
            &[1, 1, 4],
        );
        push(
            &mut tensors,
            "encoder_frontend.pos_encoder.conv.weight_v",
            &[8, 2, 4],
        );

        push(&mut tensors, "encoder.layer_norm.weight", &[8]);
        push(&mut tensors, "encoder.layer_norm.bias", &[8]);
        for layer in 0..24 {
            let base = format!("encoder.layers.{layer}");
            push(
                &mut tensors,
                &format!("{base}.self_attn_layer_norm.weight"),
                &[8],
            );
            push(
                &mut tensors,
                &format!("{base}.self_attn_layer_norm.bias"),
                &[8],
            );
            for proj in ["q_proj", "k_proj", "v_proj", "output_proj"] {
                push(
                    &mut tensors,
                    &format!("{base}.self_attn.{proj}.weight"),
                    &[8, 8],
                );
                push(&mut tensors, &format!("{base}.self_attn.{proj}.bias"), &[8]);
            }
            push(&mut tensors, &format!("{base}.ffn_layer_norm.weight"), &[8]);
            push(&mut tensors, &format!("{base}.ffn_layer_norm.bias"), &[8]);
            push(
                &mut tensors,
                &format!("{base}.ffn.inner_proj.weight"),
                &[16, 8],
            );
            push(&mut tensors, &format!("{base}.ffn.inner_proj.bias"), &[16]);
            push(
                &mut tensors,
                &format!("{base}.ffn.output_proj.weight"),
                &[8, 16],
            );
            push(&mut tensors, &format!("{base}.ffn.output_proj.bias"), &[8]);
        }

        push(&mut tensors, "encoder_proj.weight", &[16, 8]);
        push(&mut tensors, "encoder_proj.bias", &[16]);
        tensors
    }

    #[test]
    fn chain_runs_from_safetensors_to_verified_pack_graph() {
        let directory = tempfile::tempdir().expect("tempdir");
        let inventory = synthetic_inventory();
        assert_eq!(inventory.len(), 423, "source subset must hold 423 tensors");
        let refs: Vec<(&str, Vec<u64>, Vec<f32>)> = inventory
            .iter()
            .map(|(name, shape, values)| (name.as_str(), shape.clone(), values.clone()))
            .collect();
        let source = directory.path().join("source.safetensors");
        write_minimal_safetensors(&source, &refs);
        let pack_path = directory.path().join("conformance.oasr");

        // Importer -> envelope/writer -> verified pack (fixture registry).
        let imported = convert_omnilingual_llm_safetensors_to_runtime_pack(
            &OmnilingualLlmImportRequest {
                safetensors_path: source,
                output_root: pack_path.clone(),
                model_id: "omnilingual-llm-fixture".to_string(),
                quantization: PackQuant::Fp16,
                attention_heads: 2,
                head_dim: 4,
                diagnostic_f32_storage: true,
            },
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect("tiny encoder subset imports through the test pack chain");
        assert_eq!(imported.tensor_count, 422);
        assert_eq!(imported.output_path, pack_path);
        assert!(pack_path.exists());

        // Independent verifier re-acceptance of the exact pack generation.
        let reverified = PackVerifier
            .verify_candidate_with_registry_for_test(
                PackCandidate::new(&pack_path),
                omnilingual_llm_fixture_registry_for_test(),
            )
            .expect("verifier accepts the imported pack under the fixture registry");
        assert_eq!(
            reverified.route(),
            &PackRoute::Asr {
                model_family: FIXTURE_MODEL_FAMILY,
                model_architecture: FIXTURE_MODEL_ARCHITECTURE,
            }
        );

        // Graph executes from the reverified pack tensors (no shortcuts).
        let mut graph = OmnilingualLlmEncoderGraph::new(
            &reverified,
            GgmlCpuGraphBackend::Cpu,
            OmnilingualLlmAttentionConfig {
                attention_heads: 2,
                head_dim: 4,
            },
        )
        .expect("graph builds from the verified pack");
        let samples: Vec<f32> = (0..8192)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin() * 0.3)
            .collect();
        let out = graph.encode(&samples).expect("conformance encode runs");
        assert_eq!(out.hidden_dim, 8);
        assert_eq!(out.projection_dim, 16);
        assert_eq!(out.hidden_states.len(), out.frames * 8);
        assert_eq!(out.projected.len(), out.frames * 16);
        assert!(out.hidden_states.iter().all(|v| v.is_finite()));
        assert!(out.projected.iter().all(|v| v.is_finite()));

        // The fixture introduces no production registration or release marking.
        let builtins = crate::arch::OpenAsrArchitectureRegistry::with_builtins();
        assert!(
            builtins
                .find_by_model_architecture(FIXTURE_MODEL_ARCHITECTURE)
                .is_none(),
            "no production descriptor row may be added for the fixture"
        );
        assert!(
            builtins.find_by_adapter_id(FIXTURE_ADAPTER_ID).is_none(),
            "no production adapter row may be added for the fixture"
        );
    }
}
