//! OmniASR LLM encoder test fixture.
//!
//! This module is compiled only under `cfg(test)`. It holds the fixture
//! architecture descriptor used to exercise the shared pack chain
//! (envelope, writer, verifier) before any production descriptor row is
//! registered. The descriptor carries the real approved architecture names
//! for the family, but it is never added to `BUILTIN_ARCHITECTURE_DESCRIPTORS`
//! and production pack code never resolves through it.
//!
//! Facets that the pack chain does not read are explicit test stubs.
//! The fixture makes no production language claim: `recognized_languages`
//! is empty, so `validate_references` must not be called on this registry.
//! The language table import lives in `language_table` and the tokenizer
//! import in `tokenizer`; the language prompt, the decoder, and the
//! production descriptor are deferred to later production changes.

use crate::arch::{
    DEFAULT_ENCODER_SAFE_CHUNK_SECONDS, OpenAsrArchitectureDescriptor, OpenAsrArchitectureRegistry,
    OpenAsrBlockStackStrategy, OpenAsrConformanceContract, OpenAsrDecodeDriverStrategy,
    OpenAsrDecoderStateTopology, OpenAsrDialectCapability, OpenAsrEncoderAttentionSpan,
    OpenAsrExecutionContract, OpenAsrIdentityContract, OpenAsrInvocationSpan,
    OpenAsrLongformSliceShape, OpenAsrOptimizationContract, OpenAsrPackContract,
    OpenAsrPackImportSurface, OpenAsrPhraseBiasStrategy, OpenAsrQuantizationContract,
    OpenAsrTopologyContract, OpenAsrWordTimestampStrategy, SpeakerSegmentationSource,
    StreamingPartialGranularity, WordTimestampSource,
};
use crate::device::execution_policy::ExecutionCapabilities;
use crate::ggml_runtime::AutoGpuPolicy;
use crate::models::ggml_family_adapter::{GgmlExecutionCapability, LanguageFamilyHint};
use crate::models::pack_quant::{QuantizedAxis, TensorQuantizationContract, TensorRole};

pub(crate) mod conformance;
pub(crate) mod encoder_graph;
pub(crate) mod language_table;
pub(crate) mod package_import;
pub(crate) mod tokenizer;

/// Approved real names for the family. The values are the production names;
/// the fixture marking comes from the `cfg(test)` compilation of this
/// module and from the `fixture.v0` component ids below.
pub(crate) const FIXTURE_MODEL_FAMILY: &str = "omnilingual-llm";
pub(crate) const FIXTURE_MODEL_ARCHITECTURE: &str = "omnilingual-llm";
pub(crate) const FIXTURE_ADAPTER_ID: &str = "ggml-family-omnilingual-llm-runtime-v1";
pub(crate) const FIXTURE_PROFILE_ID: &str = "omnilingual-llm";
pub(crate) const FIXTURE_CATALOG_FAMILY_ID: &str = "omnilingual";
pub(crate) const FIXTURE_MODULE_SLUG: &str = "omnilingual_llm";

/// Pack metadata keys written by the fixture importer. The descriptor
/// declares exactly this schema; keep it in sync with `runtime_metadata`
/// in `package_import.rs`.
pub(crate) const FIXTURE_HPARAM_SCHEMA: &[&str] = &[
    "omnilingual_llm.n_layers",
    "omnilingual_llm.hidden_size",
    "omnilingual_llm.n_heads",
    "omnilingual_llm.head_dim",
    "omnilingual_llm.ffn_dim",
    "omnilingual_llm.n_fe_layers",
    "omnilingual_llm.fe_channels",
    "omnilingual_llm.proj_out_dim",
    "omnilingual_llm.pos_conv_kernel",
    "omnilingual_llm.pos_conv_in_per_group",
    "omnilingual_llm.pos_conv_groups",
];

pub(crate) const FIXTURE_AUDIO_FRONTEND_ID: &str =
    "omnilingual-llm.raw-waveform.16khz.mono.fixture.v0";
pub(crate) const FIXTURE_RUNTIME_TENSOR_CONTRACT_ID: &str =
    "omnilingual-llm.runtime-tensors.fixture.v0";
pub(crate) const FIXTURE_TOKENIZER_ID: &str = "omnilingual-llm.tokenizer.fixture.v0";
pub(crate) const FIXTURE_DECODE_POLICY_ID: &str = "omnilingual-llm.greedy.llm.fixture.v0";
pub(crate) const FIXTURE_EXECUTOR_COMPONENT_ID: &str = "omnilingual-llm.ggml-executor.fixture.v0";

/// Runtime tensors of the encoder family live under the `enc.` prefix. The
/// projection weight (`enc.proj.weight`) is an acoustic encoder matrix with
/// the shared Q8_0 floor. Rank checks in the shared quant policy keep conv
/// kernels, biases, and norm vectors non-quantizable.
const FIXTURE_AUDIO_ENCODER_TENSOR_NAME_PREFIXES: &[&str] = &["enc."];

fn classify_fixture_tensor(name: &str) -> TensorRole {
    TensorRole::weight_by_encoder_prefix(name, FIXTURE_AUDIO_ENCODER_TENSOR_NAME_PREFIXES)
}

/// Real quantization contract for this architecture, shared by the fixture
/// descriptor and (later) the production importer. It is not a stub: the
/// classifier decides the Q8_0 floor for encoder matrices.
pub(crate) const FIXTURE_TENSOR_QUANTIZATION_CONTRACT: TensorQuantizationContract =
    TensorQuantizationContract::SemanticRolesV1 {
        model_architecture: FIXTURE_MODEL_ARCHITECTURE,
        classify: classify_fixture_tensor,
        quantized_axis: QuantizedAxis::First,
    };

/// Stub runtime validator for the fixture pack chain. The pack chain calls
/// this hook after adapter selection; a fixture pack carries one synthetic
/// tensor, so the stub accepts any well-formed preflight.
fn fixture_runtime_validator(_preflight: &crate::GgufRuntimeSourcePreflight) -> Result<(), String> {
    Ok(())
}

/// Stub runtime factory. No executor exists for the fixture, and the pack
/// seam tests never materialize one.
fn fixture_runtime_factory() -> crate::models::executor_component_registry::BuiltinExecutorHandle {
    panic!("fixture descriptor has no executor; the pack seam test never materializes one")
}

/// Fixture descriptor for the pack seam. Identity and quantization facts
/// are real; every facet the pack chain does not read is an explicit test
/// stub, marked as such in the field values below.
pub(crate) const OMNILINGUAL_LLM_FIXTURE_DESCRIPTOR: OpenAsrArchitectureDescriptor =
    OpenAsrArchitectureDescriptor {
        resident_footprint:
            crate::arch::runtime_footprint::OMNILINGUAL_LLM_FIXTURE_RESIDENT_FOOTPRINT,
        identity: OpenAsrIdentityContract {
            runtime_architecture_aliases: &[FIXTURE_MODEL_ARCHITECTURE],
            model_family: FIXTURE_MODEL_FAMILY,
            model_architecture: FIXTURE_MODEL_ARCHITECTURE,
            adapter_id: FIXTURE_ADAPTER_ID,
            catalog_family_id: FIXTURE_CATALOG_FAMILY_ID,
            module_slug: FIXTURE_MODULE_SLUG,
            // No production language claim. The language prompt contract
            // is a prerequisite for a later production change.
            recognized_languages: &[],
            language_family_hint: LanguageFamilyHint::SelfDetectsRejectsHint {
                reject_reason: "test fixture descriptor for pack-seam coverage; no language prompt is implemented",
            },
            dialect_capability: OpenAsrDialectCapability::NotAdvertised,
        },
        pack_contract: OpenAsrPackContract {
            audio_frontend_id: FIXTURE_AUDIO_FRONTEND_ID,
            runtime_tensor_contract_id: FIXTURE_RUNTIME_TENSOR_CONTRACT_ID,
            tokenizer_id: FIXTURE_TOKENIZER_ID,
            // Declared schema for the metadata keys the fixture importer
            // writes. The pack chain does not read hparams yet.
            hparam_schema: FIXTURE_HPARAM_SCHEMA,
            pack_import: OpenAsrPackImportSurface::ExternalTooling {
                relative_path: "tooling/omnilingual-llm/convert_omnilingual_llm_encoder.py",
            },
            runtime_validator: fixture_runtime_validator,
        },
        execution_contract: OpenAsrExecutionContract {
            executor_component_id: FIXTURE_EXECUTOR_COMPONENT_ID,
            runtime_factory: fixture_runtime_factory,
            execution_capability: GgmlExecutionCapability::DedicatedRuntimeExecutorV1,
            // Stub capability set (CPU only); unused by the pack chain.
            execution_capabilities: ExecutionCapabilities::new(true),
            phrase_bias: OpenAsrPhraseBiasStrategy::Unsupported,
            supports_translation_task: false,
            supports_source_language_hint: false,
            word_timestamps: OpenAsrWordTimestampStrategy::DecodeInvariant,
            streaming_partial_granularity: StreamingPartialGranularity::RevisableSnapshot,
            speaker_segmentation: SpeakerSegmentationSource::External,
            word_timestamp_source: WordTimestampSource::Native,
            longform_slice_shape: OpenAsrLongformSliceShape::SharedWindow,
            default_file_policy: None,
            // Long audio goes through the shared pipeline segmentation in
            // a later production change; the fixture declares the elastic
            // span now.
            invocation_span: OpenAsrInvocationSpan::Elastic,
            emits_punctuation: None,
        },
        topology_contract: OpenAsrTopologyContract {
            // Stub topology: the fixture runs the encoder only. The
            // decoder state topology is declared with the decoder in a
            // later production change.
            decoder_state_topology: OpenAsrDecoderStateTopology::None,
            decode_driver: OpenAsrDecodeDriverStrategy::Dedicated {
                decode_policy_id: FIXTURE_DECODE_POLICY_ID,
                reason: "test fixture only; language prompt and decoder are deferred to a later production change",
            },
            block_stack: OpenAsrBlockStackStrategy::ArchitectureGraph {
                reason: "fixture descriptor; the dedicated encoder graph makes no shared block-stack claim",
            },
        },
        optimization_contract: OpenAsrOptimizationContract {
            decoder_reuse: crate::arch::OpenAsrDecoderReuse::ProviderDefault,
            prefer_cpu_decoder_for_multichunk_metal: false,
            auto_gpu_policy: AutoGpuPolicy::AllBackends,
            encoder_attention_span: OpenAsrEncoderAttentionSpan::GlobalQuadratic {
                max_safe_chunk_seconds: DEFAULT_ENCODER_SAFE_CHUNK_SECONDS,
            },
        },
        quantization_contract: OpenAsrQuantizationContract {
            tensor_classification: FIXTURE_TENSOR_QUANTIZATION_CONTRACT,
        },
        conformance_contract: OpenAsrConformanceContract {
            profile_id: FIXTURE_PROFILE_ID,
            reference_dumper_source: None,
            skeleton_exemption: Some("test fixture descriptor; not a production architecture row"),
            skeleton_fixture: None,
        },
    };

/// Registry holding only the fixture descriptor, for `*_for_test` pack
/// entry points. Never use with production entry points.
pub(crate) fn omnilingual_llm_fixture_registry_for_test() -> OpenAsrArchitectureRegistry {
    static FIXTURE_DESCRIPTORS: &[OpenAsrArchitectureDescriptor] =
        &[OMNILINGUAL_LLM_FIXTURE_DESCRIPTOR];
    OpenAsrArchitectureRegistry::with_descriptors_for_test(FIXTURE_DESCRIPTORS)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::ggml_runtime::{GgufWriteTensor, GgufWriteTensorType};
    use crate::models::oasr_metadata::{
        OasrPackWriteError, OasrPackWriter, PackEnvelope, PackEnvelopeError,
    };
    use crate::models::pack_quant::PackQuant;
    use crate::models::pack_verifier::{
        PackCandidate, PackRoute, PackVerificationError, PackVerifier,
    };

    fn scalar_tensor(name: &str) -> GgufWriteTensor {
        GgufWriteTensor {
            name: name.to_string(),
            dims: vec![1],
            tensor_type: GgufWriteTensorType::F32,
            data: 0.0_f32.to_le_bytes().to_vec(),
        }
    }

    fn expected_route() -> PackRoute {
        PackRoute::Asr {
            model_family: FIXTURE_MODEL_FAMILY,
            model_architecture: FIXTURE_MODEL_ARCHITECTURE,
        }
    }

    #[test]
    fn fixture_pack_round_trips_through_envelope_writer_and_verifier() {
        let directory = tempfile::tempdir().expect("tempdir");
        let output = directory.path().join("omnilingual-fixture.oasr");
        let registry = omnilingual_llm_fixture_registry_for_test();

        let verified = OasrPackWriter::write_with_registry_for_test(
            &output,
            PackEnvelope::asr(FIXTURE_MODEL_ARCHITECTURE),
            BTreeMap::new(),
            &[scalar_tensor("fixture.weight")],
            registry,
        )
        .expect("fixture pack must seal, verify, and expose through the test seam");
        assert!(output.exists(), "verified fixture pack must be exposed");
        assert_eq!(verified.route(), &expected_route());

        let reverified = PackVerifier
            .verify_candidate_with_registry_for_test(PackCandidate::new(&output), registry)
            .expect("verifier test variant must accept the fixture pack");
        assert_eq!(reverified.route(), &expected_route());

        let error = PackVerifier
            .verify_candidate(PackCandidate::new(&output))
            .expect_err("production verifier must not know the fixture architecture");
        assert!(
            matches!(error, PackVerificationError::RuntimeContract { .. }),
            "expected RuntimeContract rejection, got {error:?}"
        );
    }

    #[test]
    fn unknown_architecture_is_rejected_by_the_same_chain() {
        let directory = tempfile::tempdir().expect("tempdir");
        let output = directory.path().join("unknown.oasr");

        // The real fixture architecture is unknown to the builtin registry.
        let error = OasrPackWriter::write_with_registry_for_test(
            &output,
            PackEnvelope::asr(FIXTURE_MODEL_ARCHITECTURE),
            BTreeMap::new(),
            &[scalar_tensor("fixture.weight")],
            OpenAsrArchitectureRegistry::with_builtins(),
        )
        .expect_err("builtin registry must reject the fixture architecture");
        assert!(
            matches!(
                error,
                OasrPackWriteError::Envelope(PackEnvelopeError::UnknownAsrArchitecture {
                    model_architecture: FIXTURE_MODEL_ARCHITECTURE
                })
            ),
            "expected UnknownAsrArchitecture, got {error:?}"
        );
        assert!(!output.exists(), "rejected pack must not be exposed");

        // A genuinely unknown architecture is rejected by the fixture
        // registry as well, which proves the registry parameter is honored.
        let error = OasrPackWriter::write_with_registry_for_test(
            &output,
            PackEnvelope::asr("omnilingual-llm-unknown-fixture"),
            BTreeMap::new(),
            &[scalar_tensor("fixture.weight")],
            omnilingual_llm_fixture_registry_for_test(),
        )
        .expect_err("fixture registry must reject an unknown architecture");
        assert!(
            matches!(
                error,
                OasrPackWriteError::Envelope(PackEnvelopeError::UnknownAsrArchitecture { .. })
            ),
            "expected UnknownAsrArchitecture, got {error:?}"
        );
        assert!(!output.exists(), "rejected pack must not be exposed");
    }

    #[test]
    fn fixture_descriptor_is_not_registered_and_makes_no_language_claim() {
        let builtins = OpenAsrArchitectureRegistry::with_builtins();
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

        let descriptor = OMNILINGUAL_LLM_FIXTURE_DESCRIPTOR;
        assert_eq!(descriptor.identity.model_family, FIXTURE_MODEL_FAMILY);
        assert_eq!(descriptor.identity.adapter_id, FIXTURE_ADAPTER_ID);
        assert_eq!(descriptor.identity.module_slug, FIXTURE_MODULE_SLUG);
        assert_eq!(
            descriptor.identity.catalog_family_id,
            FIXTURE_CATALOG_FAMILY_ID
        );
        assert_eq!(
            descriptor.conformance_contract.profile_id,
            FIXTURE_PROFILE_ID
        );
        assert!(
            descriptor.identity.recognized_languages.is_empty(),
            "the fixture must make no production language claim"
        );
    }

    #[test]
    fn fixture_quantization_contract_applies_the_q8_floor_to_the_projection() {
        let contract = OMNILINGUAL_LLM_FIXTURE_DESCRIPTOR
            .quantization_contract
            .tensor_classification;
        assert_eq!(contract.model_architecture(), FIXTURE_MODEL_ARCHITECTURE);

        let role = contract
            .tensor_role("enc.proj.weight")
            .expect("semantic contract resolves a role");
        assert_eq!(role, TensorRole::AcousticEncoderMatrix);
        assert!(role.requires_q8_floor());
        assert_eq!(
            contract.target_write_type("enc.proj.weight", &[1024, 4096], PackQuant::Q4_K),
            Some(GgufWriteTensorType::Q8_0),
            "projection under a Q4_K request must keep the Q8_0 floor"
        );

        // Conv kernels are rank 3, biases and norms are rank 1: the shared
        // policy returns no quantized type for every non-matrix tensor.
        assert_eq!(
            contract.target_write_type("enc.fe.0.conv.weight", &[2, 512, 64], PackQuant::Q4_K),
            None
        );
        assert_eq!(
            contract.target_write_type("enc.proj.bias", &[4096], PackQuant::Q4_K),
            None
        );
        assert_eq!(
            contract.target_write_type("enc.norm.weight", &[1024], PackQuant::Q4_K),
            None
        );
        assert_eq!(
            contract.tensor_role("enc.proj.bias"),
            Some(TensorRole::NonQuantizable)
        );
    }

    #[test]
    fn fixture_files_load_without_a_checkpoint() {
        use sha2::{Digest, Sha256};

        fn sha256_hex(bytes: &[u8]) -> String {
            Sha256::digest(bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        }

        fn npy_header(bytes: &[u8]) -> &str {
            assert_eq!(&bytes[0..6], b"\x93NUMPY", "npy magic");
            assert_eq!(bytes[6], 1, "npy format version 1");
            let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            std::str::from_utf8(&bytes[10..10 + header_len]).expect("npy header")
        }

        fn npy_dtype(bytes: &[u8]) -> &str {
            let header = npy_header(bytes);
            let start = header.find("'descr': '").expect("descr key") + "'descr': '".len();
            let end = header[start..].find('\'').expect("descr close") + start;
            &header[start..end]
        }

        fn npy_shape(bytes: &[u8]) -> Vec<u64> {
            let header = npy_header(bytes);
            let start = header.find("'shape': (").expect("shape key") + "'shape': (".len();
            let end = header[start..].find(')').expect("shape close") + start;
            header[start..end]
                .split(',')
                .filter_map(|part| part.trim().parse::<u64>().ok())
                .collect()
        }

        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/models/omnilingual_llm/testdata"
        );
        let waveform =
            std::fs::read(format!("{base}/synth_speechlike.wav")).expect("waveform fixture loads");
        assert_eq!(waveform.len(), 64044);
        assert_eq!(&waveform[0..4], b"RIFF");
        assert_eq!(
            sha256_hex(&waveform),
            "a8057c2f21d22891dc66422eb2d25f510d5a51ce4cae2fa70e14206367c7cf62",
            "waveform fixture hash must match testdata/README.md"
        );

        for (name, size, hash, dtype, shape) in [
            (
                "golden_encoder_out.npy",
                405632,
                "0276ca758568db48bff3d9355cf2f66705d8c682122478f47b74b0238e25d77f",
                "<f4",
                vec![1, 99, 1024],
            ),
            (
                "golden_embed_audio.npy",
                1622144,
                "f5dd8d94f3e926f48873678b95b701eacf2c0e0de38c6f4e0a895f601ee9c6e9",
                "<f4",
                vec![1, 99, 4096],
            ),
            (
                "golden_prompt_lid_marker.npy",
                16512,
                "1728205460ff1bfe1376eeca5bc54a0ef6a9e793551719bdf12ddd50d47f6cb1",
                "<f4",
                vec![4096],
            ),
            (
                "golden_prompt_lang_eng_Latn.npy",
                16512,
                "9a710a4a143e2768efbea09fa796d087ea2bad837ae9b94e7a6b4ba8a72e5e12",
                "<f4",
                vec![4096],
            ),
            (
                "golden_prompt_bos.npy",
                16512,
                "9fac702ff63549ebb7c1244d8e0a28e5b6f652908ac66eaa2349804c027d50a0",
                "<f4",
                vec![4096],
            ),
            (
                "golden_decoder_first_step_logits.npy",
                41280,
                "38c0af7106c1ee5b4a1e34aa27b9006e4667c8b232784113d8b089bcfd13d749",
                "<f4",
                vec![10288],
            ),
            (
                "golden_decoder_greedy_token_ids.npy",
                384,
                "2c934945c7a88913c820b9f456d647a6522867f199da113f2a6614ac3b8f3679",
                "<i4",
                vec![64],
            ),
        ] {
            let bytes = std::fs::read(format!("{base}/{name}")).expect("golden loads");
            assert_eq!(bytes.len(), size, "{name} size");
            assert_eq!(npy_dtype(&bytes), dtype, "{name} dtype");
            assert_eq!(
                sha256_hex(&bytes),
                hash,
                "{name} hash must match testdata/README.md"
            );
            assert_eq!(npy_shape(&bytes), shape, "{name} shape");
        }
    }
}
