//! Native-family integration wiring checks.
//!
//! **Runtime (ships in release binaries):** purely in-memory validation against
//! the architecture inventory, embedded decode-policy strategies, and the
//! force-linked pack-import symbol table. No repository checkout, no
//! `CARGO_MANIFEST_DIR` path walks, no docs/tooling/catalog disk I/O.
//!
//! **Tests only:** additional fail-closed checks that *do* read the source
//! tree for external tooling paths and reference dumpers. Artifact qualification
//! belongs to the publishing tools and catalog CI, not the runtime registry.

use std::collections::BTreeSet;

use thiserror::Error;

use crate::arch::{
    OpenAsrArchitectureDescriptor, OpenAsrArchitectureRegistry, OpenAsrDecodeDriverStrategy,
    OpenAsrPackImportSurface,
};
use crate::models::decode_policy_component_registry::{
    BuiltinDecodePolicyExecutionKind, resolve_builtin_decode_policy,
};
use crate::models::pack_import_surface::linked_core_pack_import_symbols;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum FamilyIntegrationAuditError {
    #[error("native family '{model_family}' has empty catalog_family_id")]
    EmptyCatalogFamilyId { model_family: String },
    #[error("native family '{model_family}' has empty runtime_tensor_contract_id")]
    EmptyRuntimeTensorContractId { model_family: String },
    #[error(
        "native family '{model_family}' embeds shared decode policy '{decode_policy_id}' as {expected:?} but the component executes as {actual:?}"
    )]
    SharedDecodeKindMismatch {
        model_family: String,
        decode_policy_id: String,
        expected: BuiltinDecodePolicyExecutionKind,
        actual: BuiltinDecodePolicyExecutionKind,
    },
    #[error(
        "native family '{model_family}' declares Dedicated decode but policy '{decode_policy_id}' is still registered on the shared driver"
    )]
    DedicatedDecodeStillShared {
        model_family: String,
        decode_policy_id: String,
    },
    #[error(
        "native family '{model_family}' CTC shared decode policy '{decode_policy_id}' is missing ctc_blank_token_id"
    )]
    CtcBlankMissing {
        model_family: String,
        decode_policy_id: String,
    },
    #[error(
        "native family '{model_family}' core pack-import symbol '{symbol}' is not force-linked"
    )]
    PackImportSymbolUnlinked {
        model_family: String,
        symbol: String,
    },
    #[error("native family '{model_family}' external pack-import tooling path is empty")]
    PackImportToolingPathEmpty { model_family: String },
    #[cfg(test)]
    #[error(
        "native family '{model_family}' external pack-import tooling '{relative_path}' is missing"
    )]
    PackImportToolingMissing {
        model_family: String,
        relative_path: String,
    },
    #[error("native family '{model_family}' reference dumper path is empty")]
    ReferenceDumperPathEmpty { model_family: String },
    #[cfg(test)]
    #[error("native family '{model_family}' reference dumper '{relative_path}' is missing")]
    ReferenceDumperMissing {
        model_family: String,
        relative_path: String,
    },
}

/// In-memory runtime wiring gate. Safe to call from release binaries: never
/// touches the source tree or any path derived from `CARGO_MANIFEST_DIR`.
pub(crate) fn validate_builtin_runtime_family_wiring() -> Result<(), FamilyIntegrationAuditError> {
    let linked = linked_core_pack_import_symbols();
    validate_runtime_family_wiring(
        OpenAsrArchitectureRegistry::with_builtins().descriptors(),
        &linked,
    )
}

pub(crate) fn validate_runtime_family_wiring(
    architectures: &[OpenAsrArchitectureDescriptor],
    linked_pack_symbols: &BTreeSet<&'static str>,
) -> Result<(), FamilyIntegrationAuditError> {
    for descriptor in architectures {
        if descriptor.identity.catalog_family_id.is_empty() {
            return Err(FamilyIntegrationAuditError::EmptyCatalogFamilyId {
                model_family: descriptor.identity.model_family.to_string(),
            });
        }

        // The inventory names the family tensor contract and carries its
        // validator. Reject an empty ID even when the decode policy resolves.
        if descriptor
            .pack_contract
            .runtime_tensor_contract_id
            .is_empty()
        {
            return Err(FamilyIntegrationAuditError::EmptyRuntimeTensorContractId {
                model_family: descriptor.identity.model_family.to_string(),
            });
        }

        match descriptor.topology_contract.decode_driver {
            OpenAsrDecodeDriverStrategy::SharedSeq2SeqGreedy { policy } => {
                if policy.execution_kind != BuiltinDecodePolicyExecutionKind::Seq2SeqGreedyV0 {
                    return Err(FamilyIntegrationAuditError::SharedDecodeKindMismatch {
                        model_family: descriptor.identity.model_family.to_string(),
                        decode_policy_id: policy.decode_policy_id.to_string(),
                        expected: BuiltinDecodePolicyExecutionKind::Seq2SeqGreedyV0,
                        actual: policy.execution_kind,
                    });
                }
            }
            OpenAsrDecodeDriverStrategy::SharedCtcGreedy { policy } => {
                if policy.execution_kind != BuiltinDecodePolicyExecutionKind::CtcGreedyV0 {
                    return Err(FamilyIntegrationAuditError::SharedDecodeKindMismatch {
                        model_family: descriptor.identity.model_family.to_string(),
                        decode_policy_id: policy.decode_policy_id.to_string(),
                        expected: BuiltinDecodePolicyExecutionKind::CtcGreedyV0,
                        actual: policy.execution_kind,
                    });
                }
                if policy.ctc_blank_token_id.is_none() {
                    return Err(FamilyIntegrationAuditError::CtcBlankMissing {
                        model_family: descriptor.identity.model_family.to_string(),
                        decode_policy_id: policy.decode_policy_id.to_string(),
                    });
                }
            }
            OpenAsrDecodeDriverStrategy::Dedicated {
                decode_policy_id, ..
            } => {
                if resolve_builtin_decode_policy(decode_policy_id).is_ok() {
                    return Err(FamilyIntegrationAuditError::DedicatedDecodeStillShared {
                        model_family: descriptor.identity.model_family.to_string(),
                        decode_policy_id: decode_policy_id.to_string(),
                    });
                }
            }
        }

        match descriptor.pack_contract.pack_import {
            OpenAsrPackImportSurface::CoreConvert { symbol, .. } => {
                if !linked_pack_symbols.contains(symbol) {
                    return Err(FamilyIntegrationAuditError::PackImportSymbolUnlinked {
                        model_family: descriptor.identity.model_family.to_string(),
                        symbol: symbol.to_string(),
                    });
                }
            }
            OpenAsrPackImportSurface::ExternalTooling { relative_path } => {
                if relative_path.is_empty() {
                    return Err(FamilyIntegrationAuditError::PackImportToolingPathEmpty {
                        model_family: descriptor.identity.model_family.to_string(),
                    });
                }
            }
        }

        if let Some(source) = descriptor.conformance_contract.reference_dumper_source
            && source.is_empty()
        {
            return Err(FamilyIntegrationAuditError::ReferenceDumperPathEmpty {
                model_family: descriptor.identity.model_family.to_string(),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
pub(crate) mod source_tree_audit {
    use super::*;
    use std::path::{Path, PathBuf};

    fn repository_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("repository root (test-only)")
    }

    /// Runtime wiring plus source-tree tooling checks.
    pub(crate) fn audit_builtin_native_family_integrations()
    -> Result<(), FamilyIntegrationAuditError> {
        validate_builtin_runtime_family_wiring()?;

        let repo_root = repository_root();
        for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
            match descriptor.pack_contract.pack_import {
                OpenAsrPackImportSurface::CoreConvert { .. } => {}
                OpenAsrPackImportSurface::ExternalTooling { relative_path } => {
                    if !repo_root.join(relative_path).is_file() {
                        return Err(FamilyIntegrationAuditError::PackImportToolingMissing {
                            model_family: descriptor.identity.model_family.to_string(),
                            relative_path: relative_path.to_string(),
                        });
                    }
                }
            }

            if let Some(source) = descriptor.conformance_contract.reference_dumper_source
                && !repo_root.join(source).is_file()
            {
                return Err(FamilyIntegrationAuditError::ReferenceDumperMissing {
                    model_family: descriptor.identity.model_family.to_string(),
                    relative_path: source.to_string(),
                });
            }
        }
        Ok(())
    }

    #[test]
    fn builtin_native_family_integrations_pass() {
        audit_builtin_native_family_integrations().expect("builtins must be fully wired");
    }

    #[test]
    fn runtime_wiring_validation_does_not_require_repository_checkout() {
        // Release path: no Path/repo_root argument and no disk reads of docs/,
        // tooling/, or model-registry/. This call must succeed from any cwd.
        validate_builtin_runtime_family_wiring()
            .expect("in-memory runtime wiring must not depend on a source checkout");
    }

    #[test]
    fn half_wired_empty_runtime_tensor_contract_id_fails() {
        let mut descriptor = base_descriptor();
        descriptor.identity.model_family = "synthetic-half-wired";
        descriptor.identity.catalog_family_id = "synthetic-half-wired";
        descriptor.pack_contract.runtime_tensor_contract_id = "";

        let error =
            validate_runtime_family_wiring(&[descriptor], &linked_core_pack_import_symbols())
                .expect_err("empty runtime_tensor_contract_id must fail closed");
        assert!(matches!(
            error,
            FamilyIntegrationAuditError::EmptyRuntimeTensorContractId { .. }
        ));
    }

    #[test]
    fn half_wired_core_pack_import_symbol_fails() {
        let mut descriptor = base_descriptor();
        descriptor.identity.model_family = "synthetic-half-wired";
        descriptor.identity.catalog_family_id = "whisper";
        descriptor.topology_contract.decode_driver =
            OpenAsrDecodeDriverStrategy::SharedSeq2SeqGreedy {
                policy:
                    crate::models::decode_policy_component_registry::WHISPER_DECODE_POLICY_COMPONENT,
            };
        descriptor.pack_contract.pack_import = OpenAsrPackImportSurface::CoreConvert {
            symbol: "convert_local_does_not_exist",
            force_link: || {},
        };

        let error =
            validate_runtime_family_wiring(&[descriptor], &linked_core_pack_import_symbols())
                .expect_err("unlinked pack-import symbol must fail closed");
        assert!(matches!(
            error,
            FamilyIntegrationAuditError::PackImportSymbolUnlinked { .. }
        ));
    }

    #[test]
    fn dedicated_decode_still_on_shared_registry_fails() {
        let mut descriptor = base_descriptor();
        descriptor.identity.model_family = "synthetic-dedicated";
        descriptor.identity.catalog_family_id = "whisper";
        descriptor.topology_contract.decode_driver = OpenAsrDecodeDriverStrategy::Dedicated {
            decode_policy_id: crate::WHISPER_DECODE_POLICY_ID,
            reason: "synthetic dedicated topology for audit coverage",
        };
        descriptor.pack_contract.pack_import = OpenAsrPackImportSurface::CoreConvert {
            symbol: "convert_local_whisper_hf_source_to_runtime_pack",
            force_link: || {},
        };

        let error =
            validate_runtime_family_wiring(&[descriptor], &linked_core_pack_import_symbols())
                .expect_err("Dedicated families must not remain on the shared decode registry");
        assert!(matches!(
            error,
            FamilyIntegrationAuditError::DedicatedDecodeStillShared { .. }
        ));
    }

    #[test]
    fn registry_rejects_an_empty_resident_footprint() {
        use crate::arch::runtime_footprint::{
            ResidentFootprintFacet, ResidentFootprintValidationError,
        };
        let mut descriptor = base_descriptor();
        descriptor.resident_footprint = ResidentFootprintFacet::new(&[]);
        let descriptors = Box::leak(Box::new([descriptor]));
        assert!(matches!(
            OpenAsrArchitectureRegistry::with_descriptors_for_test(descriptors)
                .validate_references(),
            Err(
                crate::arch::OpenAsrArchitectureRegistryError::ResidentFootprintInvalid {
                    reason: ResidentFootprintValidationError::EmptyComponents,
                    ..
                }
            )
        ));
    }

    #[test]
    fn every_registered_family_routes_through_the_real_dispatch() {
        use crate::models::builtin_execution_dispatch::build_builtin_ggml_execution_dispatch;
        use crate::models::executor_component_registry::BuiltinStatefulExecutorScope;
        use crate::models::ggml_asr_executor::{GgmlAsrDecoderState, GgmlAsrPreparedAudioView};
        use crate::{
            GgmlAsrBackendPreference, GgmlAsrExecutionError, GgmlAsrExecutionOptions,
            GgmlAsrExecutionViewRequest, RequestExecutionContext, TranscriptionControl,
        };
        use std::sync::Arc;

        let scope = BuiltinStatefulExecutorScope::new().expect("build real executor scope");
        let dispatch = build_builtin_ggml_execution_dispatch(&scope).expect("build real dispatch");
        let registry = OpenAsrArchitectureRegistry::with_builtins();
        assert!(!registry.descriptors().is_empty());
        for descriptor in registry.descriptors() {
            let architecture = descriptor.identity.model_architecture;
            let control = Arc::new(TranscriptionControl::new());
            control.request_cancel();
            let mut request = GgmlAsrExecutionViewRequest {
                execution_services:
                    crate::models::native_execution_services::test_native_execution_services(),
                decoder_state: GgmlAsrDecoderState::NoPersistentState,
                verified_pack:
                    crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                        crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight(),
                        architecture,
                    ),
                selected_family: descriptor.ggml_family_adapter_descriptor(),
                prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(vec![0.0, 0.1]),
                request_options: GgmlAsrExecutionOptions::default(),
                backend_preference: GgmlAsrBackendPreference::CpuOnly,
                resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                    (GgmlAsrBackendPreference::CpuOnly).request_backend_override(),
                    descriptor.optimization_contract.auto_gpu_policy,
                ),
                execution_context: Arc::new(RequestExecutionContext::new(None, control)),
            };
            let error = dispatch
                .execute_view(&request)
                .expect_err("pre-canceled request must stop");
            assert!(
                matches!(error, GgmlAsrExecutionError::ExecutorFailed { executor_id, adapter_id, .. }
                if executor_id == descriptor.execution_contract.executor_component_id
                    && adapter_id == descriptor.identity.adapter_id),
                "{architecture}: wrong dispatch or cancellation: {error:?}"
            );
            request.execution_context = Arc::new(RequestExecutionContext::new(
                None,
                Arc::new(TranscriptionControl::new()),
            ));
            let result = dispatch.execute_view(&request);
            assert!(
                !matches!(
                    result,
                    Err(GgmlAsrExecutionError::ExecutorUnavailable { .. }
                        | GgmlAsrExecutionError::VerifiedPackRouteMismatch { .. })
                ),
                "{architecture}: actual dispatch did not reach its selected executor: {result:?}"
            );
        }
    }

    #[test]
    fn streaming_granularity_type_is_shared_with_dispatch() {
        use crate::arch::{
            OpenAsrArchitectureDescriptor, OpenAsrDecodeDriverStrategy, OpenAsrExecutionContract,
            OpenAsrIdentityContract, OpenAsrOptimizationContract, OpenAsrPackContract,
            OpenAsrPackImportSurface, OpenAsrTopologyContract, StreamingPartialGranularity,
        };
        use crate::ggml_runtime::AutoGpuPolicy;
        use crate::models::ggml_family_adapter::LanguageFamilyHint;

        let value = StreamingPartialGranularity::FrameSyncAppend;
        let _dispatch_ty: crate::StreamingPartialGranularity = value;
        let base = base_descriptor();
        let _ = OpenAsrArchitectureDescriptor {
            identity: OpenAsrIdentityContract {
                language_family_hint: LanguageFamilyHint::FixedMonolingual { language: "en" },
                ..base.identity
            },
            pack_contract: OpenAsrPackContract {
                pack_import: OpenAsrPackImportSurface::ExternalTooling {
                    relative_path: "tooling/mimo-asr/convert_mimo_asr.py",
                },
                ..base.pack_contract
            },
            execution_contract: OpenAsrExecutionContract {
                phrase_bias: crate::arch::OpenAsrPhraseBiasStrategy::Unsupported,
                streaming_partial_granularity: value,
                ..base.execution_contract
            },
            topology_contract: OpenAsrTopologyContract {
                decode_driver: OpenAsrDecodeDriverStrategy::Dedicated {
                    decode_policy_id: "synthetic.dedicated.v0",
                    reason: "synthetic dedicated topology for audit coverage",
                },
                ..base.topology_contract
            },
            optimization_contract: OpenAsrOptimizationContract {
                auto_gpu_policy: AutoGpuPolicy::AllBackends,
                encoder_attention_span: crate::arch::OpenAsrEncoderAttentionSpan::FixedWindow,
                ..base.optimization_contract
            },
            quantization_contract: base.quantization_contract,
            resident_footprint: base.resident_footprint,
            conformance_contract: base.conformance_contract,
        };
    }

    /// A brand-new family needs only a descriptor + tensor contract to (a)
    /// pass the startup wiring gate and (b) run a request end to end
    /// through the shared dispatch, with an
    /// executor that writes zero cancel-checkpoint or backend-resolution
    /// code of its own. This is the executable proof that "new family = data
    /// (descriptor) + a thin executor", not "new family = re-derive every
    /// piece of shared plumbing".
    #[test]
    fn minimal_fake_family_passes_wiring_and_runs_through_dispatch_with_no_extra_code() {
        use crate::models::ggml_asr_executor::{
            GgmlAsrBackendPreference, GgmlAsrExecutionDispatch, GgmlAsrExecutionError,
            GgmlAsrExecutionOptions, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
            GgmlAsrExecutor, GgmlAsrPreparedAudioView,
        };
        use std::sync::Arc;

        const FAKE_ADAPTER_ID: &str = "ggml-family-synthetic-fake-family-v1";

        let mut descriptor = base_descriptor();
        descriptor.identity.model_family = "synthetic-fake-family";
        descriptor.identity.model_architecture = "synthetic-fake-family-arch-v1";
        descriptor.identity.adapter_id = FAKE_ADAPTER_ID;
        descriptor.identity.catalog_family_id = "synthetic-fake-family";
        descriptor.pack_contract.runtime_tensor_contract_id =
            "synthetic-fake-family.runtime-tensors.v1";
        // Reuses whisper's already-registered shared decode policy and
        // pack-import symbol rather than declaring new ones: the point of
        // this test is the backend/cancel plumbing a family no longer has to
        // write, not authoring a full new decode policy.
        descriptor.topology_contract.decode_driver =
            OpenAsrDecodeDriverStrategy::SharedSeq2SeqGreedy {
                policy:
                    crate::models::decode_policy_component_registry::WHISPER_DECODE_POLICY_COMPONENT,
            };
        descriptor.pack_contract.pack_import = OpenAsrPackImportSurface::CoreConvert {
            symbol: "convert_local_whisper_hf_source_to_runtime_pack",
            force_link: || {},
        };

        // (a) Startup wiring gate: descriptor + tensor contract alone pass.
        validate_runtime_family_wiring(&[descriptor], &linked_core_pack_import_symbols()).expect(
            "a descriptor declaring only its tensor contract + shared decode policy must pass",
        );

        // (b) Dispatch: a minimal executor with NO cancel-checkpoint and NO
        // backend-resolution code of its own -- it only reads the value the
        // shared dispatch already resolved, proving that channel needs no
        // per-family opt-in.
        struct MinimalFakeExecutor;
        impl GgmlAsrExecutor for MinimalFakeExecutor {
            fn executor_id(&self) -> &'static str {
                "synthetic-fake-family-executor-v1"
            }

            fn supports_phrase_bias(&self) -> bool {
                false
            }

            fn decoder_state_contract(
                &self,
                _selected_family: &crate::GgmlFamilyAdapterDescriptor,
            ) -> Result<
                crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract,
                GgmlAsrExecutionError,
            > {
                Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
            }

            fn execute(
                &self,
                _request: &crate::GgmlAsrExecutionRequest,
            ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
                // Proves the resolved-input channel is populated without
                // this executor ever calling a backend resolver itself: it
                // reads the request's own required field, filled in by
                // whoever built the request.
                let _backend = _request.resolved_runtime.backend();
                Ok(GgmlAsrExecutionResult {
                    transcription: crate::Transcription {
                        truncated_decodes: Vec::new(),
                        unnamed_speakers: Vec::new(),
                        text: "ok".to_string(),
                        segments: Vec::new(),
                        longform: None,
                        language: None,
                        ..Default::default()
                    },
                    carry_context: None,
                    decode_truncation: None,
                })
            }
        }

        let dispatch = GgmlAsrExecutionDispatch::default()
            .with_executor_for_adapter(FAKE_ADAPTER_ID, Arc::new(MinimalFakeExecutor));
        let verified_pack = crate::models::pack_verifier::VerifiedPack::from_unverified_preflight_and_route_for_test(
            crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight(),
            "synthetic-fake-family",
            "synthetic-fake-family-arch-v1",
        );
        let request = GgmlAsrExecutionViewRequest {
            execution_services:
                crate::models::native_execution_services::test_native_execution_services(),
            decoder_state: crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
            verified_pack,
            selected_family: descriptor.ggml_family_adapter_descriptor(),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(vec![0.0, 0.1]),
            request_options: GgmlAsrExecutionOptions::default(),
            backend_preference: GgmlAsrBackendPreference::Auto,
            resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                (GgmlAsrBackendPreference::Auto).request_backend_override(),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            ),
            execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                "test fixture",
            )),
        };
        let result = dispatch
            .execute_view(&request)
            .expect("minimal executor must run end to end through the shared dispatch");
        assert_eq!(result.transcription.text, "ok");
    }

    fn base_descriptor() -> OpenAsrArchitectureDescriptor {
        OpenAsrArchitectureRegistry::with_builtins()
            .find_by_model_architecture(crate::WHISPER_GGML_ARCHITECTURE_ID)
            .expect("whisper")
    }
}
