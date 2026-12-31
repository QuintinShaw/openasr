use thiserror::Error;

use crate::arch::{OpenAsrArchitectureRegistry, OpenAsrPreparedRuntimeStrategy};
use crate::ggml_runtime::GgmlCpuGraphBackend;

use super::cohere::{
    CoherePreparedRuntime, CoherePreparedRuntimeError, build_cohere_prepared_runtime,
};
use super::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use super::qwen::{
    Qwen3AsrPreparedRuntime, Qwen3AsrPreparedRuntimeError, build_qwen_prepared_runtime,
};
use super::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::ggml_runtime::GgufRuntimeSourcePreflight;

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub(crate) enum BuiltinPreparedRuntime {
    CohereTranscribe(CoherePreparedRuntime),
    Qwen3Asr(Qwen3AsrPreparedRuntime),
}

impl SystemMemoryMaterialization for BuiltinPreparedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        match self {
            Self::CohereTranscribe(runtime) => runtime.retained_system_memory_bytes(),
            Self::Qwen3Asr(runtime) => runtime.retained_system_memory_bytes(),
        }
    }
}

impl HostNeutralPreparedRuntime for BuiltinPreparedRuntime {
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        pack_content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let strategy = OpenAsrArchitectureRegistry::with_builtins()
            .find_by_model_architecture(context.model_architecture)
            .map(|descriptor| descriptor.execution_contract.prepared_runtime)
            .ok_or_else(|| {
                SystemMemoryOwnerError::capacity_failure(
                    "prepared_runtime_quote",
                    format!(
                        "unknown builtin prepared runtime architecture '{}'",
                        context.model_architecture
                    ),
                )
            })?;
        match strategy {
            OpenAsrPreparedRuntimeStrategy::SharedCohereTranscribeV1 => {
                CoherePreparedRuntime::system_memory_quote(context, pack_content_id)
            }
            OpenAsrPreparedRuntimeStrategy::SharedQwen3AsrV1 => {
                Qwen3AsrPreparedRuntime::system_memory_quote(context, pack_content_id)
            }
            OpenAsrPreparedRuntimeStrategy::FamilyOwned => {
                Err(SystemMemoryOwnerError::capacity_failure(
                    "prepared_runtime_quote",
                    format!(
                        "architecture '{}' owns its prepared runtime and cannot enter the shared composer cache",
                        context.model_architecture
                    ),
                ))
            }
        }
    }
}

impl BuiltinPreparedRuntime {
    pub(crate) fn into_qwen3_asr(self) -> Option<Qwen3AsrPreparedRuntime> {
        match self {
            Self::Qwen3Asr(runtime) => Some(runtime),
            _ => None,
        }
    }
}

#[derive(Debug, Error)]
pub(crate) enum BuiltinPreparedRuntimeRegistryError {
    #[error("unknown builtin prepared runtime architecture '{model_architecture}'")]
    UnknownArchitecture { model_architecture: String },
    #[error(
        "architecture '{model_architecture}' owns its prepared runtime and cannot enter the shared composer registry"
    )]
    FamilyOwnedArchitecture { model_architecture: String },
    #[error("builtin cohere prepared runtime build failed: {source}")]
    CohereTranscribeBuild {
        #[source]
        source: CoherePreparedRuntimeError,
    },
    #[error("builtin qwen prepared runtime build failed: {source}")]
    Qwen3AsrBuild {
        #[source]
        source: Qwen3AsrPreparedRuntimeError,
    },
}

/// The resolved-input identity a builtin prepared-runtime lookup is keyed
/// and built from: which architecture, which already-preflighted runtime
/// source, and which backend this request resolved to. Grouped into one
/// value (rather than three parallel arguments) because they always travel
/// together from the executor's `request` down through the cache lookup to
/// the actual build call.
#[derive(Clone, Copy)]
pub(crate) struct PreparedRuntimeLookup<'a> {
    pub(crate) model_architecture: &'a str,
    pub(crate) preflight: &'a GgufRuntimeSourcePreflight,
    pub(crate) backend: GgmlCpuGraphBackend,
}

pub(crate) fn build_builtin_prepared_runtime(
    lookup: PreparedRuntimeLookup<'_>,
) -> Result<BuiltinPreparedRuntime, BuiltinPreparedRuntimeRegistryError> {
    let strategy = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(lookup.model_architecture)
        .map(|descriptor| descriptor.execution_contract.prepared_runtime)
        .ok_or_else(
            || BuiltinPreparedRuntimeRegistryError::UnknownArchitecture {
                model_architecture: lookup.model_architecture.to_string(),
            },
        )?;
    match strategy {
        OpenAsrPreparedRuntimeStrategy::SharedCohereTranscribeV1 => {
            build_cohere_prepared_runtime(lookup.preflight, lookup.backend)
                .map(BuiltinPreparedRuntime::CohereTranscribe)
                .map_err(
                    |source| BuiltinPreparedRuntimeRegistryError::CohereTranscribeBuild { source },
                )
        }
        OpenAsrPreparedRuntimeStrategy::SharedQwen3AsrV1 => {
            build_qwen_prepared_runtime(lookup.preflight, lookup.backend)
                .map(BuiltinPreparedRuntime::Qwen3Asr)
                .map_err(|source| BuiltinPreparedRuntimeRegistryError::Qwen3AsrBuild { source })
        }
        OpenAsrPreparedRuntimeStrategy::FamilyOwned => Err(
            BuiltinPreparedRuntimeRegistryError::FamilyOwnedArchitecture {
                model_architecture: lookup.model_architecture.to_string(),
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use tempfile::{NamedTempFile, TempPath};

    use super::*;
    use crate::ggml_runtime::GgufRuntimeSourcePreflight;
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

    #[test]
    fn quote_dispatch_uses_architecture_identity_not_raw_gguf_alias() {
        for (registry_architecture, gguf_alias) in [
            (
                crate::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID,
                crate::arch::hparams::COHERE_TRANSCRIBE_ARCHITECTURE_VALUE,
            ),
            (
                crate::QWEN3_ASR_GGML_ARCHITECTURE_ID,
                crate::arch::hparams::QWEN3_ARCHITECTURE_VALUE,
            ),
        ] {
            assert_ne!(registry_architecture, gguf_alias);
            let mut values = BTreeMap::new();
            values.insert(
                "general.architecture".to_string(),
                crate::ggml_runtime::GgufMetadataValue::String(gguf_alias.to_string()),
            );
            let metadata = crate::GgufMetadata::from_values_for_test(values);
            let tensor_index = crate::GgufTensorIndex::empty_for_test("alias.gguf".into());
            let result = BuiltinPreparedRuntime::system_memory_quote(
                PreparedRuntimeQuoteContext {
                    model_architecture: registry_architecture,
                    metadata: &metadata,
                    tensor_index: &tensor_index,
                    backend: GgmlCpuGraphBackend::Cpu,
                },
                "alias-regression",
            );
            if let Err(error) = result {
                assert!(
                    !error.to_string().contains("unknown builtin"),
                    "architecture identity must dispatch before the family validates its raw GGUF alias: {error}"
                );
            }
        }
    }

    fn write_cohere_preflight() -> (TempPath, GgufRuntimeSourcePreflight) {
        let file = NamedTempFile::new().expect("temp file");
        let persisted = file.into_temp_path();
        let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-runtime-fixture");
        write_tiny_gguf_runtime_source(&persisted, &spec).expect("write fixture");

        let runtime_source =
            crate::validate_ggml_runtime_source_path(&persisted).expect("runtime source path");
        let metadata =
            crate::read_gguf_metadata_from_runtime_source(&runtime_source).expect("metadata");
        let tensor_index = crate::read_gguf_tensor_index_from_runtime_source(&runtime_source)
            .expect("tensor index");
        (
            persisted,
            GgufRuntimeSourcePreflight {
                runtime_source,
                metadata: Arc::new(metadata),
                tensor_index: Arc::new(tensor_index),
            },
        )
    }

    #[test]
    fn fails_closed_on_unknown_architecture() {
        let (_runtime_path, preflight) = write_cohere_preflight();

        let error = build_builtin_prepared_runtime(PreparedRuntimeLookup {
            model_architecture: "unknown-arch",
            preflight: &preflight,
            backend: GgmlCpuGraphBackend::Cpu,
        })
        .expect_err("unknown builtin arch must fail closed");
        assert!(matches!(
            error,
            BuiltinPreparedRuntimeRegistryError::UnknownArchitecture { model_architecture }
            if model_architecture == "unknown-arch"
        ));
    }

    #[test]
    fn shared_prepared_runtime_rejects_family_owned_builds_and_quotes() {
        let preflight = crate::models::runtime_preflight::leaked_tiny_runtime_source_preflight();
        let mut family_owned = OpenAsrArchitectureRegistry::with_builtins()
            .descriptors()
            .iter()
            .filter(|descriptor| {
                descriptor.execution_contract.prepared_runtime
                    == OpenAsrPreparedRuntimeStrategy::FamilyOwned
            })
            .peekable();
        assert!(family_owned.peek().is_some());
        for descriptor in family_owned {
            let architecture = descriptor.identity.model_architecture;
            let backend = GgmlCpuGraphBackend::Cpu;
            let error = build_builtin_prepared_runtime(PreparedRuntimeLookup {
                model_architecture: architecture,
                preflight: &preflight,
                backend,
            })
            .expect_err("family-owned runtime must not enter the shared registry");
            assert!(matches!(
                error,
                BuiltinPreparedRuntimeRegistryError::FamilyOwnedArchitecture { model_architecture }
                if model_architecture == architecture
            ));

            let error = BuiltinPreparedRuntime::system_memory_quote(
                PreparedRuntimeQuoteContext {
                    model_architecture: architecture,
                    metadata: preflight.metadata(),
                    tensor_index: preflight.tensor_index(),
                    backend,
                },
                "family-owned-runtime",
            )
            .expect_err("family-owned runtime cannot be quoted by the shared registry");
            assert!(
                error.to_string().contains("owns its prepared runtime"),
                "{error}"
            );
        }
    }
}
