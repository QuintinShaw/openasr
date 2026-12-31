use std::sync::OnceLock;

use super::executor::{GraniteSpeechGgmlExecutorError, capacity_error, tokenizer_error};
use super::tokenizer::GraniteSpeechTokenizer;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgufRuntimeSourcePreflight;
use crate::models::native_execution_services::session::{
    LoadedModel, acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};

// The admitted proof, its mmap residency lease, and immutable BPE tables
// outlive individual graph owners, without retaining any backend handles.
pub(super) struct Model {
    _residency: Option<PackWeightResidencyHandle>,
    pub(super) tokenizer: GraniteSpeechTokenizer,
    pub(super) default_prompt_tokens: OnceLock<usize>,
}

impl HostNeutralPreparedRuntime for LoadedModel<Model> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity =
            |reason| SystemMemoryOwnerError::capacity_failure("granite-speech-model", reason);
        let binding_bytes = LoadedModel::<PackWeightResidencyHandle>::binding_bytes(
            context.metadata,
            context.tensor_index,
            content_id,
        )
        .map_err(capacity)?;
        let tokenizer_bytes =
            GraniteSpeechTokenizer::quoted_index_bytes(context.metadata).map_err(capacity)?;
        let bytes = model_bytes(binding_bytes, tokenizer_bytes).map_err(capacity)?;
        SystemMemoryAllocationQuote::new(format!("granite-speech-model:{content_id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for LoadedModel<Model> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.preflight;
        model_bytes(
            Self::binding_bytes(
                p.metadata(),
                p.tensor_index(),
                p.runtime_source().content_id(),
            )?,
            self.tokenizer.retained_system_memory_bytes()?,
        )
    }
}

fn model_bytes(binding: u64, tokenizer: u64) -> Result<u64, String> {
    binding
        .checked_add(tokenizer)
        .ok_or_else(|| "granite-speech model byte count overflowed".to_string())
}

impl Model {
    pub(super) fn load(
        preflight: &GgufRuntimeSourcePreflight,
    ) -> Result<Self, GraniteSpeechGgmlExecutorError> {
        let source = preflight.runtime_source();
        let _residency = is_sealed_store_source(source)
            .then(|| acquire_sealed_pack_weight_residency(source, "granite-speech-model"))
            .transpose()
            .map_err(capacity_error)?;
        let tokenizer =
            GraniteSpeechTokenizer::from_preflight(&preflight.metadata).map_err(tokenizer_error)?;
        Ok(Self {
            _residency,
            tokenizer,
            default_prompt_tokens: OnceLock::new(),
        })
    }
}

#[cfg(test)]
#[test]
fn model_quote_charges_preflight_binding_and_materialized_tokenizer() {
    use crate::GgufMetadataValue as Value;
    use crate::ggml_runtime::GgufTensorIndexSnapshot;

    let metadata = crate::GgufMetadata::from_values_for_test(
        [
            ("tokenizer.ggml.model", Value::String("gpt2".into())),
            (
                "tokenizer.ggml.tokens",
                Value::StringArray(vec!["a".into(), "b".into()]),
            ),
            (
                "tokenizer.ggml.merges",
                Value::StringArray(vec!["a b".into()]),
            ),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect(),
    );
    let index = crate::GgufTensorIndex::from_snapshot(GgufTensorIndexSnapshot {
        path: "granite-test.oasr".into(),
        data_section_offset_bytes: 0,
        tensors: Vec::new(),
    })
    .unwrap();
    let id = "sha256:granite-memory-fixture";
    let context = PreparedRuntimeQuoteContext {
        model_architecture: crate::arch::GRANITE_SPEECH_GGML_ARCHITECTURE_ID,
        metadata: &metadata,
        tensor_index: &index,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
    };
    let quote = LoadedModel::<Model>::system_memory_quote(context, id).unwrap();
    let binding =
        LoadedModel::<PackWeightResidencyHandle>::binding_bytes(&metadata, &index, id).unwrap();
    let tokenizer = GraniteSpeechTokenizer::from_preflight(&std::sync::Arc::new(metadata)).unwrap();
    assert_eq!(
        quote.retained_bytes,
        binding + tokenizer.retained_system_memory_bytes().unwrap()
    );
    assert_eq!(quote.peak_bytes, quote.retained_bytes);
    assert_eq!(tokenizer.decode_text_token_ids(&[1, 0]).unwrap(), "ba");
    assert!(tokenizer.decode_text_token_ids(&[2]).is_err());
}

#[cfg(all(test, unix))]
#[test]
fn replacing_the_display_path_does_not_seal_the_held_generation() {
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let loose = dir.path().join("external.oasr");
    fs::write(&loose, b"GGUFsame bytes").unwrap();
    crate::content_store::seal_object(&loose).unwrap();
    let held = crate::validate_ggml_runtime_source_path(&loose).unwrap();
    let root = dir.path().join("models");
    let object = crate::content_store::object_path(
        &root,
        held.content_id().strip_prefix("sha256:").unwrap(),
    )
    .unwrap();
    fs::create_dir_all(object.parent().unwrap()).unwrap();
    fs::copy(&loose, &object).unwrap();
    crate::content_store::seal_object(&object).unwrap();
    fs::rename(&loose, dir.path().join("original")).unwrap();
    std::os::unix::fs::symlink(&object, &loose).unwrap();
    let current = crate::validate_ggml_runtime_source_path(&loose).unwrap();
    assert_eq!(current.content_id(), held.content_id());
    assert_eq!(
        held.current_strong_file_identity(),
        Some(held.strong_file_identity())
    );
    use crate::models::native_execution_services::session::matches_sealed_generation;
    assert!(matches_sealed_generation(
        &root,
        &current,
        current.content_id()
    ));
    assert!(!matches_sealed_generation(&root, &held, held.content_id()));
}
