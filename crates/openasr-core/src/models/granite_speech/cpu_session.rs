use std::sync::{Arc, OnceLock};

use super::super::decode_session::decoder_graph_config;
use super::{
    GraniteSpeechGgmlExecutorError, GraniteSpeechTokenizer, capacity_error, encoder_graph_config,
};
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufRuntimeSourcePreflight};
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::graph_runtime_config::prefer_shared_cpu_owner;
use crate::models::native_execution_services::session::LoadedModel;
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeError;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryOwnerError, reserve_host_activation,
};

// The admitted proof, its mmap residency lease, and immutable BPE tables
// outlive individual graph owners, without retaining any backend handles.
pub(super) struct Model {
    pub(super) loaded: LoadedModel<PackWeightResidencyHandle>,
    pub(super) tokenizer: GraniteSpeechTokenizer,
}

impl HostNeutralPreparedRuntime for Model {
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

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        model_bytes(
            self.loaded.retained_system_memory_bytes()?,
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
        let broker = current_native_execution_memory_broker()
            .ok_or_else(|| capacity_error("no injected memory broker"))?;
        let snapshot = DeviceMemorySnapshot {
            free_bytes: crate::host::host_available_memory_bytes()
                .ok_or_else(|| capacity_error("host available memory unavailable"))?,
            total_bytes: crate::host::host_total_memory_bytes()
                .ok_or_else(|| capacity_error("host total memory unavailable"))?,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let mapping = preflight.runtime_source.backing_mmap();
        let cohort = current_memory_reservation_cohort_id();
        let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
            broker.acquire_open_pack_weight_residency(
                MemoryDomainKey::SystemMemory,
                Arc::clone(&mapping),
                snapshot,
                cohort,
            )
        })
        .map_err(capacity_error)?;
        let tokenizer =
            GraniteSpeechTokenizer::from_preflight(&preflight.metadata).map_err(|error| {
                GraniteSpeechGgmlExecutorError::TokenizerFailed {
                    reason: error.to_string(),
                }
            })?;
        Ok(Self {
            loaded: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            tokenizer,
        })
    }
}

// Each immutable tokenizer has one measured default prompt length. No
// request text, model handles or runtime state are retained here.
fn default_prompt_size(content_id: &str) -> Option<&'static OnceLock<usize>> {
    static FP16: OnceLock<usize> = OnceLock::new();
    static Q8: OnceLock<usize> = OnceLock::new();
    match content_id {
        "sha256:56ff48fd309c7219c416492ef71ff56bbf6cc836a5c6e0176f0800b3062080e0" => Some(&FP16),
        "sha256:7368242e65f8f907bae8002a609f966a25fcb32af6575b1baae6057c48e6566c" => Some(&Q8),
        _ => None,
    }
}

// A memoized digest does not make a loose file immutable. Only the
// read-only object under the configured store may outlive this request.
pub(in crate::models::granite_speech) fn qualified_source(
    source: &crate::GgmlRuntimeSource,
) -> Option<&'static OnceLock<usize>> {
    let id = source.trusted_store_content_id()?;
    let slot = default_prompt_size(&id)?;
    if id != source.content_id() {
        return None;
    }
    matches_sealed_generation(&crate::content_store::default_models_root()?, source)?;
    Some(slot)
}

// The display path could now be a symlink to a different, sealed copy.
// Compare the store's own object with the handle used by preflight.
fn matches_sealed_generation(
    root: &std::path::Path,
    source: &crate::GgmlRuntimeSource,
) -> Option<()> {
    let path =
        crate::content_store::object_path(root, source.content_id().strip_prefix("sha256:")?)
            .ok()?;
    let file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || !metadata.permissions().readonly() {
        return None;
    }
    (crate::StrongFileIdentity::of_file(&file, &metadata)? == source.strong_file_identity())
        .then_some(())
}

pub(super) fn eligible(request: &GgmlAsrExecutionViewRequest) -> bool {
    let runtime = request.resolved_runtime;
    let backend = runtime.backend();
    backend == GgmlCpuGraphBackend::Cpu
        && !request.request_options.serve_batch.enabled()
        && !selection_evidence_requested()
        && qualified_source(&request.runtime_source_preflight().runtime_source).is_some()
        && crate::adapter_pack::active_adapter_path(request.request_options.adapter_path.as_deref())
            .is_none()
        && prefer_shared_cpu_owner(
            backend,
            encoder_graph_config(backend),
            decoder_graph_config(backend),
            runtime.reuse_mode(),
        )
}

pub(super) fn check_cancel(
    control: &crate::TranscriptionControl,
) -> Result<(), GraniteSpeechGgmlExecutorError> {
    if control.is_canceled() {
        return Err(GraniteSpeechGgmlExecutorError::DecodeFailed {
            reason: Seq2SeqGreedyDecodeError::Canceled.to_string(),
        });
    }
    Ok(())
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
        backend: GgmlCpuGraphBackend::Cpu,
    };
    let quote = Model::system_memory_quote(context, id).unwrap();
    let binding =
        LoadedModel::<PackWeightResidencyHandle>::binding_bytes(&metadata, &index, id).unwrap();
    let tokenizer = GraniteSpeechTokenizer::from_preflight(&Arc::new(metadata)).unwrap();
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
    assert!(matches_sealed_generation(&root, &current).is_some());
    assert!(matches_sealed_generation(&root, &held).is_none());
}

#[cfg(test)]
#[test]
fn a_read_only_lookalike_outside_the_store_cannot_enable_shared_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let digest = "56ff48fd309c7219c416492ef71ff56bbf6cc836a5c6e0176f0800b3062080e0";
    let path = dir
        .path()
        .join("objects/sha256")
        .join(digest)
        .join("content");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"GGUFexternal-object").unwrap();
    let original = std::fs::metadata(&path).unwrap().permissions();
    let mut sealed = original.clone();
    sealed.set_readonly(true);
    std::fs::set_permissions(&path, sealed).unwrap();
    let source = crate::ggml_runtime::validate_ggml_runtime_source_path(&path).unwrap();
    assert!(default_prompt_size(&format!("sha256:{digest}")).is_some());
    assert!(qualified_source(&source).is_none());
    std::fs::set_permissions(&path, original).unwrap();
}

#[cfg(test)]
#[test]
fn qualifies_only_the_catalog_granite_4_1_2b_fp16_and_q8_packs() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model-registry/catalog.public.json"
    )))
    .unwrap();
    let mut accepted = Vec::new();
    for model in catalog["models"].as_array().unwrap() {
        for pack in model["quants"].as_array().unwrap() {
            let hash = pack["sha256"].as_str().unwrap();
            assert!(default_prompt_size(hash).is_none());
            if default_prompt_size(&format!("sha256:{hash}")).is_some() {
                assert_eq!(model["id"], "granite-speech-4.1-2b");
                accepted.push(pack["quant"].as_str().unwrap());
            }
        }
    }
    accepted.sort_unstable();
    assert_eq!(accepted, ["fp16", "q8_0"]);
}
