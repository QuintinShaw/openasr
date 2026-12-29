use super::{
    CohereTranscribeGgmlExecutor, CohereTranscribeGgmlExecutorError as Error,
    GgmlAsrExecutionViewRequest, cohere_runtime_cache_slot_unavailable,
    map_prepared_runtime_registry_error,
};
use crate::models::admitted_exclusive_object_pool::{
    AdmittedExclusiveObjectPool, AdmittedExclusiveObjectPoolLimits, AdmittedExclusivePoolOwner,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_prepared_registry::{
    BuiltinPreparedRuntime, BuiltinPreparedRuntimeRegistryError, PreparedRuntimeLookup,
    build_builtin_prepared_runtime,
};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

// Opt only Cohere into the common generation-aware cache. Preserve the
// registry's architecture checks, construction and admission accounting.
#[derive(Debug, Clone)]
pub(super) struct MappedRuntime(BuiltinPreparedRuntime);
impl MappedRuntime {
    pub(super) fn as_cohere_transcribe(&self) -> Option<&super::CoherePreparedRuntime> {
        self.0.as_cohere_transcribe()
    }
}
impl SystemMemoryMaterialization for MappedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.0.retained_system_memory_bytes()
    }
}
impl HostNeutralPreparedRuntime for MappedRuntime {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        BuiltinPreparedRuntime::system_memory_quote(context, id)
    }
}

pub(super) fn sealed_cpu_source(source: &crate::GgmlRuntimeSource) -> Option<()> {
    let id = source.trusted_store_content_id()?;
    if id != source.content_id() {
        return None;
    }
    // An alias may have been retargeted to identical bytes since preflight.
    // Compare the store's object with the held mapping, not the alias.
    let root = crate::content_store::default_models_root()?;
    let path = crate::content_store::object_path(&root, id.strip_prefix("sha256:")?).ok()?;
    let file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    (metadata.is_file()
        && metadata.permissions().readonly()
        && crate::StrongFileIdentity::of_file(&file, &metadata)? == source.strong_file_identity())
    .then_some(())
}

// A zero-retention permit guards cold publication only. The prepared cache
// remains the sole owner of the model and its memory receipt.
#[derive(Debug)]
struct ModelBuild;
impl AdmittedExclusivePoolOwner for ModelBuild {
    fn committed_requested_bytes(&self) -> u64 {
        0
    }
}

// The host cache invalidates in-flight builds once a slot is reserved. A
// cancellable waiter has no slot yet, so track its flight across eviction.
// Only concurrent misses hold strong references; unrelated packs are independent.
#[derive(Debug, Clone, Default)]
pub(super) struct ModelBuilds {
    permits: Flight,
    pending: Arc<Mutex<HashMap<String, Weak<()>>>>,
}

impl ModelBuilds {
    fn flight(&self, id: &str) -> Arc<()> {
        let mut flights = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(current) = flights.get(id).and_then(Weak::upgrade) {
            return current;
        }
        flights.retain(|_, flight| flight.strong_count() != 0);
        let flight = Arc::new(());
        flights.insert(id.into(), Arc::downgrade(&flight));
        flight
    }
    pub(super) fn invalidate(&self, id: Option<&str>) {
        let mut flights = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(id) = id {
            flights.remove(id);
        } else {
            flights.clear();
        }
    }
}

#[derive(Debug, Clone)]
struct Flight(AdmittedExclusiveObjectPool<crate::StrongFileIdentity, ModelBuild>);
impl Default for Flight {
    fn default() -> Self {
        Self(AdmittedExclusiveObjectPool::new(
            AdmittedExclusiveObjectPoolLimits::new(0, 0, 1),
        ))
    }
}
impl Flight {
    fn run<T>(
        &self,
        id: crate::StrongFileIdentity,
        control: &crate::TranscriptionControl,
        load: impl FnOnce() -> Result<T, Error>,
    ) -> Result<T, Error> {
        let permit = self.0.checkout_or_try_build(
            id,
            Some(&control.cancel_flag()),
            || Ok((0, ())),
            |()| Ok(ModelBuild),
            |reason| Error::PreparedRuntimeFailed { reason },
        )?;
        let result = load();
        // Wake waiters on publication, not at the end of the decode attempt.
        crate::models::native_execution_services::drop_execution_candidate_value_without_cache_publication(permit);
        result
    }
}

pub(super) type Owner = PreparedRuntimeHandle<MappedRuntime>;
impl CohereTranscribeGgmlExecutor {
    #[cfg(test)]
    pub(super) fn prepare_model(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Owner, Error> {
        self.prepare_for_route(request, false)
    }

    pub(super) fn prepare_for_route(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        require_seal: bool,
    ) -> Result<Owner, Error> {
        let source = request.runtime_source_preflight().runtime_source();
        let ready = self.runtime_cache_by_path.ready(source);
        self.finish_lookup(request, require_seal, ready)
    }

    fn finish_lookup(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        require_seal: bool,
        ready: Option<Owner>,
    ) -> Result<Owner, Error> {
        let owner = match ready {
            Some(owner) => owner,
            None => self.load_on_miss(request, require_seal)?,
        };
        // Both Ready paths bind the owner by digest and StrongFileIdentity.
        // Authorize the current path, not a historical alias that warmed it.
        if require_seal
            && sealed_cpu_source(request.runtime_source_preflight().runtime_source()).is_none()
        {
            return Err(Error::PreparedRuntimeFailed {
                reason: "Cohere model seal changed during lookup; retry".into(),
            });
        }
        Ok(owner)
    }

    fn load_on_miss(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        require_seal: bool,
    ) -> Result<Owner, Error> {
        let preflight = request.runtime_source_preflight();
        let source = preflight.runtime_source();
        let flight = self.model_builds.flight(source.content_id());
        self.model_builds.permits.run(
            source.strong_file_identity(),
            &request.execution_context.control,
            || {
                let model_architecture = request.selected_family.model_architecture;
                let backend = request.resolved_runtime.backend();
                self.runtime_cache_by_path.get_or_try_insert_with(
                    source,
                    PreparedRuntimeQuoteContext {
                        model_architecture,
                        metadata: &preflight.metadata,
                        tensor_index: &preflight.tensor_index,
                        backend,
                    },
                    || {
                        // Check *inside* the reserved slot: eviction before
                        // reservation invalidates the flight, and eviction
                        // after reservation detaches the slot itself.
                        if !Arc::ptr_eq(&flight, &self.model_builds.flight(source.content_id()))
                            || (require_seal && sealed_cpu_source(source).is_none())
                        {
                            return Err(Error::PreparedRuntimeFailed {
                                reason: "Cohere model changed during cold load; retry".into(),
                            });
                        }
                        build_builtin_prepared_runtime(PreparedRuntimeLookup {
                            model_architecture,
                            preflight,
                            backend,
                        })
                        .map(MappedRuntime)
                        .map_err(map_prepared_runtime_registry_error)
                    },
                    cohere_runtime_cache_slot_unavailable,
                    |source| {
                        map_prepared_runtime_registry_error(
                            BuiltinPreparedRuntimeRegistryError::SystemMemoryCapacity { source },
                        )
                    },
                )
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cold_waiter_cancels_before_the_first_model_build_finishes() {
        use std::{
            sync::{Arc, mpsc},
            time::{Duration, Instant},
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold.oasr");
        std::fs::write(&path, b"GGUFcold").unwrap();
        let id = crate::validate_ggml_runtime_source_path(&path)
            .unwrap()
            .strong_file_identity();
        let builds = Flight::default();
        let first = crate::TranscriptionControl::new();
        let second = crate::TranscriptionControl::new();
        let flag = second.cancel_flag();
        let count = Arc::strong_count(&flag);
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|s| {
            builds
                .run(id, &first, || {
                    s.spawn(|| {
                        let result = builds.run(id, &second, || Ok(()));
                        tx.send(result).unwrap();
                    });
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while Arc::strong_count(&flag) == count {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                    second.request_cancel();
                    let error = rx
                        .recv_timeout(Duration::from_secs(2))
                        .unwrap()
                        .unwrap_err();
                    assert!(error.to_string().contains("canceled"));
                    Ok(())
                })
                .unwrap();
        });
        builds.run(id, &first, || Ok(())).unwrap();
    }

    #[test]
    fn eviction_during_a_cold_wait_cannot_republish_the_old_mapping() {
        use crate::models::native_execution_services::install_native_execution_services;
        use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
        use std::time::{Duration, Instant};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold.gguf");
        let spec = TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-restart");
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let request = super::super::tests::runtime_ready_request(path.clone());
        let source = request.runtime_source_preflight().runtime_source();
        let executor = CohereTranscribeGgmlExecutor::default();
        let id = source.content_id();
        let ticket = executor.model_builds.flight(id);
        let first = crate::TranscriptionControl::new();
        std::thread::scope(|scope| {
            let mut waiter = None;
            executor
                .model_builds
                .permits
                .run(source.strong_file_identity(), &first, || {
                    waiter = Some(scope.spawn(|| {
                        let _services =
                            install_native_execution_services(&request.execution_services);
                        executor.prepare_model(&request)
                    }));
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while Arc::strong_count(&ticket) == 1 {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                    let replacement = dir.path().join("new.gguf");
                    std::fs::copy(&path, &replacement).unwrap();
                    std::fs::rename(replacement, &path).unwrap();
                    executor.evict_prepared_runtime_content_id(id);
                    Ok(())
                })
                .unwrap();
            assert!(
                matches!(waiter.unwrap().join().unwrap(), Err(Error::PreparedRuntimeFailed { reason }) if reason.contains("changed during cold load"))
            );
        });
        assert!(executor.runtime_cache_by_path.ready(source).is_none());
        assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
    }

    #[cfg(unix)]
    #[test]
    fn streaming_refill_after_replacement_cannot_authorize_either_cpu_hit() {
        use crate::models::native_execution_services::install_native_execution_services;
        use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("models");
        let _env = crate::test_process_env::TestProcessEnvGuard::new([(
            "OPENASR_MODELS_DIR",
            Some(root.clone().into_os_string()),
        )]);
        let path = dir.path().join("new.gguf");
        let spec =
            TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-transcribe-03-2026:fp16");
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let held = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let object = crate::content_store::object_path(
            &root,
            held.content_id().strip_prefix("sha256:").unwrap(),
        )
        .unwrap();
        fs::create_dir_all(object.parent().unwrap()).unwrap();
        fs::copy(&path, &object).unwrap();
        crate::content_store::seal_object(&object).unwrap();
        // Create both aliases before taking either preflight (link changes ctime).
        let external = dir.path().join("external.oasr");
        fs::hard_link(&object, &external).unwrap();
        let direct = super::super::tests::runtime_ready_request(external);
        let request = super::super::tests::runtime_ready_request(object.clone());
        let _services = install_native_execution_services(&request.execution_services);
        let executor = CohereTranscribeGgmlExecutor::default();
        let source = request.runtime_source_preflight().runtime_source();
        assert!(sealed_cpu_source(source).is_some());
        assert!(sealed_cpu_source(direct.runtime_source_preflight().runtime_source()).is_none());
        let warmed = executor.prepare_for_route(&direct, false).unwrap();
        let installed = executor.prepare_for_route(&request, true).unwrap();
        assert!(Arc::ptr_eq(&warmed, &installed));
        assert!(executor.prepare_for_route(&direct, true).is_err());
        executor.evict_prepared_runtime_content_id(source.content_id());
        let miss = executor.runtime_cache_by_path.ready(source);
        assert!(miss.is_none());
        // Between the CPU miss and permit acquisition an older streaming
        // preflight wins the build race, after a same-content replacement.
        crate::content_store::seal_object(&path).unwrap();
        fs::rename(path, object).unwrap();
        executor.evict_prepared_runtime_content_id(source.content_id());
        executor.prepare_for_route(&request, false).unwrap();
        assert!(executor.runtime_cache_by_path.ready(source).is_some());
        for result in [
            executor.finish_lookup(&request, true, miss),
            executor.prepare_for_route(&request, true),
        ] {
            assert!(
                matches!(result, Err(Error::PreparedRuntimeFailed { reason }) if reason.contains("seal changed"))
            );
        }
        assert_eq!(executor.cpu_sessions.usage_for_test().0, 0);
    }

    #[cfg(unix)]
    #[test]
    fn only_the_current_sealed_generation_can_back_a_session() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("models");
        let _env = crate::test_process_env::TestProcessEnvGuard::new([(
            "OPENASR_MODELS_DIR",
            Some(root.clone().into_os_string()),
        )]);
        let direct = dir.path().join("direct.oasr");
        fs::write(&direct, b"GGUFsame bytes").unwrap();
        crate::content_store::seal_object(&direct).unwrap();
        let held = crate::validate_ggml_runtime_source_path(&direct).unwrap();
        let object = crate::content_store::object_path(
            &root,
            held.content_id().strip_prefix("sha256:").unwrap(),
        )
        .unwrap();
        fs::create_dir_all(object.parent().unwrap()).unwrap();
        fs::copy(&direct, &object).unwrap();
        crate::content_store::seal_object(&object).unwrap();
        assert!(sealed_cpu_source(&held).is_none());
        let old = crate::validate_ggml_runtime_source_path(&object).unwrap();
        assert!(sealed_cpu_source(&old).is_some());
        fs::rename(&direct, &object).unwrap();
        let current = crate::validate_ggml_runtime_source_path(&object).unwrap();
        assert_eq!(old.content_id(), current.content_id());
        assert!(sealed_cpu_source(&old).is_none());
        assert!(sealed_cpu_source(&current).is_some());
    }
}
