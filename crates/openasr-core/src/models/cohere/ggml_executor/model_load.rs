use super::{
    CohereTranscribeGgmlExecutor, CohereTranscribeGgmlExecutorError as Error,
    GgmlAsrExecutionViewRequest, map_prepared_runtime_registry_error,
};
use crate::models::native_execution_services::session::{
    SealedModelCacheError, SealedModelTicket, is_sealed_store_source,
};
use crate::models::prepared_runtime_cache::{PreparedRuntimeHandle, PreparedRuntimeQuoteContext};
use crate::models::runtime_prepared_registry::{
    BuiltinPreparedRuntime, BuiltinPreparedRuntimeRegistryError, PreparedRuntimeLookup,
    build_builtin_prepared_runtime,
};

pub(super) type Owner = PreparedRuntimeHandle<BuiltinPreparedRuntime>;

pub(super) fn cache_error(error: SealedModelCacheError) -> Error {
    Error::PreparedRuntimeFailed {
        reason: error.to_string(),
    }
}

impl CohereTranscribeGgmlExecutor {
    #[cfg(test)]
    pub(super) fn prepare_model(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Owner, Error> {
        let ticket = self
            .models
            .ticket(request.runtime_source_preflight().runtime_source(), ())
            .map_err(cache_error)?;
        self.prepare_for_route(request, &ticket, false)
    }

    pub(super) fn prepare_for_route(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        ticket: &SealedModelTicket,
        require_seal: bool,
    ) -> Result<Owner, Error> {
        let preflight = request.runtime_source_preflight();
        let model_architecture = request.selected_family.model_architecture;
        let backend = request.resolved_runtime.backend();
        // Direct and streaming requests can warm the same mapping. Authorize
        // this request's alias both before cold construction and on any hit.
        let check_seal = || {
            if require_seal && !is_sealed_store_source(preflight.runtime_source()) {
                return Err(Error::PreparedRuntimeFailed {
                    reason: "Cohere model seal changed during lookup; retry".into(),
                });
            }
            Ok(())
        };
        let owner = self.models.get_or_try_insert_with(
            ticket,
            || request.execution_context.control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture,
                metadata: &preflight.metadata,
                tensor_index: &preflight.tensor_index,
                backend,
            },
            || {
                check_seal()?;
                build_builtin_prepared_runtime(PreparedRuntimeLookup {
                    model_architecture,
                    preflight,
                    backend,
                })
                .map_err(map_prepared_runtime_registry_error)
            },
            cache_error,
            |source| {
                map_prepared_runtime_registry_error(
                    BuiltinPreparedRuntimeRegistryError::SystemMemoryCapacity { source },
                )
            },
        )?;
        check_seal()?;
        Ok(owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    #[test]
    fn cold_waiter_cancels_before_the_first_model_build_finishes() {
        interrupt_cold_wait(false);
    }

    #[test]
    fn eviction_during_a_cold_wait_cannot_republish_the_old_mapping() {
        interrupt_cold_wait(true);
    }

    fn interrupt_cold_wait(evict: bool) {
        use crate::models::native_execution_services::install_native_execution_services;
        use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold.gguf");
        let spec =
            TinyGgufFixtureSpec::cohere_oasr_v1_runtime_ready("cohere-transcribe-03-2026:fp16");
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let request = super::super::tests::runtime_ready_request(path.clone());
        let _services = install_native_execution_services(&request.execution_services);
        let preflight = request.runtime_source_preflight();
        let source = preflight.runtime_source();
        let executor = CohereTranscribeGgmlExecutor::default();
        let first = executor.models.ticket(source, ()).unwrap();
        let second = executor.models.ticket(source, ()).unwrap();
        let control = crate::TranscriptionControl::new();
        let context = PreparedRuntimeQuoteContext {
            model_architecture: request.selected_family.model_architecture,
            metadata: &preflight.metadata,
            tensor_index: &preflight.tensor_index,
            backend: request.resolved_runtime.backend(),
        };
        let (waiting, started) = mpsc::sync_channel(1);
        let (finished, result) = mpsc::channel();
        let deadline = Duration::from_secs(5);
        let load = executor.models.get_or_try_insert_with(
            &first,
            || false,
            context,
            || {
                let model = build_builtin_prepared_runtime(PreparedRuntimeLookup {
                    model_architecture: context.model_architecture,
                    preflight,
                    backend: context.backend,
                })
                .map_err(map_prepared_runtime_registry_error)?;
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        let waiter = executor.models.get_or_try_insert_with(
                            &second,
                            || {
                                let _ = waiting.try_send(());
                                control.is_canceled()
                            },
                            context,
                            || panic!("waiter started a duplicate build"),
                            std::convert::identity,
                            |error| panic!("{error}"),
                        );
                        finished.send(waiter.err()).unwrap();
                    });
                    started.recv_timeout(deadline).unwrap();
                    let expected = if evict {
                        let replacement = dir.path().join("new.gguf");
                        std::fs::copy(&path, &replacement).unwrap();
                        std::fs::rename(replacement, &path).unwrap();
                        executor.evict_prepared_runtime_content_id(source.content_id());
                        SealedModelCacheError::Evicted
                    } else {
                        control.request_cancel();
                        SealedModelCacheError::Canceled
                    };
                    assert_eq!(result.recv_timeout(deadline).unwrap(), Some(expected));
                });
                Ok(model)
            },
            cache_error,
            |error| panic!("{error}"),
        );
        if evict {
            assert!(matches!(
                load, Err(Error::PreparedRuntimeFailed { reason }) if reason.contains("evicted")
            ));
            assert!(executor.models.ready(source, ()).is_none());
        } else {
            assert!(Arc::ptr_eq(
                &load.unwrap(),
                &executor.prepare_model(&request).unwrap()
            ));
        }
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
        let external = direct.runtime_source_preflight().runtime_source();
        let ticket = executor.models.ticket(source, ()).unwrap();
        let direct_ticket = executor.models.ticket(external, ()).unwrap();
        assert!(is_sealed_store_source(source));
        assert!(!is_sealed_store_source(external));
        let warmed = executor.prepare_model(&direct).unwrap();
        let installed = executor.prepare_for_route(&request, &ticket, true).unwrap();
        assert!(Arc::ptr_eq(&warmed, &installed));
        assert!(
            executor
                .prepare_for_route(&direct, &direct_ticket, true)
                .is_err()
        );
        executor.evict_prepared_runtime_content_id(source.content_id());
        assert!(executor.models.ready(source, ()).is_none());
        let pending = executor.models.ticket(source, ()).unwrap();
        assert!(is_sealed_store_source(source));
        // A streaming request with an older preflight warms the cache after
        // qualification but before the CPU lookup, without an explicit eviction.
        crate::content_store::seal_object(&path).unwrap();
        fs::rename(path, object).unwrap();
        executor.prepare_model(&request).unwrap();
        assert!(executor.models.ready(source, ()).is_some());
        let current = executor.models.ticket(source, ()).unwrap();
        for result in [
            executor.prepare_for_route(&request, &pending, true),
            executor.prepare_for_route(&request, &current, true),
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
        assert!(!is_sealed_store_source(&held));
        let old = crate::validate_ggml_runtime_source_path(&object).unwrap();
        assert!(is_sealed_store_source(&old));
        fs::rename(&direct, &object).unwrap();
        let current = crate::validate_ggml_runtime_source_path(&object).unwrap();
        assert_eq!(old.content_id(), current.content_id());
        assert!(!is_sealed_store_source(&old));
        assert!(is_sealed_store_source(&current));
    }
}
