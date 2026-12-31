use std::path::Path;

use crate::{
    ResolvedCatalogPull,
    download_source::{self, DownloadSource},
    http,
};

use super::{
    InstalledPack, PullError, PullLock, PullProgress,
    download::{cleanup_partial, download_with_retries},
    download_policy::{PullOptions, is_source_fallback_error},
    http_download::{DownloadClient, HttpDownloadClient, ensure_https_url},
    model_install::{installed_matches, verify_partial_and_install, write_installed_record},
    parallel_download::{BoxedDownloadClient, ParallelDownloadConfig, pull_connections_from_env},
    storage::{PullTarget, ensure_storage_dir_within_root, pull_paths},
};

/// A download-and-install request for a resolved catalog model pack.
///
/// Build with [`PullModelPackRequest::new`], optionally override the download
/// source chain with [`sources`](Self::sources) and attach cancel/pause
/// controls with [`cancel`](Self::cancel) / [`pause`](Self::pause), then run it
/// with [`execute`](Self::execute). Without an explicit source chain the request
/// uses the environment-configured chain; without controls it never cancels or
/// pauses. For the common no-control, environment-source case use the
/// [`pull_model_pack`] convenience wrapper.
pub struct PullModelPackRequest<'a> {
    resolved: &'a ResolvedCatalogPull,
    home: &'a Path,
    sources: Option<&'a [DownloadSource]>,
    execution_services: Option<&'a crate::NativeExecutionServices>,
    should_cancel: Option<Box<dyn Fn() -> bool + 'a>>,
    should_pause: Option<Box<dyn Fn() -> bool + 'a>>,
}

impl<'a> PullModelPackRequest<'a> {
    /// Start a request for `resolved`, installing under `home`.
    pub fn new(resolved: &'a ResolvedCatalogPull, home: &'a Path) -> Self {
        Self {
            resolved,
            home,
            sources: None,
            execution_services: None,
            should_cancel: None,
            should_pause: None,
        }
    }

    /// Attach the execution-service root whose resident runtime caches should
    /// be reclaimed when this install replaces an already-loaded pack.
    ///
    /// Standalone pack-management tools that cannot have resident native
    /// runtimes may omit this. Long-lived hosts must pass the same service
    /// root they use for offline and streaming execution.
    pub fn execution_services(
        mut self,
        execution_services: &'a crate::NativeExecutionServices,
    ) -> Self {
        self.execution_services = Some(execution_services);
        self
    }

    /// Override the download source chain. Defaults to the environment chain.
    pub fn sources(mut self, sources: &'a [DownloadSource]) -> Self {
        self.sources = Some(sources);
        self
    }

    /// Attach a cancellation predicate polled during the download.
    pub fn cancel(mut self, should_cancel: impl Fn() -> bool + 'a) -> Self {
        self.should_cancel = Some(Box::new(should_cancel));
        self
    }

    /// Attach a pause predicate polled during the download.
    pub fn pause(mut self, should_pause: impl Fn() -> bool + 'a) -> Self {
        self.should_pause = Some(Box::new(should_pause));
        self
    }

    /// Run the request, reporting progress to `progress`.
    pub fn execute(self, progress: impl FnMut(PullProgress)) -> Result<InstalledPack, PullError> {
        let PullModelPackRequest {
            resolved,
            home,
            sources,
            execution_services,
            should_cancel,
            should_pause,
        } = self;
        let mut client = HttpDownloadClient::new()?;
        let env_sources;
        let sources = match sources {
            Some(sources) => sources,
            None => {
                env_sources = download_source::source_chain_from_env();
                &env_sources
            }
        };
        // Each worker thread gets its own clone of `client` (a cheap,
        // `Arc`-backed connection pool -- see `HttpDownloadClient`'s doc
        // comment) rather than an independently constructed client, so
        // concurrent segment requests to the same host can share keep-alive
        // connections instead of each opening a fresh one.
        let worker_client = client.clone();
        let factory = move || -> Result<BoxedDownloadClient, PullError> {
            Ok(Box::new(worker_client.clone()))
        };
        let parallel = ParallelDownloadConfig {
            connections: pull_connections_from_env(),
            factory: &factory,
        };
        pull_model_pack_with_client_sources_and_cancel(
            resolved,
            home,
            &mut client,
            PullOptions::default(),
            sources,
            Some(parallel),
            execution_services,
            progress,
            || should_cancel.as_ref().is_some_and(|f| f()),
            || should_pause.as_ref().is_some_and(|f| f()),
        )
    }
}

/// Convenience wrapper over [`PullModelPackRequest`] using the environment
/// download source chain and no cancel/pause controls.
pub fn pull_model_pack(
    resolved: &ResolvedCatalogPull,
    home: impl AsRef<Path>,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    PullModelPackRequest::new(resolved, home.as_ref()).execute(progress)
}

#[cfg(test)]
pub(super) fn pull_model_pack_with_client<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    progress: impl FnMut(PullProgress),
) -> Result<InstalledPack, PullError> {
    pull_model_pack_with_client_and_cancel(
        resolved,
        home,
        client,
        options,
        progress,
        || false,
        || false,
    )
}

#[cfg(test)]
pub(super) fn pull_model_pack_with_client_and_cancel<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    progress: impl FnMut(PullProgress),
    should_cancel: impl Fn() -> bool,
    should_pause: impl Fn() -> bool,
) -> Result<InstalledPack, PullError> {
    pull_model_pack_with_client_sources_and_cancel(
        resolved,
        home,
        client,
        options,
        &[DownloadSource::Hf],
        None,
        None,
        progress,
        should_cancel,
        should_pause,
    )
}

/// Test-only entry point that exercises the concurrent chunked-download path
/// (`pull_model_pack_with_client_and_cancel` / the production
/// `PullModelPackRequest::execute` never pass `parallel: None` in production,
/// but tests need to opt in explicitly with a mock client factory).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn pull_model_pack_with_client_parallel<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    parallel: ParallelDownloadConfig,
    progress: impl FnMut(PullProgress),
    should_cancel: impl Fn() -> bool,
    should_pause: impl Fn() -> bool,
) -> Result<InstalledPack, PullError> {
    pull_model_pack_with_client_sources_and_cancel(
        resolved,
        home,
        client,
        options,
        &[DownloadSource::Hf],
        Some(parallel),
        None,
        progress,
        should_cancel,
        should_pause,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pull_model_pack_with_client_sources_and_cancel<C: DownloadClient>(
    resolved: &ResolvedCatalogPull,
    home: &Path,
    client: &mut C,
    options: PullOptions,
    sources: &[DownloadSource],
    parallel: Option<ParallelDownloadConfig>,
    execution_services: Option<&crate::NativeExecutionServices>,
    mut progress: impl FnMut(PullProgress),
    should_cancel: impl Fn() -> bool,
    should_pause: impl Fn() -> bool,
) -> Result<InstalledPack, PullError> {
    let base_target = PullTarget::from_resolved(resolved)?;
    let source_targets = source_targets(resolved, &base_target, sources)?;
    let paths = pull_paths(home, &base_target)?;
    ensure_storage_dir_within_root(home, &paths)?;
    let _lock = PullLock::acquire(&paths.lock_path)?;

    if installed_matches(&base_target, &paths)? {
        let pack = write_installed_record(&base_target, &paths)?;
        progress(PullProgress::UsingInstalled {
            path: pack.path.clone(),
        });
        return Ok(pack);
    }

    // Once observed, cancellation applies to the entire request, including
    // retries and mirror fallback, even for a one-shot predicate.
    let canceled = std::cell::Cell::new(false);
    let should_cancel = || {
        canceled.set(canceled.get() || should_cancel());
        canceled.get()
    };
    let last_index = source_targets.len().saturating_sub(1);
    for (index, target) in source_targets.iter().enumerate() {
        let result = download_with_retries(
            target,
            &paths,
            client,
            options.clone(),
            parallel.as_ref(),
            &mut progress,
            &should_cancel,
            &should_pause,
        )
        .and_then(|downloaded| {
            if should_cancel() {
                cleanup_partial(&paths);
                return Err(PullError::Canceled {
                    reference: target.pull.clone(),
                });
            }
            verify_partial_and_install(
                target,
                &paths,
                Some(downloaded),
                execution_services,
                &should_cancel,
                &mut progress,
            )
        });
        match result {
            Ok(pack) => return Ok(pack),
            Err(error) if index < last_index && is_source_fallback_error(&error) => {
                cleanup_partial(&paths);
                if should_cancel() {
                    return Err(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
    Err(PullError::InvalidTarget {
        field: "sources",
        reason: "no usable download sources were available".to_string(),
    })
}

pub(super) fn source_targets(
    resolved: &ResolvedCatalogPull,
    base_target: &PullTarget,
    sources: &[DownloadSource],
) -> Result<Vec<PullTarget>, PullError> {
    let default_sources = [DownloadSource::Hf];
    let sources = if sources.is_empty() {
        default_sources.as_slice()
    } else {
        sources
    };
    let mut targets = Vec::new();
    for source in sources {
        let Some(url) = source.url_for(resolved) else {
            continue;
        };
        ensure_https_url(&url)?;
        // Use the resolved request chain, not a process-wide locale. Preserve
        // both the signed identity and the international fallback.
        if *source == DownloadSource::Weights
            && sources.first() == Some(&DownloadSource::ModelScope)
            && let Some(path) = url.strip_prefix(http::WEIGHTS_ENDPOINT)
            && path.starts_with("/OpenASR/")
        {
            targets.push(base_target.with_url(format!("{}{path}", http::CHINA_WEIGHTS_ENDPOINT)));
        }
        targets.push(base_target.with_url(url));
    }
    if targets.is_empty() {
        return Err(PullError::InvalidTarget {
            field: "sources",
            reason: "no usable download source URL was available for this catalog entry"
                .to_string(),
        });
    }
    Ok(targets)
}
