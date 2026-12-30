use std::{
    collections::VecDeque,
    io::{self, Read},
    path::Path,
    sync::mpsc,
    time::Duration,
};

use crate::{CatalogBackendFile, http};

use super::PullError;

pub(super) const DOWNLOAD_BUFFER_BYTES: usize = 64 * 1024;

pub(super) const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

const HTTP_STALL_TIMEOUT: Duration = Duration::from_secs(30);

const DOWNLOAD_USER_AGENT: &str = concat!("OpenASR/", env!("CARGO_PKG_VERSION"));

/// An HTTP byte-range request bound: open-ended (`bytes=start-`) when `end`
/// is `None` -- used by the single-stream resume path exactly as before --
/// or the inclusive `bytes=start-end` window a concurrent chunk fetch asks
/// for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ByteRange {
    pub(super) start: u64,
    pub(super) end: Option<u64>,
}

impl ByteRange {
    pub(super) fn from_start(start: u64) -> Self {
        Self { start, end: None }
    }

    pub(super) fn bounded(start: u64, end_inclusive: u64) -> Self {
        Self {
            start,
            end: Some(end_inclusive),
        }
    }

    fn header_value(self) -> String {
        match self.end {
            Some(end) => format!("bytes={}-{end}", self.start),
            None => format!("bytes={}-", self.start),
        }
    }
}

pub(super) trait DownloadClient {
    fn open(&mut self, url: &str, range: Option<ByteRange>) -> Result<DownloadResponse, PullError>;

    fn allows_backend_file(&self, _file: &CatalogBackendFile) -> bool {
        true
    }
}

pub(super) struct DownloadResponse {
    pub(super) status: u16,
    pub(super) content_length: Option<u64>,
    pub(super) content_range: Option<String>,
    pub(super) etag: Option<String>,
    pub(super) reader: Box<dyn Read>,
}

#[derive(Clone)]
pub(super) struct HttpDownloadClient {
    /// `reqwest::blocking::Client` wraps an `Arc`-backed connection pool, so
    /// cloning is cheap and shares keep-alive connections across threads --
    /// exactly what the chunked-download worker threads want (see
    /// `ParallelDownloadConfig::factory`).
    client: reqwest::blocking::Client,
    /// Optional Hugging Face access token (`OPENASR_HF_TOKEN`). Attached only to
    /// requests whose host is `huggingface.co`, never to the CDN/mirror redirect
    /// targets — the same origin-scoping rule applied to redirect cookies.
    hf_token: Option<String>,
    /// Explicit read credential for a private first-party ModelScope replica.
    modelscope_token: Option<String>,
}

pub(super) fn ensure_https_url(url: &str) -> Result<(), PullError> {
    if url.starts_with("https://") {
        Ok(())
    } else {
        Err(PullError::NonHttpsUrl {
            url: url.to_string(),
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedContentRange {
    pub(super) start: u64,
    end: u64,
    total: Option<u64>,
}

/// Shared by the model-pack single-stream resume path and the backend-pack
/// downloader ([`super::backend_download::download_backend_file`]): only needs the expected total
/// size, so it takes that directly rather than a whole `&PullTarget`.
pub(super) fn resume_content_range_matches(
    expected_size_bytes: u64,
    response: &DownloadResponse,
    resume_from: u64,
) -> bool {
    let Some(content_range) = response.content_range.as_deref() else {
        return false;
    };
    let Some(parsed) = parse_content_range(content_range) else {
        return false;
    };
    let Some(expected_end) = expected_size_bytes.checked_sub(1) else {
        return false;
    };
    parsed.start == resume_from
        && parsed.end == expected_end
        && parsed
            .total
            .map(|total| total == expected_size_bytes)
            .unwrap_or(true)
}

pub(super) fn parse_content_range(value: &str) -> Option<ParsedContentRange> {
    let value = value.trim();
    let value = value.strip_prefix("bytes ")?;
    let (span, total) = value.split_once('/')?;
    let (start, end) = span.split_once('-')?;
    let start = start.trim().parse().ok()?;
    let end = end.trim().parse().ok()?;
    if end < start {
        return None;
    }
    let total = match total.trim() {
        "*" => None,
        value => Some(value.parse().ok()?),
    };
    Some(ParsedContentRange { start, end, total })
}

/// Bounds how long a single underlying `Read::read` call may hang before
/// it's treated as a stall, filling the gap left by
/// `http::blocking_client_no_redirect` deliberately setting no total request
/// timeout (see its doc comment): without any bound at all, a connection
/// that goes silently dead (no error, no EOF, no more bytes) could hang a
/// `read` call forever, and the app-level `LowSpeedWindow` below can't catch
/// that either -- it only measures elapsed time *between* successful reads,
/// so it never gets a chance to run while a single `read` is stuck.
///
/// Runs the real `Read::read` calls on a dedicated background thread and
/// relays each chunk (or EOF, or the underlying I/O error) over a bounded
/// channel; `Read::read` below waits on that channel with
/// `recv_timeout(stall_timeout)` and turns an elapsed wait into an
/// `io::ErrorKind::TimedOut` error -- the same kind
/// `map_download_read_error` already recognizes and reports as a stall, and
/// the same kind `is_retryable_download_error` already retries.
///
/// A caveat this doesn't (and structurally can't) fully close: if the
/// background thread's own `read` call is the one that's stuck, the thread
/// itself is never reclaimed (its `Sender` just sits there, the channel
/// recv on the foreground side keeps timing out every `stall_timeout` and
/// reports the stall each time, and this download attempt is abandoned by
/// the retry/fallback logic above it -- see `is_retryable_download_error`).
/// The leaked thread is bounded in number by the download concurrency limit
/// (`MAX_PULL_CONNECTIONS` for the chunked path, one for the single-stream
/// path) and is reclaimed by the OS once the underlying connection is
/// eventually torn down, so this trades an unbounded hang for a small,
/// bounded resource cost -- an acceptable trade for a downloader.
struct StallGuardedReader {
    receiver: mpsc::Receiver<io::Result<Vec<u8>>>,
    stall_timeout: Duration,
    /// Bytes already received from the background thread but not yet
    /// returned to the caller, because the caller's `buf` was smaller than
    /// the chunk that arrived. `Read::read` is allowed to return fewer bytes
    /// than `buf.len()`, but must never drop bytes it already has.
    pending: VecDeque<u8>,
    /// Set once EOF, an error, or a disconnect has been observed and
    /// reported, so a `Read` contract-following caller that calls `read`
    /// again afterward gets a clean `Ok(0)` instead of hanging on a closed
    /// channel.
    finished: bool,
}

impl StallGuardedReader {
    fn new(mut reader: Box<dyn Read + Send>, stall_timeout: Duration) -> Self {
        let (sender, receiver) = mpsc::sync_channel::<io::Result<Vec<u8>>>(1);
        std::thread::spawn(move || {
            let mut buffer = vec![0_u8; DOWNLOAD_BUFFER_BYTES];
            loop {
                let (message, stop) = match reader.read(&mut buffer) {
                    Ok(0) => (Ok(Vec::new()), true),
                    Ok(read) => (Ok(buffer[..read].to_vec()), false),
                    Err(error) => (Err(error), true),
                };
                if sender.send(message).is_err() || stop {
                    // Either the foreground gave up (dropped the receiver --
                    // this attempt was abandoned) or this was the last
                    // message (EOF/error); either way, stop reading.
                    return;
                }
            }
        });
        Self {
            receiver,
            stall_timeout,
            pending: VecDeque::new(),
            finished: false,
        }
    }
}

impl Read for StallGuardedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.pending.is_empty() {
            let len = self.pending.len().min(buf.len());
            for slot in &mut buf[..len] {
                *slot = self.pending.pop_front().expect("checked non-empty above");
            }
            return Ok(len);
        }
        if self.finished {
            return Ok(0);
        }
        match self.receiver.recv_timeout(self.stall_timeout) {
            Ok(Ok(chunk)) if chunk.is_empty() => {
                self.finished = true;
                Ok(0)
            }
            Ok(Ok(chunk)) => {
                let len = chunk.len().min(buf.len());
                buf[..len].copy_from_slice(&chunk[..len]);
                self.pending.extend(&chunk[len..]);
                Ok(len)
            }
            Ok(Err(error)) => {
                self.finished = true;
                Err(error)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "no data received from the download source within {stall_timeout:?}",
                    stall_timeout = self.stall_timeout
                ),
            )),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.finished = true;
                Ok(0)
            }
        }
    }
}

/// Shared by the model-pack and backend-pack ([`super::backend_download::download_backend_file`])
/// stream-to-file loops: turns the stall-guard's `TimedOut` read error into
/// the retryable `PullError::Http` variant `is_retryable_download_error`
/// recognizes, everything else into a plain `Io` error. Takes the URL
/// directly rather than a whole `&PullTarget` so both callers can share it.
pub(super) fn map_download_read_error(url: &str, path: &Path, source: io::Error) -> PullError {
    if source.kind() == io::ErrorKind::TimedOut {
        return PullError::Http {
            url: url.to_string(),
            message: format!("download stalled while reading response body: {source}"),
        };
    }
    PullError::Io {
        path: path.to_path_buf(),
        source,
    }
}

const DOWNLOAD_MAX_REDIRECTS: usize = 10;

impl HttpDownloadClient {
    pub(super) fn new() -> Result<Self, PullError> {
        // The downloader follows redirects manually (see `open`) so it can route
        // the Hugging Face CDN hop through the mirror; hence a no-redirect client.
        let client = http::blocking_client_no_redirect(HTTP_CONNECT_TIMEOUT).map_err(|source| {
            PullError::Http {
                url: "<client>".to_string(),
                message: http::error_message(&source),
            }
        })?;
        Ok(Self {
            client,
            hf_token: hf_token_from_env(),
            modelscope_token: normalize_download_token(
                std::env::var("OPENASR_MODELSCOPE_TOKEN").ok(),
            ),
        })
    }
}

/// Env var names carrying an optional Hugging Face access token, in precedence
/// order: the OpenASR-specific var the desktop app injects at daemon launch first,
/// then the two standard HF client vars so a token already in the user's
/// environment is picked up. First non-empty wins.
const HF_TOKEN_ENV_VARS: &[&str] = &["OPENASR_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"];

/// Optional Hugging Face access token from the environment (see
/// [`HF_TOKEN_ENV_VARS`]), trimmed; `None` when unset or empty. The desktop app
/// injects it so model pulls can authenticate under shared-IP rate limits. Never
/// read on any fail-closed local path, and only ever attached to a direct
/// huggingface.co request (see [`hf_token_allowed_for_host`]): an unset var simply
/// means anonymous HF downloads. Other origins never receive this credential.
fn hf_token_from_env() -> Option<String> {
    HF_TOKEN_ENV_VARS
        .iter()
        .find_map(|var| normalize_download_token(std::env::var(var).ok()))
}

/// Trim a raw token value and drop it if empty. Extracted so the selection logic is
/// unit-testable without mutating process-global environment variables.
pub(super) fn normalize_download_token(value: Option<String>) -> Option<String> {
    value
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Whether the optional HF bearer token may be attached to a request to `host`.
/// Restricted to `huggingface.co` (the direct source) so the credential never
/// reaches a CDN, mirror, the weights.openasr.org worker, or an
/// attacker-controlled redirect target.
pub(super) fn hf_token_allowed_for_host(host: Option<&str>) -> bool {
    host == Some("huggingface.co")
}

/// The replica serves private packs at this exact HTTPS origin. CDN redirects
/// carry their own signed authorization and must never inherit the hub token.
pub(super) fn modelscope_token_allowed(initial: &str, current: &str) -> bool {
    initial == current && current.starts_with("https://www.modelscope.cn/models/openasr/")
}

impl DownloadClient for HttpDownloadClient {
    fn open(&mut self, url: &str, range: Option<ByteRange>) -> Result<DownloadResponse, PullError> {
        let mut current = url.to_string();
        let mut redirect_cookies: Vec<RedirectCookie> = Vec::new();
        for _ in 0..=DOWNLOAD_MAX_REDIRECTS {
            let current_host = redirect_url_host(&current);
            let mut request = self
                .client
                .get(current.as_str())
                .header(reqwest::header::USER_AGENT, DOWNLOAD_USER_AGENT);
            // Attach the optional HF token ONLY to huggingface.co -- never to the
            // CDN or mirror host a redirect points at, so the bearer credential
            // can't leak across origins (same scoping as redirect cookies below).
            if let Some(token) = self.hf_token.as_deref()
                && hf_token_allowed_for_host(current_host.as_deref())
            {
                request = request.bearer_auth(token);
            } else if let Some(token) = self.modelscope_token.as_deref()
                && modelscope_token_allowed(url, &current)
            {
                request = request.bearer_auth(token);
            }
            // Only replay cookies the same host set: a cookie from huggingface.co
            // must not follow a redirect to a CDN or attacker host.
            if let Some(host) = current_host.as_deref() {
                let scoped = cookies_for_host(&redirect_cookies, host);
                if !scoped.is_empty() {
                    request = request.header(reqwest::header::COOKIE, scoped.join("; "));
                }
            }
            if let Some(range) = range {
                request = request.header(reqwest::header::RANGE, range.header_value());
            }
            let response = request.send().map_err(|source| PullError::Http {
                url: url.to_string(),
                message: http::error_message(&source),
            })?;
            let status = response.status();
            if status.is_redirection()
                && let Some(location) = response
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|value| value.to_str().ok())
            {
                if let Some(host) = current_host.as_deref() {
                    capture_redirect_cookies(response.headers(), host, &mut redirect_cookies);
                }
                current = resolve_redirect_location(&current, location)?;
                continue;
            }

            let status = status.as_u16();
            let content_length = response.content_length();
            let etag = response
                .headers()
                .get(reqwest::header::ETAG)
                .and_then(|value| value.to_str().ok())
                .map(ToOwned::to_owned);
            let content_range = response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|value| value.to_str().ok())
                .map(ToOwned::to_owned);
            return Ok(DownloadResponse {
                status,
                content_length,
                content_range,
                etag,
                // `blocking_client_no_redirect` deliberately sets no total
                // request timeout (see its doc comment), so a single `read`
                // on this response body could otherwise hang indefinitely on
                // a connection that goes silently dead without an error or
                // EOF. `StallGuardedReader` bounds that per-read wait.
                reader: Box::new(StallGuardedReader::new(
                    Box::new(response),
                    HTTP_STALL_TIMEOUT,
                )),
            });
        }
        Err(PullError::Http {
            url: url.to_string(),
            message: format!("exceeded {DOWNLOAD_MAX_REDIRECTS} redirects while downloading"),
        })
    }
}

/// Resolve a (possibly relative) `Location` header against the URL it came from.
/// If the selected source is an HF mirror, keep known HF CDN hops on that same
/// mirror endpoint.
pub(super) fn resolve_redirect_location(
    current: &str,
    location: &str,
) -> Result<String, PullError> {
    let resolved = reqwest::Url::parse(current)
        .and_then(|base| base.join(location))
        .map_err(|source| PullError::Http {
            url: current.to_string(),
            message: format!("invalid redirect location '{location}': {source}"),
        })?;
    let endpoint = mirror_endpoint_for_current_url(current);
    let target =
        http::apply_hf_mirror_redirect_with_endpoint(resolved.as_str(), endpoint.as_deref());
    // The initial URL is https-checked before download; redirect targets were
    // not, so a 30x to http:// would silently downgrade the transfer to
    // cleartext. Enforce https on every hop.
    ensure_https_url(&target)?;
    Ok(target)
}

/// A redirect-set cookie scoped to the host that set it. Cookies are host
/// specific (RFC 6265): replaying a cookie set by `huggingface.co` to a CDN or
/// an attacker-controlled redirect host would leak session/auth state across
/// origins, so the jar records the setting host and only the matching host's
/// cookies are sent back (see `cookies_for_host`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RedirectCookie {
    pub(super) host: String,
    pub(super) cookie: String,
}

/// Host of a URL, lowercased, for cookie scoping. `None` when the URL does not
/// parse or carries no host (such URLs never receive cookies).
fn redirect_url_host(url: &str) -> Option<String> {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|parsed| parsed.host_str().map(str::to_ascii_lowercase))
}

/// The `name=value` cookies previously set by `host`, in jar order — the only
/// cookies allowed onto a request to that host.
pub(super) fn cookies_for_host<'a>(jar: &'a [RedirectCookie], host: &str) -> Vec<&'a str> {
    jar.iter()
        .filter(|entry| entry.host == host)
        .map(|entry| entry.cookie.as_str())
        .collect()
}

pub(super) fn capture_redirect_cookies(
    headers: &reqwest::header::HeaderMap,
    host: &str,
    jar: &mut Vec<RedirectCookie>,
) {
    for value in headers.get_all(reqwest::header::SET_COOKIE) {
        let Ok(raw) = value.to_str() else {
            continue;
        };
        let Some(cookie) = raw.split(';').next().map(str::trim).filter(|value| {
            let Some((name, cookie_value)) = value.split_once('=') else {
                return false;
            };
            !name.trim().is_empty() && !cookie_value.trim().is_empty()
        }) else {
            continue;
        };
        let name = cookie
            .split_once('=')
            .map(|(name, _)| name)
            .unwrap_or(cookie);
        // Dedup by (host, name): a later Set-Cookie for the same name on the
        // same host replaces the earlier value.
        if let Some(existing) = jar.iter_mut().find(|entry| {
            entry.host == host && entry.cookie.split_once('=').map(|(n, _)| n) == Some(name)
        }) {
            existing.cookie.clear();
            existing.cookie.push_str(cookie);
        } else {
            jar.push(RedirectCookie {
                host: host.to_string(),
                cookie: cookie.to_string(),
            });
        }
    }
}

pub(super) fn mirror_endpoint_for_current_url(current: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(current).ok()?;
    let host = parsed.host_str()?;
    // Sources whose downstream CDN 302 must be followed VERBATIM (no host swap):
    // - huggingface.co / modelscope.cn: the direct sources, whose Xet redirect is
    //   already on a reachable host.
    // - weights.openasr.org: the first-party worker transparently passes the 302
    //   through to Xet (`us.aws.cdn.hf.co`), which the worker does NOT re-serve;
    //   rewriting the redirect back onto the worker would 404. Behaves exactly like
    //   the direct Hf source here.
    if matches!(
        host,
        "huggingface.co"
            | "modelscope.cn"
            | "www.modelscope.cn"
            | "weights.openasr.org"
            | "weights.openasr.cn"
    ) {
        return None;
    }
    Some(format!("{}://{}", parsed.scheme(), host))
}
