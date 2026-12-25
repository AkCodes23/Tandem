use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, PoisonError, RwLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::{Result, TandemError};
use crate::json::json_escape;

use super::agents;
use super::engine_loop::{STATUS_OK, STATUS_SLOW};
use super::request::parse_completion_request;
use super::response::{self, Chat, Output, write_error, write_json_response};
use super::wire::{HttpRequest, drain_and_close, read_http_request};

pub use super::chat::ChatMessage;
pub use super::request::CompletionRequest;
pub use super::wire::ApiKey;

const ACCEPT_RETRY_MS: u64 = 25;
const SHUTDOWN_WAKE_MS: u64 = 1000;
const FULL_WRITE_TIMEOUT_MS: u64 = 500;
const MAX_REFUSING_THREADS: usize = 16;
const DEFAULT_MAX_DEADLINE_MS: u64 = 600_000;
const BAD_REQUEST: (u16, &str) = (400, "Bad Request");
const INVALID: &str = "invalid_request_error";

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub max_connections: usize,
    pub header_timeout: Duration,
    pub read_timeout: Duration,
    pub idle_timeout: Duration,
    pub write_timeout: Duration,
    pub max_deadline_ms: u64,
    pub api_key: Option<ApiKey>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:18080".to_string(),
            max_connections: 64,
            header_timeout: Duration::from_secs(5),
            read_timeout: Duration::from_secs(15),
            idle_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(15),
            max_deadline_ms: DEFAULT_MAX_DEADLINE_MS,
            api_key: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    Token {
        text: String,
        token_id: u32,
        is_marker: bool,
    },
    Stopped {
        text: String,
    },
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Rejected {
        retry_after_ms: u64,
        reason: String,
    },
    Invalid {
        reason: String,
    },
    Error {
        message: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HealthSnapshot {
    /// KV blocks held by live sequences right now. Zero once every request has been released.
    pub active_kv_blocks: usize,
    /// Prompt rows the engine has run. A prefix hit shows up as rows not run.
    pub prefill_rows: u64,
    /// Decode rows the engine has run.
    pub decode_rows: u64,
    pub forward_us: u64,
    pub step_us: u64,
    /// Most sequences ever carried by a single forward pass.
    pub peak_batch_seqs: usize,
    pub preemptions: u64,
    pub status: String,
    pub active: usize,
    pub queued: usize,
    pub kv_utilization_pct: f64,
    pub prefix_hit_rate_pct: f64,
    pub slowdown: f64,
    pub drafted_rows: u64,
    pub accepted_rows: u64,
    pub failed_drafts: u64,
    pub grammar_waits: u64,
    pub prompt_restored_blocks: u64,
    pub prompt_saved_blocks: u64,
    pub prompt_refused_files: u64,
    pub prompt_files_of_other_settings: u64,
    pub prompt_failed_writes: u64,
    pub prompt_failed_deletes: u64,
}

#[derive(Clone, Default)]
pub struct SharedState {
    health: Arc<RwLock<HealthSnapshot>>,
    models: Arc<RwLock<Vec<ModelEntry>>>,
    prompt_tokens: Arc<RwLock<HashMap<u64, usize>>>,
}

impl SharedState {
    pub fn set_health(&self, snapshot: HealthSnapshot) {
        *self.health.write().unwrap_or_else(PoisonError::into_inner) = snapshot;
    }

    pub fn health(&self) -> HealthSnapshot {
        self.health.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub fn set_models(&self, models: Vec<ModelEntry>) {
        *self.models.write().unwrap_or_else(PoisonError::into_inner) = models;
    }

    pub fn models(&self) -> Vec<ModelEntry> {
        self.models.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub fn record_prompt_tokens(&self, req_id: u64, tokens: usize) {
        self.prompt_tokens.write().unwrap_or_else(PoisonError::into_inner).insert(req_id, tokens);
    }

    pub fn remove_prompt_tokens(&self, req_id: u64) {
        self.prompt_tokens.write().unwrap_or_else(PoisonError::into_inner).remove(&req_id);
    }

    pub fn prompt_tokens(&self, req_id: u64) -> Option<usize> {
        self.prompt_tokens.read().unwrap_or_else(PoisonError::into_inner).get(&req_id).copied()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    pub id: String,
    pub owned_by: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectInfo {
    Overloaded { retry_after_ms: u64, reason: String },
    Invalid { reason: String },
    TooLong { reason: String },
    Unavailable { reason: String },
}

pub struct SubmissionHandle {
    pub req_id: u64,
    pub events: mpsc::Receiver<StreamEvent>,
}

pub enum EngineCommand {
    Submit {
        request: CompletionRequest,
        events_tx: mpsc::Sender<StreamEvent>,
        reply_tx: mpsc::Sender<std::result::Result<u64, RejectInfo>>,
    },
    Cancel {
        req_id: u64,
    },
    CountTokens {
        request: CompletionRequest,
        reply_tx: mpsc::Sender<std::result::Result<usize, RejectInfo>>,
    },
    Health {
        reply_tx: mpsc::Sender<HealthSnapshot>,
    },
    ListModels {
        reply_tx: mpsc::Sender<Vec<ModelEntry>>,
    },
    Shutdown,
}

pub trait EngineBackend: Send + Sync + 'static {
    fn submit(&self, request: CompletionRequest) -> std::result::Result<SubmissionHandle, RejectInfo>;
    fn cancel(&self, req_id: u64);
    fn health(&self) -> HealthSnapshot;
    fn models(&self) -> Vec<ModelEntry>;
    fn count_tokens(&self, _request: CompletionRequest) -> std::result::Result<usize, RejectInfo> {
        Err(RejectInfo::Unavailable { reason: "this server cannot count tokens".to_string() })
    }
    fn prompt_tokens(&self, _req_id: u64) -> Option<usize> {
        None
    }
}

/// Adapts an `mpsc::Sender<EngineCommand>` (owned by the single-threaded CUDA
/// `InferenceEngine` loop) to `EngineBackend`.
#[derive(Clone)]
pub struct ChannelBackend {
    tx: mpsc::Sender<EngineCommand>,
    reply_timeout: Duration,
    shared: Option<SharedState>,
}

impl ChannelBackend {
    pub fn new(tx: mpsc::Sender<EngineCommand>) -> Self {
        Self {
            tx,
            reply_timeout: Duration::from_secs(10),
            shared: None,
        }
    }

    pub fn with_timeout(tx: mpsc::Sender<EngineCommand>, reply_timeout: Duration) -> Self {
        Self { tx, reply_timeout, shared: None }
    }

    pub fn with_shared(mut self, shared: SharedState) -> Self {
        self.shared = Some(shared);
        self
    }
}

impl EngineBackend for ChannelBackend {
    fn submit(&self, request: CompletionRequest) -> std::result::Result<SubmissionHandle, RejectInfo> {
        let (events_tx, events_rx) = mpsc::channel();
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(EngineCommand::Submit {
                request,
                events_tx,
                reply_tx,
            })
            .map_err(|_| RejectInfo::Unavailable {
                reason: "engine command channel closed".to_string(),
            })?;
        match reply_rx.recv_timeout(self.reply_timeout) {
            Ok(Ok(req_id)) => Ok(SubmissionHandle {
                req_id,
                events: events_rx,
            }),
            Ok(Err(reject)) => Err(reject),
            Err(mpsc::RecvTimeoutError::Timeout) => Err(RejectInfo::Unavailable {
                reason: "engine submission timed out".to_string(),
            }),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(RejectInfo::Unavailable {
                reason: "the engine has stopped".to_string(),
            }),
        }
    }

    fn cancel(&self, req_id: u64) {
        let _ = self.tx.send(EngineCommand::Cancel { req_id });
    }

    fn health(&self) -> HealthSnapshot {
        if let Some(shared) = &self.shared {
            let snap = shared.health();
            if !snap.status.is_empty() {
                return snap;
            }
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        if self.tx.send(EngineCommand::Health { reply_tx }).is_err() {
            return HealthSnapshot {
                status: "unavailable".to_string(),
                active: 0,
                queued: 0,
                kv_utilization_pct: 0.0,
                prefix_hit_rate_pct: 0.0,
                ..HealthSnapshot::default()
            };
        }
        reply_rx
            .recv_timeout(self.reply_timeout)
            .unwrap_or(HealthSnapshot {
                status: "timeout".to_string(),
                active: 0,
                queued: 0,
                kv_utilization_pct: 0.0,
                prefix_hit_rate_pct: 0.0,
                ..HealthSnapshot::default()
            })
    }

    fn models(&self) -> Vec<ModelEntry> {
        if let Some(shared) = &self.shared {
            let models = shared.models();
            if !models.is_empty() {
                return models;
            }
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        if self.tx.send(EngineCommand::ListModels { reply_tx }).is_err() {
            return Vec::new();
        }
        reply_rx.recv_timeout(self.reply_timeout).unwrap_or_default()
    }

    fn count_tokens(&self, request: CompletionRequest) -> std::result::Result<usize, RejectInfo> {
        let gone = || RejectInfo::Unavailable { reason: "the engine has stopped".to_string() };
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx.send(EngineCommand::CountTokens { request, reply_tx }).map_err(|_| gone())?;
        reply_rx.recv_timeout(self.reply_timeout).map_err(|_| gone())?
    }

    fn prompt_tokens(&self, req_id: u64) -> Option<usize> {
        self.shared.as_ref().and_then(|shared| shared.prompt_tokens(req_id))
    }
}

pub struct HttpServer {
    local_addr: String,
    socket_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_handle: Option<JoinHandle<()>>,
}

impl HttpServer {
    pub fn start(config: ServerConfig, backend: Arc<dyn EngineBackend>) -> Result<Self> {
        let addresses = served_addresses(&config)?;
        let listener = TcpListener::bind(&addresses[..]).map_err(|err| {
            TandemError::invalid_input(
                "HttpServer::start",
                format!("failed to bind '{}': {err}", config.bind_addr),
            )
        })?;
        Self::start_with_listener(config, listener, backend)
    }

    pub fn start_with_listener(
        config: ServerConfig,
        listener: TcpListener,
        backend: Arc<dyn EngineBackend>,
    ) -> Result<Self> {
        if config.max_connections == 0 {
            return Err(TandemError::invalid_input(
                "HttpServer::start",
                "max_connections must be >= 1",
            ));
        }
        let local_addr = listener.local_addr().map_err(|err| {
            TandemError::invalid_input(
                "HttpServer::start",
                format!("failed to read the bound address: {err}"),
            )
        })?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_loop = Arc::clone(&shutdown);

        let accept_handle = thread::Builder::new()
            .name("tandem-http-accept".to_string())
            .spawn(move || {
                accept_loop(&listener, &Arc::new(config), &backend, &shutdown_loop);
            })
            .map_err(|err| {
                TandemError::invalid_input(
                    "HttpServer::start",
                    format!("failed to spawn accept thread: {err}"),
                )
            })?;

        Ok(Self {
            local_addr: local_addr.to_string(),
            socket_addr: local_addr,
            shutdown,
            accept_handle: Some(accept_handle),
        })
    }

    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let Some(handle) = self.accept_handle.take() else {
            return;
        };
        let wake = Duration::from_millis(SHUTDOWN_WAKE_MS);
        if TcpStream::connect_timeout(&loopback_for(self.socket_addr), wake).is_ok() {
            let _ = handle.join();
        }
    }
}

pub fn served_addresses(config: &ServerConfig) -> Result<Vec<SocketAddr>> {
    let invalid = |reason: String| TandemError::invalid_input("HttpServer::start", reason);
    let addresses: Vec<SocketAddr> = config
        .bind_addr
        .to_socket_addrs()
        .map_err(|err| invalid(format!("cannot resolve '{}': {err}", config.bind_addr)))?
        .collect();
    let is_exposed = addresses.iter().any(|address| !address.ip().is_loopback());
    match is_exposed && config.api_key.is_none() {
        true => Err(invalid(format!(
            "'{}' is reachable from other machines, so an API key is required (--api-key or TANDEM_API_KEY)",
            config.bind_addr
        ))),
        false => Ok(addresses),
    }
}

fn loopback_for(addr: SocketAddr) -> SocketAddr {
    let ip = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    SocketAddr::new(ip, addr.port())
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct Slot(Arc<AtomicUsize>);

impl Slot {
    fn claim(active: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let slot = Self(Arc::clone(active));
        (active.fetch_add(1, Ordering::AcqRel) < limit).then_some(slot)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn accept_loop(
    listener: &TcpListener,
    config: &Arc<ServerConfig>,
    backend: &Arc<dyn EngineBackend>,
    shutdown: &Arc<AtomicBool>,
) {
    let active = Arc::new(AtomicUsize::new(0));
    let refusing = Arc::new(AtomicUsize::new(0));
    while !shutdown.load(Ordering::Acquire) {
        let Ok((stream, _peer)) = listener.accept() else {
            thread::sleep(Duration::from_millis(ACCEPT_RETRY_MS));
            continue;
        };
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let _ = stream.set_nonblocking(false);
        let Some(slot) = Slot::claim(&active, config.max_connections) else {
            if let Some(slot) = Slot::claim(&refusing, MAX_REFUSING_THREADS) {
                refuse_connection(stream, slot, config.write_timeout);
            }
            continue;
        };
        let (config, backend, shutdown) = (Arc::clone(config), Arc::clone(backend), Arc::clone(shutdown));
        let worker = thread::Builder::new().name("tandem-http-worker".to_string());
        let _ = worker.spawn(move || {
            let _ = stream.set_write_timeout(Some(config.write_timeout));
            let _ = stream.set_nodelay(true);
            let _slot = slot;
            handle_client(stream, &config, backend, shutdown);
        });
    }
}

fn refuse_connection(mut stream: TcpStream, slot: Slot, write_timeout: Duration) {
    let worker = thread::Builder::new().name("tandem-http-refusal".to_string());
    let _ = worker.spawn(move || {
        let _slot = slot;
        let _ = stream.set_write_timeout(Some(write_timeout.min(Duration::from_millis(FULL_WRITE_TIMEOUT_MS))));
        let _ = write_error(
            &mut stream,
            (503, "Service Unavailable"),
            "overloaded_error",
            "connection_limit",
            "server connection limit reached",
        );
        drain_and_close(&mut stream);
    });
}

fn handle_client(
    mut stream: TcpStream,
    config: &ServerConfig,
    backend: Arc<dyn EngineBackend>,
    shutdown: Arc<AtomicBool>,
) {
    match read_http_request(&stream, config) {
        Ok(request) => answer(&mut stream, &request, config, backend, shutdown),
        Err(refusal) => {
            let _ = write_wire_error(&mut stream, &refusal);
            drain_and_close(&mut stream);
        }
    }
}

fn write_wire_error(writer: &mut TcpStream, refusal: &super::wire::Refusal) -> std::io::Result<()> {
    let (status, phrase) = refusal.status;
    let is_messages = refusal.path.starts_with("/v1/messages");
    if is_messages && matches!(status, 401 | 403 | 408 | 413 | 431) {
        let kind = match status {
            401 => "authentication_error",
            403 => "permission_error",
            413 => "request_too_large",
            _ => "invalid_request_error",
        };
        let body = format!(
            r#"{{"type":"error","error":{{"type":"{kind}","message":"{}"}}}}"#,
            json_escape(&refusal.message)
        );
        let challenge = [("WWW-Authenticate", "Bearer")];
        let headers: &[(&str, &str)] = if status == 401 { &challenge } else { &[] };
        return write_json_response(writer, status, phrase, headers, &body);
    }
    write_error(writer, refusal.status, INVALID, refusal.code, &refusal.message)
}

fn answer(
    writer: &mut TcpStream,
    request: &HttpRequest,
    config: &ServerConfig,
    backend: Arc<dyn EngineBackend>,
    shutdown: Arc<AtomicBool>,
) {
    let _ = match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => {
            let health = backend.health();
            let is_up = [STATUS_OK, STATUS_SLOW].contains(&health.status.as_str());
            let (code, reason) = if is_up { (200, "OK") } else { (503, "Service Unavailable") };
            let body = match request.is_authorized {
                true => health_body(&health),
                false => format!(r#"{{"status":"{}"}}"#, json_escape(&health.status)),
            };
            write_json_response(writer, code, reason, &[], &body)
        }
        ("GET", "/v1/models") => write_json_response(writer, 200, "OK", &[], &models_body(&backend.models())),
        ("POST", "/v1/chat/completions") => complete_chat(writer, &request.body, config, backend, shutdown),
        ("POST", path) if agents::is_route(path) => {
            let server = agents::Server { backend, shutdown, max_deadline_ms: config.max_deadline_ms };
            agents::answer(writer, path, &request.body, server)
        }
        (_, path) if matches!(path, "/health" | "/v1/models" | "/v1/chat/completions") || agents::is_route(path) => {
            write_error(writer, (405, "Method Not Allowed"), INVALID, "method_not_allowed", "method not allowed")
        }
        _ => write_error(writer, (404, "Not Found"), INVALID, "not_found", "route not found"),
    };
}

fn health_body(snap: &HealthSnapshot) -> String {
    format!(
        r#"{{"status":"{}","active":{},"queued":{},"kv_utilization_pct":{:.2},"prefix_hit_rate_pct":{:.2},"active_kv_blocks":{},"prefill_rows":{},"decode_rows":{},"forward_us":{},"step_us":{},"peak_batch_seqs":{},"preemptions":{},"slowdown":{:.2},"drafted_rows":{},"accepted_rows":{},"failed_drafts":{},"grammar_waits":{},"prompt_restored_blocks":{},"prompt_saved_blocks":{},"prompt_refused_files":{},"prompt_files_of_other_settings":{},"prompt_failed_writes":{},"prompt_failed_deletes":{}}}"#,
        json_escape(&snap.status),
        snap.active,
        snap.queued,
        snap.kv_utilization_pct,
        snap.prefix_hit_rate_pct,
        snap.active_kv_blocks,
        snap.prefill_rows,
        snap.decode_rows,
        snap.forward_us,
        snap.step_us,
        snap.peak_batch_seqs,
        snap.preemptions,
        snap.slowdown,
        snap.drafted_rows,
        snap.accepted_rows,
        snap.failed_drafts,
        snap.grammar_waits,
        snap.prompt_restored_blocks,
        snap.prompt_saved_blocks,
        snap.prompt_refused_files,
        snap.prompt_files_of_other_settings,
        snap.prompt_failed_writes,
        snap.prompt_failed_deletes
    )
}

fn models_body(models: &[ModelEntry]) -> String {
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs());
    let items: Vec<String> = models
        .iter()
        .map(|model| {
            format!(
                r#"{{"id":"{}","object":"model","created":{created},"owned_by":"{}"}}"#,
                json_escape(&model.id),
                json_escape(&model.owned_by)
            )
        })
        .collect();
    format!(r#"{{"object":"list","data":[{}]}}"#, items.join(","))
}

fn complete_chat(
    writer: &mut TcpStream,
    body: &[u8],
    config: &ServerConfig,
    backend: Arc<dyn EngineBackend>,
    shutdown: Arc<AtomicBool>,
) -> std::io::Result<()> {
    let Ok(body) = std::str::from_utf8(body) else {
        return write_error(writer, BAD_REQUEST, INVALID, "invalid_utf8", "request body must be valid UTF-8");
    };
    let request = match parse_completion_request(body, config.max_deadline_ms) {
        Ok(request) => request,
        Err(reason) => return write_error(writer, BAD_REQUEST, INVALID, "invalid_payload", &reason),
    };
    let (model, output) = (request.model.clone(), Output::new(&request.chat));
    let has_role = output.is_parsed();
    let format = |handle: &SubmissionHandle| Chat::new(handle, &model, has_role);
    response::answer(writer, request, output, backend, shutdown, format)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::Mutex;
    use std::time::Instant;

    struct MockBackend {
        cancelled: Arc<Mutex<Vec<u64>>>,
        next_id: AtomicUsize,
        reject_tight_deadline: bool,
    }

    impl EngineBackend for MockBackend {
        fn submit(
            &self,
            request: CompletionRequest,
        ) -> std::result::Result<SubmissionHandle, RejectInfo> {
            if self.reject_tight_deadline && request.deadline_ms.is_some_and(|d| d <= 5) {
                return Err(RejectInfo::Overloaded {
                    retry_after_ms: 250,
                    reason: "deadline exceeded".to_string(),
                });
            }
            let req_id = self.next_id.fetch_add(1, Ordering::AcqRel) as u64 + 1;
            let (tx, rx) = mpsc::channel();
            let slow_stream = request.prompt.as_deref() == Some("SLOW_CANCEL");
            thread::spawn(move || {
                if slow_stream {
                    for i in 0..200 {
                        if tx
                            .send(StreamEvent::Token {
                                text: format!("tok{i} "),
                                token_id: i,
                                is_marker: false,
                            })
                            .is_err()
                        {
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    let _ = tx.send(StreamEvent::Done {
                        finish_reason: "stop",
                        prompt_tokens: 4,
                        completion_tokens: 200,
                    });
                } else {
                    for (i, w) in ["Hello", ", ", "world", "!"].iter().enumerate() {
                        let _ = tx.send(StreamEvent::Token {
                            text: (*w).to_string(),
                            token_id: i as u32,
                            is_marker: false,
                        });
                    }
                    let _ = tx.send(StreamEvent::Done {
                        finish_reason: "stop",
                        prompt_tokens: 5,
                        completion_tokens: 4,
                    });
                }
            });
            Ok(SubmissionHandle { req_id, events: rx })
        }

        fn cancel(&self, req_id: u64) {
            self.cancelled.lock().unwrap().push(req_id);
        }

        fn health(&self) -> HealthSnapshot {
            HealthSnapshot {
                status: "ok".to_string(),
                active: 2,
                queued: 1,
                kv_utilization_pct: 37.5,
                prefix_hit_rate_pct: 96.2,
                ..HealthSnapshot::default()
            }
        }

        fn models(&self) -> Vec<ModelEntry> {
            vec![ModelEntry {
                id: "tandem-test".to_string(),
                owned_by: "tandem".to_string(),
            }]
        }
    }

    struct SlowCard;

    impl EngineBackend for SlowCard {
        fn submit(&self, _: CompletionRequest) -> std::result::Result<SubmissionHandle, RejectInfo> {
            Err(RejectInfo::TooLong { reason: "prompt is too long: 9 tokens > 8 maximum".to_string() })
        }

        fn cancel(&self, _: u64) {}

        fn health(&self) -> HealthSnapshot {
            HealthSnapshot { status: STATUS_SLOW.to_string(), slowdown: 5.25, ..HealthSnapshot::default() }
        }

        fn models(&self) -> Vec<ModelEntry> {
            Vec::new()
        }
    }

    #[test]
    fn a_full_context_is_reported_with_the_code_that_agents_know() {
        let config = ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..ServerConfig::default() };
        let server = HttpServer::start(config, Arc::new(SlowCard)).unwrap();
        for stream in [true, false] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#);
            let head = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}", body.len());
            let answer = http_request(&server.local_addr().to_string(), &format!("{head}\r\n\r\n{body}"));
            assert!(answer.starts_with("HTTP/1.1 400 "), "{answer}");
            assert!(answer.contains(r#""code":"context_length_exceeded""#), "{answer}");
            assert!(answer.contains(r#""message":"prompt is too long: 9 tokens > 8 maximum""#), "{answer}");
        }
    }

    #[test]
    fn a_slow_card_is_named_and_the_server_still_counts_as_up() {
        let config = ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..ServerConfig::default() };
        let server = HttpServer::start(config, Arc::new(SlowCard)).unwrap();
        let health = http_request(&server.local_addr().to_string(), "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200 OK"), "{health}");
        assert!(health.contains(r#""status":"slow""#) && health.contains(r#""slowdown":5.25"#), "{health}");
    }

    fn http_request(addr: &str, raw: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn a_program_started_during_an_answer_does_not_hold_its_connection() {
        let backend = MockBackend {
            cancelled: Arc::new(Mutex::new(Vec::new())),
            next_id: AtomicUsize::new(0),
            reject_tight_deadline: false,
        };
        let config = ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..ServerConfig::default() };
        let mut server = HttpServer::start(config, Arc::new(backend)).unwrap();
        let body = r#"{"model":"tandem-test","prompt":"SLOW_CANCEL","max_tokens":200,"stream":true}"#;
        let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json";
        let mut client = TcpStream::connect(server.local_addr()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        client.write_all(format!("{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut first = [0u8; 16];
        client.read_exact(&mut first).unwrap();

        let (waiting, args): (&str, &[&str]) =
            if cfg!(windows) { ("ping", &["-n", "5", "127.0.0.1"]) } else { ("sleep", &["4"]) };
        let mut program = std::process::Command::new(waiting)
            .args(args)
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut answer = String::new();
        let end = client.read_to_string(&mut answer);
        let is_running = program.try_wait().unwrap().is_none();
        let _ = program.kill();
        let _ = program.wait();

        assert!(end.is_ok(), "{end:?}");
        assert!(answer.contains("data: [DONE]"));
        assert!(is_running, "the connection closed only when the other program ended");
        server.shutdown();
    }

    #[test]
    fn loopback_http_routes_sse_429_and_disconnect_cancel() {
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend {
            cancelled: Arc::clone(&cancelled),
            next_id: AtomicUsize::new(0),
            reject_tight_deadline: true,
        });
        let mut server = HttpServer::start(
            ServerConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                ..ServerConfig::default()
            },
            backend,
        )
        .unwrap();
        let addr = server.local_addr().to_string();

        // GET /health
        let health = http_request(
            &addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"prefix_hit_rate_pct\":96.20"));
        assert!(health.contains("\"kv_utilization_pct\":37.50"));

        // GET /v1/models
        let models = http_request(
            &addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(models.starts_with("HTTP/1.1 200 OK"));
        assert!(models.contains("\"id\":\"tandem-test\""));

        // Non-streaming POST /v1/chat/completions
        let body = r#"{"model":"tandem-test","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":false}"#;
        let non_stream = http_request(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        );
        assert!(non_stream.starts_with("HTTP/1.1 200 OK"));
        assert!(non_stream.contains("\"content\":\"Hello, world!\""));
        assert!(non_stream.contains("\"completion_tokens\":4"));

        // Streaming SSE POST /v1/chat/completions
        let sse_body = r#"{"model":"tandem-test","prompt":"hi","max_tokens":16,"stream":true}"#;
        let sse = http_request(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{sse_body}",
                sse_body.len()
            ),
        );
        assert!(sse.starts_with("HTTP/1.1 200 OK"));
        assert!(sse.contains("Content-Type: text/event-stream"));
        assert!(sse.contains("\"delta\":{\"content\":\"Hello\"}"));
        assert!(sse.contains("data: [DONE]\n\n"));

        // Tight-deadline 429 Too Many Requests
        let rej_body = r#"{"model":"tandem-test","prompt":"hi","max_tokens":16,"deadline_ms":1}"#;
        let rej = http_request(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{rej_body}",
                rej_body.len()
            ),
        );
        assert!(rej.starts_with("HTTP/1.1 429 Too Many Requests"));
        assert!(rej.contains("Retry-After: 1"));
        assert!(rej.contains("X-Retry-After-Ms: 250"));

        // Client disconnect mid-stream triggers EngineBackend::cancel(req_id)
        let slow_body = r#"{"model":"tandem-test","prompt":"SLOW_CANCEL","max_tokens":200,"stream":true}"#;
        {
            let mut stream = TcpStream::connect(&addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{slow_body}",
                slow_body.len()
            );
            stream.write_all(raw.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut buf = [0u8; 256];
            let read = stream.read(&mut buf).unwrap();
            assert!(read > 0);
            // Drop socket abruptly mid-stream.
        }

        let deadline = Instant::now() + Duration::from_secs(3);
        while cancelled.lock().unwrap().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !cancelled.lock().unwrap().is_empty(),
            "expected abrupt client disconnect to trigger backend cancel"
        );

        server.shutdown();
    }
}
