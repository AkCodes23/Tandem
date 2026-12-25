use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::json::{JsonValue, json_escape};

use super::chat::{ChatOptions, Delta, OutputParser};
use super::engine_loop::FINISH_STOP;
use super::http::{CompletionRequest, EngineBackend, RejectInfo, StreamEvent, SubmissionHandle};

const FINISH_TOOL_CALLS: &str = "tool_calls";
const SSE_RECV_POLL_MS: u64 = 50;
const SSE_KEEPALIVE_MS: u64 = 500;
const PEER_PROBE_MS: u64 = 50;
const MAX_NOTE_BYTES: usize = 1024;
const RELAXED_HEADER: &str = "X-Tandem-Schema-Relaxed";

pub struct Reply<'a> {
    pub writer: &'a mut TcpStream,
    pub handle: SubmissionHandle,
    pub backend: Arc<dyn EngineBackend>,
    pub shutdown: Arc<AtomicBool>,
    pub output: Output,
}

pub trait Format {
    fn start(&mut self) -> String;
    fn delta(&mut self, delta: &Delta) -> String;
    fn alive(&mut self) -> String;
    fn finish(&mut self, finish_reason: &'static str, prompt_tokens: usize, completion_tokens: usize) -> String;
    fn body(&self) -> String;
    fn failed(&mut self, failure: &Failure) -> String;
    fn stopped(&mut self, _text: &str) {}

    fn refuse(writer: &mut TcpStream, failure: &Failure) -> std::io::Result<()> {
        failure.write(writer)
    }
}

pub fn answer<F: Format>(
    writer: &mut TcpStream,
    request: CompletionRequest,
    output: Output,
    backend: Arc<dyn EngineBackend>,
    shutdown: Arc<AtomicBool>,
    format: impl FnOnce(&SubmissionHandle) -> F,
) -> std::io::Result<()> {
    let is_streamed = request.stream;
    let handle = match backend.submit(request) {
        Ok(handle) => handle,
        Err(reject) => return F::refuse(writer, &Failure::from(reject)),
    };
    let format = format(&handle);
    let reply = Reply { writer, handle, backend, shutdown, output };
    match is_streamed {
        true => reply.stream(format),
        false => reply.whole(format),
    }
    Ok(())
}

pub struct Output {
    parser: Option<OutputParser>,
    note: Option<String>,
    holds_calls: bool,
    held: Vec<Delta>,
    stop: Option<String>,
    dropped: usize,
}

impl Output {
    pub fn new(options: &ChatOptions) -> Self {
        let names = options.tools.iter().map(|tool| tool.name.clone()).collect();
        let note = (!options.relaxed.is_empty()).then(|| header_text(&options.relaxed.join("; ")));
        let parser = (!options.is_plain()).then(|| OutputParser::new(names));
        let holds_calls = !options.stop.is_empty();
        Self { parser, note, holds_calls, held: Vec::new(), stop: None, dropped: 0 }
    }

    pub fn parsing(options: &ChatOptions) -> Self {
        let names = options.tools.iter().map(|tool| tool.name.clone()).collect();
        Self { parser: Some(OutputParser::new(names)), ..Self::new(options) }
    }

    pub fn is_parsed(&self) -> bool {
        self.parser.is_some()
    }

    fn push(&mut self, piece: Piece) -> Vec<Delta> {
        let Piece { text, is_marker } = piece;
        let deltas = match &mut self.parser {
            Some(parser) if is_marker => parser.push_marker(&text),
            Some(parser) => parser.push(&text),
            None => vec![Delta::Content(text)],
        };
        self.keep_whole_calls(deltas)
    }

    fn keep_whole_calls(&mut self, deltas: Vec<Delta>) -> Vec<Delta> {
        if !self.holds_calls {
            return deltas;
        }
        let mut out = Vec::new();
        for delta in deltas {
            match delta {
                Delta::CallStart { .. } | Delta::Arguments { .. } => self.held.push(delta),
                text => {
                    out.append(&mut self.held);
                    out.push(text);
                }
            }
        }
        if !self.parser.as_ref().is_some_and(OutputParser::is_mid_call) {
            out.append(&mut self.held);
        }
        out
    }

    fn finish(&mut self) -> Vec<Delta> {
        if self.stop.is_some() && !self.held.is_empty() {
            self.dropped += self.held.iter().filter(|delta| matches!(delta, Delta::CallStart { .. })).count();
            self.held.clear();
        }
        let mut out = std::mem::take(&mut self.held);
        out.extend(self.parser.as_mut().map_or_else(Vec::new, OutputParser::finish));
        out
    }

    fn finish_reason(&self, reason: &'static str) -> &'static str {
        let has_calls = self.parser.as_ref().is_some_and(|parser| parser.calls() > self.dropped);
        if has_calls && reason == FINISH_STOP { FINISH_TOOL_CALLS } else { reason }
    }

    fn headers(&self) -> Vec<(&str, &str)> {
        self.note.iter().map(|note| (RELAXED_HEADER, note.as_str())).collect()
    }
}

fn header_text(text: &str) -> String {
    text.chars().take(MAX_NOTE_BYTES).map(|ch| if matches!(ch, ' '..='~') { ch } else { '?' }).collect()
}

struct Piece {
    text: String,
    is_marker: bool,
}

enum Ended {
    Done { finish_reason: &'static str, prompt_tokens: usize, completion_tokens: usize },
    Failed(Failure),
    Gone,
}

pub struct Failure {
    pub status: u16,
    pub phrase: &'static str,
    kind: &'static str,
    pub code: &'static str,
    pub message: String,
    pub retry_after_ms: Option<u64>,
}

impl From<RejectInfo> for Failure {
    fn from(reject: RejectInfo) -> Self {
        match reject {
            RejectInfo::Overloaded { retry_after_ms, reason } => Self::overloaded(retry_after_ms, reason),
            RejectInfo::Invalid { reason } => Self::invalid(reason),
            RejectInfo::TooLong { reason } => Self { code: "context_length_exceeded", ..Self::invalid(reason) },
            RejectInfo::Unavailable { reason } => Self {
                status: 503,
                phrase: "Service Unavailable",
                code: "engine_unavailable",
                ..Self::internal(reason)
            },
        }
    }
}

impl Failure {
    fn overloaded(retry_after_ms: u64, message: String) -> Self {
        Self {
            status: 429,
            phrase: "Too Many Requests",
            kind: "overloaded_error",
            code: "rate_limit_exceeded",
            message,
            retry_after_ms: Some(retry_after_ms),
        }
    }

    pub fn invalid(message: String) -> Self {
        Self {
            status: 400,
            phrase: "Bad Request",
            kind: "invalid_request_error",
            code: "invalid_request",
            message,
            retry_after_ms: None,
        }
    }

    fn internal(message: String) -> Self {
        Self {
            status: 500,
            phrase: "Internal Server Error",
            kind: "server_error",
            code: "generation_failed",
            message,
            retry_after_ms: None,
        }
    }

    pub fn write(&self, writer: &mut TcpStream) -> std::io::Result<()> {
        let Some(retry_after_ms) = self.retry_after_ms else {
            return write_error(writer, (self.status, self.phrase), self.kind, self.code, &self.message);
        };
        let seconds = retry_after_ms.div_ceil(1000).max(1).to_string();
        let millis = retry_after_ms.to_string();
        let body = format!(
            r#"{{"error":{{"message":"{}","type":"{}","code":"{}","retry_after_ms":{millis}}}}}"#,
            json_escape(&self.message),
            self.kind,
            self.code
        );
        let headers = [("Retry-After", seconds.as_str()), ("X-Retry-After-Ms", millis.as_str())];
        write_json_response(writer, self.status, self.phrase, &headers, &body)
    }

    fn event(&self) -> String {
        let retry = self.retry_after_ms.map_or_else(String::new, |ms| format!(",\"retry_after_ms\":{ms}"));
        format!(
            "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"{}\"{retry}}}}}\n\ndata: [DONE]\n\n",
            json_escape(&self.message),
            self.kind
        )
    }
}

impl Reply<'_> {
    pub fn stream<F: Format>(mut self, mut format: F) {
        let mut headers_sent = false;
        let mut buf = String::with_capacity(512);
        let ensure_started = |headers_sent: &mut bool,
                              writer: &mut TcpStream,
                              output: &Output,
                              format: &mut F,
                              buf: &mut String|
         -> std::io::Result<()> {
            if !*headers_sent {
                write_sse_headers(writer, &output.headers())?;
                *headers_sent = true;
                buf.push_str(&format.start());
            }
            Ok(())
        };
        let flush_buf = |writer: &mut TcpStream, buf: &mut String| -> std::io::Result<()> {
            if buf.is_empty() {
                return Ok(());
            }
            let res = writer.write_all(buf.as_bytes()).and_then(|()| writer.flush());
            buf.clear();
            res
        };
        let ended = self.follow(|reply, event| match event {
            Some(piece) => {
                let deltas = reply.output.push(piece);
                if deltas.is_empty() {
                    return true;
                }
                buf.clear();
                if ensure_started(&mut headers_sent, reply.writer, &reply.output, &mut format, &mut buf).is_err() {
                    return false;
                }
                for delta in &deltas {
                    buf.push_str(&format.delta(delta));
                }
                flush_buf(reply.writer, &mut buf).is_ok()
            }
            None => {
                buf.clear();
                if ensure_started(&mut headers_sent, reply.writer, &reply.output, &mut format, &mut buf).is_err() {
                    return false;
                }
                buf.push_str(&format.alive());
                flush_buf(reply.writer, &mut buf).is_ok()
            }
        });
        match ended {
            Ended::Gone => {}
            Ended::Done { finish_reason, prompt_tokens, completion_tokens } => {
                buf.clear();
                if ensure_started(&mut headers_sent, self.writer, &self.output, &mut format, &mut buf).is_ok() {
                    for delta in self.output.finish() {
                        buf.push_str(&format.delta(&delta));
                    }
                    let finish_reason = self.output.finish_reason(finish_reason);
                    if let Some(text) = &self.output.stop {
                        format.stopped(text);
                    }
                    buf.push_str(&format.finish(finish_reason, prompt_tokens, completion_tokens));
                    let _ = flush_buf(self.writer, &mut buf);
                }
            }
            Ended::Failed(failure) => {
                let _ = match headers_sent {
                    true => {
                        let body = format.failed(&failure);
                        self.writer.write_all(body.as_bytes()).and_then(|()| self.writer.flush())
                    }
                    false => F::refuse(self.writer, &failure),
                };
            }
        }
    }

    pub fn whole<F: Format>(mut self, mut format: F) {
        let ended = self.follow(|reply, event| {
            if let Some(piece) = event {
                for delta in reply.output.push(piece) {
                    format.delta(&delta);
                }
            }
            true
        });
        match ended {
            Ended::Gone => {}
            Ended::Failed(failure) => {
                let _ = F::refuse(self.writer, &failure);
            }
            Ended::Done { finish_reason, prompt_tokens, completion_tokens } => {
                for delta in self.output.finish() {
                    format.delta(&delta);
                }
                if let Some(text) = &self.output.stop {
                    format.stopped(text);
                }
                format.finish(self.output.finish_reason(finish_reason), prompt_tokens, completion_tokens);
                let _ = write_json_response(self.writer, 200, "OK", &self.output.headers(), &format.body());
            }
        }
    }

    fn follow(&mut self, mut on_text: impl FnMut(&mut Self, Option<Piece>) -> bool) -> Ended {
        let mut last_probe = Instant::now();
        let mut last_text = Instant::now();
        loop {
            let is_probe_due = last_probe.elapsed() >= Duration::from_millis(PEER_PROBE_MS);
            if self.shutdown.load(Ordering::Acquire) || (is_probe_due && peer_is_gone(self.writer)) {
                self.backend.cancel(self.handle.req_id);
                return Ended::Gone;
            }
            if is_probe_due {
                last_probe = Instant::now();
            }
            let is_heard = match self.handle.events.recv_timeout(Duration::from_millis(SSE_RECV_POLL_MS)) {
                Ok(StreamEvent::Token { text, is_marker, .. }) => {
                    last_text = Instant::now();
                    on_text(self, Some(Piece { text, is_marker }))
                }
                Ok(StreamEvent::Stopped { text }) => {
                    self.output.stop = Some(text);
                    true
                }
                Ok(StreamEvent::Done { finish_reason, prompt_tokens, completion_tokens }) => {
                    return Ended::Done { finish_reason, prompt_tokens, completion_tokens };
                }
                Ok(StreamEvent::Rejected { retry_after_ms, reason }) => {
                    return Ended::Failed(Failure::overloaded(retry_after_ms, reason));
                }
                Ok(StreamEvent::Invalid { reason }) => return Ended::Failed(Failure::invalid(reason)),
                Ok(StreamEvent::Error { message }) => return Ended::Failed(Failure::internal(message)),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Ended::Failed(Failure::internal("engine stream closed unexpectedly".to_string()));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let is_quiet = last_text.elapsed() >= Duration::from_millis(SSE_KEEPALIVE_MS);
                    if is_quiet {
                        last_text = Instant::now();
                    }
                    !is_quiet || on_text(self, None)
                }
            };
            if !is_heard {
                self.backend.cancel(self.handle.req_id);
                return Ended::Gone;
            }
        }
    }
}

pub struct Chat {
    chunks: Chunks,
    message: Message,
    has_role: bool,
    done: (&'static str, usize, usize),
}

impl Chat {
    pub fn new(handle: &SubmissionHandle, model: &str, has_role: bool) -> Self {
        let chunks = Chunks::new(handle, model);
        Self { chunks, message: Message::default(), has_role, done: (FINISH_STOP, 0, 0) }
    }
}

impl Format for Chat {
    fn start(&mut self) -> String {
        if self.has_role { self.chunks.role() } else { String::new() }
    }

    fn delta(&mut self, delta: &Delta) -> String {
        self.message.extend(delta);
        self.chunks.delta(delta)
    }

    fn alive(&mut self) -> String {
        ": keepalive\n\n".to_string()
    }

    fn finish(&mut self, finish_reason: &'static str, prompt_tokens: usize, completion_tokens: usize) -> String {
        self.done = (finish_reason, prompt_tokens, completion_tokens);
        self.chunks.done(finish_reason, prompt_tokens, completion_tokens)
    }

    fn body(&self) -> String {
        let (finish_reason, prompt_tokens, completion_tokens) = self.done;
        format!(
            r#"{{"id":"{}","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{},"finish_reason":"{finish_reason}"}}],"usage":{}}}"#,
            self.chunks.id,
            self.chunks.created,
            self.chunks.model,
            self.message.to_json(&self.chunks),
            usage(prompt_tokens, completion_tokens)
        )
    }

    fn failed(&mut self, failure: &Failure) -> String {
        failure.event()
    }
}

pub fn request_seed(req_id: u64) -> (u64, u64) {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    (now.as_secs(), (now.as_nanos() as u64) ^ req_id.rotate_left(48))
}

struct Chunks {
    id: String,
    model: String,
    created: u64,
    call_seed: u64,
}

impl Chunks {
    fn new(handle: &SubmissionHandle, model: &str) -> Self {
        let (created, call_seed) = request_seed(handle.req_id);
        Self { id: format!("chatcmpl-{}", handle.req_id), model: json_escape(model), created, call_seed }
    }

    fn call_id(&self, index: usize) -> String {
        format!("call_{:016x}{index:04x}", self.call_seed)
    }

    fn chunk(&self, delta: &str, finish_reason: &str, usage: &str) -> String {
        format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{{delta}}},\"finish_reason\":{finish_reason}}}]{usage}}}\n\n",
            self.id, self.created, self.model
        )
    }

    fn role(&self) -> String {
        self.chunk(r#""role":"assistant","content":null"#, "null", "")
    }

    fn delta(&self, delta: &Delta) -> String {
        let fields = match delta {
            Delta::Content(text) => format!(r#""content":"{}""#, json_escape(text)),
            Delta::Reasoning(text) => format!(r#""reasoning_content":"{}""#, json_escape(text)),
            Delta::CallStart { index, name } => format!(r#""tool_calls":[{}]"#, self.call(*index, name, "", true)),
            Delta::Arguments { index, text } => format!(
                r#""tool_calls":[{{"index":{index},"function":{{"arguments":"{}"}}}}]"#,
                json_escape(text)
            ),
        };
        self.chunk(&fields, "null", "")
    }

    fn call(&self, index: usize, name: &str, arguments: &str, has_index: bool) -> String {
        let position = if has_index { format!(r#""index":{index},"#) } else { String::new() };
        format!(
            r#"{{{position}"id":"{}","type":"function","function":{{"name":"{}","arguments":"{}"}}}}"#,
            self.call_id(index),
            json_escape(name),
            json_escape(arguments)
        )
    }

    fn done(&self, finish_reason: &str, prompt_tokens: usize, completion_tokens: usize) -> String {
        let usage = format!(",\"usage\":{}", usage(prompt_tokens, completion_tokens));
        self.chunk("", &format!("\"{finish_reason}\""), &usage) + "data: [DONE]\n\n"
    }
}

fn usage(prompt_tokens: usize, completion_tokens: usize) -> String {
    format!(
        r#"{{"prompt_tokens":{prompt_tokens},"completion_tokens":{completion_tokens},"total_tokens":{}}}"#,
        prompt_tokens + completion_tokens
    )
}

#[derive(Default)]
struct Message {
    content: String,
    reasoning: String,
    calls: Vec<(String, String)>,
}

impl Message {
    fn extend(&mut self, delta: &Delta) {
        match delta {
            Delta::Content(text) => self.content.push_str(text),
            Delta::Reasoning(text) => self.reasoning.push_str(text),
            Delta::CallStart { name, .. } => self.calls.push((name.clone(), String::new())),
            Delta::Arguments { text, .. } => {
                if let Some((_, arguments)) = self.calls.last_mut() {
                    arguments.push_str(text);
                }
            }
        }
    }

    fn to_json(&self, chunks: &Chunks) -> String {
        let has_content = !self.content.is_empty() || self.calls.is_empty();
        let content = if has_content { JsonValue::String(self.content.clone()) } else { JsonValue::Null };
        let mut out = format!(r#"{{"role":"assistant","content":{}"#, content.dump());
        if !self.reasoning.is_empty() {
            out.push_str(&format!(r#","reasoning_content":"{}""#, json_escape(&self.reasoning)));
        }
        if !self.calls.is_empty() {
            let calls = self.calls.iter().enumerate().map(|(at, (name, text))| chunks.call(at, name, text, false));
            out.push_str(&format!(r#","tool_calls":[{}]"#, calls.collect::<Vec<_>>().join(",")));
        }
        out + "}"
    }
}

fn peer_is_gone(sock: &TcpStream) -> bool {
    if sock.set_nonblocking(true).is_err() {
        return true;
    }
    let is_gone = has_hung_up(sock);
    sock.set_nonblocking(false).is_err() || is_gone
}

fn has_hung_up(mut sock: &TcpStream) -> bool {
    let mut buf = [0u8; 256];
    for _ in 0..8 {
        match sock.read(&mut buf) {
            Ok(0) => return true,
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => return false,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return true,
        }
    }
    false
}

fn write_sse_headers(writer: &mut TcpStream, extra_headers: &[(&str, &str)]) -> std::io::Result<()> {
    let extra: String = extra_headers.iter().map(|(name, value)| format!("{name}: {value}\r\n")).collect();
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{extra}\r\n"
    );
    writer.write_all(head.as_bytes())
}

pub fn write_error(
    writer: &mut TcpStream,
    (status, phrase): (u16, &str),
    kind: &str,
    code: &str,
    message: &str,
) -> std::io::Result<()> {
    let body = format!(r#"{{"error":{{"message":"{}","type":"{kind}","code":"{code}"}}}}"#, json_escape(message));
    let retry = [("Retry-After", "1")];
    let challenge = [("WWW-Authenticate", "Bearer")];
    let headers: &[(&str, &str)] = match status {
        503 => &retry,
        401 => &challenge,
        _ => &[],
    };
    write_json_response(writer, status, phrase, headers, &body)
}

pub fn write_json_response(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    extra_headers: &[(&str, &str)],
    body: &str,
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in extra_headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    writer.write_all(body.as_bytes())?;
    writer.flush()
}
