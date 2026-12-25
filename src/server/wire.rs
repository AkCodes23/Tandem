use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv6Addr, Shutdown, TcpStream};
use std::time::{Duration, Instant};

use super::http::ServerConfig;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const DRAIN_BUDGET_MS: u64 = 1000;
const MAX_DRAIN_BYTES: usize = MAX_BODY_BYTES + 64 * 1024;
const OPEN_PATH: &str = "/health";
const CONTINUE_REPLY: &[u8] = b"HTTP/1.1 100 Continue\r\n\r\n";

#[derive(Debug)]
pub struct Refusal {
    pub status: (u16, &'static str),
    pub code: &'static str,
    pub message: String,
    pub path: String,
}

impl Refusal {
    fn new(status: u16, phrase: &'static str, code: &'static str, message: impl Into<String>) -> Self {
        Self { status: (status, phrase), code, message: message.into(), path: String::new() }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, "Bad Request", "bad_request", message)
    }

    fn at(mut self, path: &str) -> Self {
        if self.path.is_empty() && !path.is_empty() {
            self.path = path.to_string();
        }
        self
    }
}

type WireResult<T> = std::result::Result<T, Refusal>;

#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(hidden)")
    }
}

impl ApiKey {
    pub fn new(key: &str) -> std::result::Result<Self, String> {
        match !key.is_empty() && key.bytes().all(|byte| byte.is_ascii_graphic()) {
            true => Ok(Self(key.to_string())),
            false => Err("an API key must be visible ASCII characters without spaces".to_string()),
        }
    }

    fn matches(&self, given: &str) -> bool {
        let (known, given) = (self.0.as_bytes(), given.as_bytes());
        let difference = known.iter().zip(given).fold(0, |all, (a, b)| all | (a ^ b));
        known.len() == given.len() && std::hint::black_box(difference) == 0
    }
}

#[derive(Debug, Default)]
struct Head {
    method: String,
    path: String,
    host: Option<String>,
    origin: Option<String>,
    authorization: Option<String>,
    api_key: Option<String>,
    content_length: Option<usize>,
    is_chunked: bool,
    is_http_1_0: bool,
    expects_continue: bool,
}

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub is_authorized: bool,
    pub body: Vec<u8>,
}

struct DeadlineReader<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
    idle: Duration,
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "request read deadline exceeded"));
        }
        self.stream.set_read_timeout(Some(remaining.min(self.idle).max(Duration::from_millis(1))))?;
        self.stream.read(buf)
    }
}

pub fn read_http_request(stream: &TcpStream, config: &ServerConfig) -> WireResult<HttpRequest> {
    let on_loopback = stream.local_addr().is_ok_and(|addr| addr.ip().is_loopback());
    let started = Instant::now();
    let deadline = started + config.header_timeout.min(config.read_timeout);
    let mut reader = BufReader::new(DeadlineReader { stream, deadline, idle: config.idle_timeout });
    let head = read_head(&mut reader)?;
    let path = head.path.clone();
    check_source(&head, on_loopback).map_err(|err| err.at(&path))?;
    let is_authorized = has_key(&head, config.api_key.as_ref());
    let body_bytes = head.content_length.unwrap_or(0);
    let is_open = head.path == OPEN_PATH && body_bytes == 0 && !head.is_chunked;
    if !is_authorized && !is_open {
        let message = "a valid 'Authorization: Bearer' or 'x-api-key' key is required";
        return Err(Refusal::new(401, "Unauthorized", "invalid_api_key", message).at(&path));
    }
    if body_bytes > MAX_BODY_BYTES {
        return Err(Refusal::new(413, "Payload Too Large", "bad_request", "request body exceeds limit").at(&path));
    }
    invite_body(stream, &head).map_err(|err| err.at(&path))?;
    reader.get_mut().deadline = started + config.read_timeout;
    let body = if head.is_chunked {
        read_chunked_body(&mut reader).map_err(|err| err.at(&path))?
    } else {
        let mut body = vec![0u8; body_bytes];
        reader.read_exact(&mut body).map_err(|err| read_error(&err, "body").at(&path))?;
        body
    };
    Ok(HttpRequest { method: head.method, path: head.path, is_authorized, body })
}

fn invite_body(mut stream: &TcpStream, head: &Head) -> WireResult<()> {
    let has_body = head.is_chunked || head.content_length.unwrap_or(0) > 0;
    if !head.expects_continue || head.is_http_1_0 || !has_body {
        return Ok(());
    }
    let sent = stream.write_all(CONTINUE_REPLY);
    sent.map_err(|err| Refusal::bad_request(format!("failed to answer Expect: {err}")))
}

fn read_chunked_body(reader: &mut BufReader<DeadlineReader<'_>>) -> WireResult<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let size_line = read_bounded_line(reader, MAX_HEADER_BYTES, "chunk size")?;
        if size_line.is_empty() {
            return Err(Refusal::bad_request("unexpected EOF in chunked body"));
        }
        let size_str = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if size_str.is_empty() || !size_str.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(Refusal::bad_request("invalid chunk size"));
        }
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| Refusal::new(413, "Payload Too Large", "bad_request", "request body exceeds limit"))?;
        if size == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let line = read_bounded_line(reader, MAX_HEADER_BYTES - trailer_bytes, "chunk trailer")?;
                if line.is_empty() {
                    return Err(Refusal::bad_request("unexpected EOF in chunk trailer"));
                }
                trailer_bytes += line.len();
                if line.trim_end_matches(['\r', '\n']).is_empty() {
                    return Ok(body);
                }
            }
        }
        if body.len().checked_add(size).is_none_or(|total| total > MAX_BODY_BYTES) {
            return Err(Refusal::new(413, "Payload Too Large", "bad_request", "request body exceeds limit"));
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader.read_exact(&mut body[start..]).map_err(|err| read_error(&err, "chunk data"))?;
        let terminator = read_bounded_line(reader, 4, "chunk terminator")?;
        if terminator != "\r\n" && terminator != "\n" {
            return Err(Refusal::bad_request("missing CRLF after chunk data"));
        }
    }
}

fn read_head(reader: &mut BufReader<DeadlineReader<'_>>) -> WireResult<Head> {
    let request_line = read_bounded_line(reader, MAX_HEADER_BYTES, "request line")?;
    if request_line.is_empty() {
        return Err(Refusal::bad_request("empty request"));
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().ok_or_else(|| Refusal::bad_request("missing HTTP method"))?;
    let path = parts.next().ok_or_else(|| Refusal::bad_request("missing HTTP path"))?;
    let mut head = Head {
        method: method.to_string(),
        path: path.split('?').next().unwrap_or(path).to_string(),
        is_http_1_0: parts.next() == Some("HTTP/1.0"),
        ..Head::default()
    };
    let mut used = request_line.len();
    loop {
        let line = read_bounded_line(reader, MAX_HEADER_BYTES - used, "header").map_err(|err| err.at(&head.path))?;
        if line.is_empty() {
            return Err(Refusal::bad_request("unexpected EOF in headers").at(&head.path));
        }
        used += line.len();
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            return Ok(head);
        }
        if let Some((name, value)) = line.split_once(':') {
            read_header(&mut head, name.trim(), value.trim()).map_err(|err| err.at(&head.path))?;
        }
    }
}

fn set_once<T>(field: &mut Option<T>, name: &str, value: T) -> WireResult<()> {
    match field.replace(value) {
        None => Ok(()),
        Some(_) => Err(Refusal::bad_request(format!("the {name} header came twice"))),
    }
}

fn read_header(head: &mut Head, name: &str, value: &str) -> WireResult<()> {
    match name.to_ascii_lowercase().as_str() {
        "content-length" => {
            if head.is_chunked {
                return Err(Refusal::bad_request("Content-Length and Transfer-Encoding cannot be sent together"));
            }
            let bytes = value.parse().map_err(|_| Refusal::bad_request("invalid Content-Length header"))?;
            set_once(&mut head.content_length, "Content-Length", bytes)?;
        }
        "expect" => {
            if value.eq_ignore_ascii_case("100-continue") {
                head.expects_continue = true;
            } else {
                return Err(Refusal::new(
                    417,
                    "Expectation Failed",
                    "expectation_failed",
                    format!("unsupported Expect header '{value}'"),
                ));
            }
        }
        "host" => set_once(&mut head.host, "Host", value.to_string())?,
        "origin" => set_once(&mut head.origin, "Origin", value.to_string())?,
        "authorization" => set_once(&mut head.authorization, "Authorization", value.to_string())?,
        "x-api-key" => set_once(&mut head.api_key, "x-api-key", value.to_string())?,
        "transfer-encoding" => {
            if value.eq_ignore_ascii_case("identity") {
                return Ok(());
            }
            if !value.eq_ignore_ascii_case("chunked") {
                return Err(Refusal::bad_request(format!("unsupported transfer-encoding '{value}'")));
            }
            if head.content_length.is_some() {
                return Err(Refusal::bad_request("Content-Length and Transfer-Encoding cannot be sent together"));
            }
            if head.is_chunked {
                return Err(Refusal::bad_request("the Transfer-Encoding header came twice"));
            }
            head.is_chunked = true;
        }
        _ => {}
    }
    Ok(())
}

fn read_bounded_line(reader: &mut BufReader<DeadlineReader<'_>>, allowance: usize, what: &str) -> WireResult<String> {
    let mut line = String::new();
    let mut limited = reader.take(allowance as u64);
    let read = limited.read_line(&mut line);
    if limited.limit() == 0 && !line.ends_with('\n') {
        return Err(Refusal::new(
            431,
            "Request Header Fields Too Large",
            "bad_request",
            format!("request line plus headers exceed {MAX_HEADER_BYTES} bytes"),
        ));
    }
    read.map(|_| line).map_err(|err| read_error(&err, what))
}

fn read_error(err: &std::io::Error, what: &str) -> Refusal {
    match err.kind() {
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
            Refusal::new(408, "Request Timeout", "bad_request", format!("timed out while reading {what}"))
        }
        _ => Refusal::bad_request(format!("failed to read {what}: {err}")),
    }
}

fn check_source(head: &Head, on_loopback: bool) -> WireResult<()> {
    match is_trusted_source(head.host.as_deref(), head.origin.as_deref(), on_loopback) {
        true => Ok(()),
        false => Err(Refusal::new(403, "Forbidden", "forbidden_origin", "requests from other sites are not allowed")),
    }
}

fn has_key(head: &Head, key: Option<&ApiKey>) -> bool {
    let given = head.authorization.as_deref().and_then(|value| value.split_once(' '));
    key.is_none_or(|key| {
        let is_bearer =
            given.is_some_and(|(scheme, given)| scheme.eq_ignore_ascii_case("bearer") && key.matches(given.trim()));
        is_bearer || head.api_key.as_deref().is_some_and(|given| key.matches(given))
    })
}

fn host_name(authority: &str) -> Option<&str> {
    let (name, port) = match authority.strip_prefix('[') {
        Some(rest) => rest.split_once(']')?,
        None => authority.split_at(authority.find(':').unwrap_or(authority.len())),
    };
    let is_name = if authority.starts_with('[') { is_ipv6(name) } else { !name.is_empty() };
    let is_port = port.is_empty() || is_port_number(port.strip_prefix(':')?);
    (is_port && is_name).then_some(name)
}

fn is_ipv6(name: &str) -> bool {
    name.split('%').next().is_some_and(|address| address.parse::<Ipv6Addr>().is_ok())
}

fn is_port_number(port: &str) -> bool {
    port.bytes().all(|byte| byte.is_ascii_digit()) && port.parse::<u16>().is_ok_and(|port| port > 0)
}

fn is_loopback_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("localhost") || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn is_trusted_source(host: Option<&str>, origin: Option<&str>, on_loopback: bool) -> bool {
    let name = host.and_then(host_name);
    if on_loopback && host.is_some() && !name.is_some_and(is_loopback_name) {
        return false;
    }
    let Some(origin) = origin else {
        return true;
    };
    let Some(origin_name) = origin.split_once("://").and_then(|(_, authority)| host_name(authority)) else {
        return false;
    };
    match on_loopback {
        true => is_loopback_name(origin_name),
        false => name.is_some_and(|name| name.eq_ignore_ascii_case(origin_name)),
    }
}

pub fn drain_and_close(sock: &mut TcpStream) {
    let _ = sock.flush();
    let _ = sock.shutdown(Shutdown::Write);
    let budget = Duration::from_millis(DRAIN_BUDGET_MS);
    let mut reader = DeadlineReader { stream: sock, deadline: Instant::now() + budget, idle: budget };
    let mut buf = [0u8; 8192];
    let mut drained = 0;
    while drained < MAX_DRAIN_BYTES {
        match reader.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(read) => drained += read,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_sites_cannot_reach_a_loopback_server() {
        for (host, origin, trusted) in [
            (Some("127.0.0.1:8080"), None, true),
            (Some("localhost"), Some("http://localhost:3000"), true),
            (Some("[::1]:8080"), Some("http://[::1]:8080"), true),
            (None, None, true),
            (Some("127.0.0.1:8080"), Some("https://evil.example"), false),
            (Some("127.0.0.1:8080"), Some("null"), false),
            (Some("evil.example:8080"), None, false),
            (Some("127.0.0.1.evil.example"), None, false),
            (Some("localhost"), Some("http://localhost.evil.example"), false),
        ] {
            assert_eq!(is_trusted_source(host, origin, true), trusted, "{host:?} {origin:?}");
        }
    }

    #[test]
    fn an_exposed_server_accepts_only_its_own_origin() {
        let host = Some("192.168.1.5:8080");
        assert!(is_trusted_source(host, None, false));
        assert!(is_trusted_source(host, Some("http://192.168.1.5:8080"), false));
        assert!(!is_trusted_source(host, Some("https://evil.example"), false));
        assert!(!is_trusted_source(host, Some("http://192.168.1.5:8080@evil.example"), false));
        assert!(!is_trusted_source(Some("[fe80::1]"), Some("http://[fe80::1].evil.example"), false));
    }

    #[test]
    fn only_the_exact_bearer_key_is_accepted() {
        let key = ApiKey::new("test-key").unwrap();
        let check = |authorization: Option<&str>| {
            let head = Head { authorization: authorization.map(str::to_string), ..Head::default() };
            has_key(&head, Some(&key))
        };
        assert!(check(Some("Bearer test-key")) && check(Some("bearer  test-key")));
        for wrong in [None, Some("test-key"), Some("Bearer test-ke"), Some("Bearer test-key1"), Some("Basic test-key")] {
            assert!(!check(wrong), "{wrong:?}");
        }
        assert!(has_key(&Head::default(), None));
        assert_eq!(format!("{key:?}"), "ApiKey(hidden)");
        assert!(ApiKey::new("").is_err() && ApiKey::new("a b").is_err());
    }
}
