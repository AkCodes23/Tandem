use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use tandem::json::{JsonValue, parse_json};
use tandem::server::{
    ApiKey, CompletionRequest, EngineBackend, HealthSnapshot, HttpServer, ModelEntry, RejectInfo, ServerConfig,
    StreamEvent, SubmissionHandle, served_addresses,
};

const CALLS: &str = "Checking both.\n|<tool_call>|\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo \\\"N\\\"\"}}\n|</tool_call>|\n\
    |<tool_call>|\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n|</tool_call>|";
const QUOTED: &str = "The page says:\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": 1}}\n</tool_call>";
const TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;

struct Scripted {
    text: &'static str,
    finish_reason: &'static str,
}

impl EngineBackend for Scripted {
    fn submit(&self, _request: CompletionRequest) -> Result<SubmissionHandle, RejectInfo> {
        let (events_tx, events) = mpsc::channel();
        for (at, piece) in self.text.split('|').enumerate() {
            let is_marker = at % 2 == 1;
            let characters: Vec<char> = piece.chars().collect();
            for part in characters.chunks(if is_marker { characters.len().max(1) } else { 3 }) {
                let _ = events_tx.send(StreamEvent::Token { text: part.iter().collect(), token_id: 0, is_marker });
            }
        }
        let _ = events_tx.send(StreamEvent::Done {
            finish_reason: self.finish_reason,
            prompt_tokens: 7,
            completion_tokens: 9,
        });
        Ok(SubmissionHandle { req_id: 1, events })
    }

    fn cancel(&self, _req_id: u64) {}

    fn health(&self) -> HealthSnapshot {
        HealthSnapshot { status: "ok".to_string(), ..HealthSnapshot::default() }
    }

    fn models(&self) -> Vec<ModelEntry> {
        Vec::new()
    }
}

fn server(text: &'static str, finish_reason: &'static str, config: ServerConfig) -> HttpServer {
    let config = ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..config };
    HttpServer::start(config, Arc::new(Scripted { text, finish_reason })).expect("server")
}

fn send(server: &HttpServer, raw: &str) -> String {
    let mut stream = TcpStream::connect(server.local_addr()).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
    stream.write_all(raw.as_bytes()).expect("write");
    let mut answer = String::new();
    stream.read_to_string(&mut answer).expect("read");
    answer
}

fn post(server: &HttpServer, headers: &str, fields: &str) -> String {
    let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{fields}}}"#);
    send(server, &format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    ))
}

fn field<'a>(value: &'a JsonValue, path: &str) -> &'a JsonValue {
    path.split('.').fold(value, |value, key| match value {
        JsonValue::Array(items) => &items[key.parse::<usize>().expect("index")],
        other => other.as_object().and_then(|object| object.get(key)).unwrap_or(&JsonValue::Null),
    })
}

fn body(answer: &str) -> JsonValue {
    parse_json(answer.split_once("\r\n\r\n").expect("body").1).expect("JSON body")
}

#[test]
fn a_whole_answer_carries_every_tool_call() {
    let server = server(CALLS, "stop", ServerConfig::default());
    let answer = body(&post(&server, "", TOOLS));
    let choice = field(&answer, "choices.0");
    assert_eq!(field(choice, "finish_reason").as_str(), Some("tool_calls"));
    assert_eq!(field(choice, "message.content").as_str(), Some("Checking both."));
    let calls = field(choice, "message.tool_calls").as_array().expect("calls");
    assert_eq!(calls.len(), 2);
    assert_eq!(field(&calls[0], "function.name").as_str(), Some("get_weather"));
    assert_eq!(field(&calls[0], "function.arguments").as_str(), Some(r#"{"city": "Oslo \"N\""}"#));
    assert_eq!(field(&calls[1], "type").as_str(), Some("function"));
    let id = |at: usize| field(&calls[at], "id").as_str().expect("id");
    assert!(id(0).starts_with("call_") && id(0) != id(1));
    assert_eq!(field(&answer, "usage.total_tokens").as_f64(), Some(16.0));
}

#[test]
fn a_streamed_answer_rebuilds_to_the_same_calls() {
    let server = server(CALLS, "stop", ServerConfig::default());
    let answer = post(&server, "", &format!(r#"{TOOLS},"stream":true"#));
    let chunks: Vec<JsonValue> = answer
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| parse_json(data).expect("chunk"))
        .collect();
    assert_eq!(field(&chunks[0], "choices.0.delta.role").as_str(), Some("assistant"));
    let (mut content, mut calls): (String, Vec<(String, String, String)>) = Default::default();
    for chunk in &chunks {
        let delta = field(chunk, "choices.0.delta");
        content.push_str(field(delta, "content").as_str().unwrap_or(""));
        for call in field(delta, "tool_calls").as_array().unwrap_or(&[]) {
            let index = field(call, "index").as_f64().expect("index") as usize;
            if let Some(id) = field(call, "id").as_str() {
                assert_eq!(index, calls.len());
                let name = field(call, "function.name").as_str().expect("name");
                calls.push((id.to_string(), name.to_string(), String::new()));
            }
            calls[index].2.push_str(field(call, "function.arguments").as_str().expect("arguments"));
        }
    }
    assert_eq!(content, "Checking both.");
    let arguments: Vec<&str> = calls.iter().map(|call| call.2.as_str()).collect();
    assert_eq!(arguments, [r#"{"city": "Oslo \"N\""}"#, r#"{"city": "Rome"}"#]);
    let last = chunks.last().expect("last chunk");
    assert_eq!(field(last, "choices.0.finish_reason").as_str(), Some("tool_calls"));
    assert!(answer.ends_with("data: [DONE]\n\n"));
}

#[test]
fn a_cut_call_reports_length_and_plain_requests_keep_tags_as_text() {
    let server = server("|<tool_call>|\n{\"name\": \"get_weather\", \"arguments\": {\"ci", "length", ServerConfig::default());
    let cut = body(&post(&server, "", TOOLS));
    assert_eq!(field(&cut, "choices.0.finish_reason").as_str(), Some("length"));
    assert_eq!(field(&cut, "choices.0.message.content"), &JsonValue::Null);
    let head = self::server("|<tool_call>|\n{\"na", "length", ServerConfig::default());
    let cut = body(&post(&head, "", TOOLS));
    assert_eq!(field(&cut, "choices.0.finish_reason").as_str(), Some("length"));
    assert!(field(&cut, "choices.0.message.content").as_str().unwrap_or("").is_empty());
    assert_eq!(field(&cut, "choices.0.message.tool_calls"), &JsonValue::Null);
    let plain = body(&post(&server, "", r#""max_tokens":5"#));
    assert!(field(&plain, "choices.0.message.content").as_str().expect("text").starts_with("<tool_call>"));
}

#[test]
fn a_quoted_call_stays_in_the_content() {
    let server = server(QUOTED, "stop", ServerConfig::default());
    let answer = body(&post(&server, "", TOOLS));
    assert_eq!(field(&answer, "choices.0.message.content").as_str(), Some(QUOTED));
    assert_eq!(field(&answer, "choices.0.message.tool_calls"), &JsonValue::Null);
    assert_eq!(field(&answer, "choices.0.finish_reason").as_str(), Some("stop"));
}

#[test]
fn tool_arguments_are_always_an_object() {
    let server = server("hi", "stop", ServerConfig::default());
    let tool = |parameters: &str, strict: bool| {
        format!(r#""tools":[{{"type":"function","function":{{"name":"f","strict":{strict},"parameters":{parameters}}}}}]"#)
    };
    for parameters in [
        r#"{"enum":[1,2]}"#,
        r#"{"const":"x"}"#,
        r#"{"not":{"type":"string"}}"#,
        r#"{"patternProperties":{"^a":{"type":"string"}}}"#,
        r#"{"allOf":[{"type":"object"},{"required":["a"]}]}"#,
        r#"{"type":"object","properties":{"a":{"type":"string","maxLength":100000}}}"#,
        r#"{"type":"object","properties":{"a":{"type":"integer","maximum":9223372036854775807}}}"#,
    ] {
        let strict = post(&server, "", &tool(parameters, true));
        assert!(strict.starts_with("HTTP/1.1 400"), "{parameters}: {strict}");
        let loose = post(&server, "", &tool(parameters, false));
        assert!(loose.starts_with("HTTP/1.1 200") && loose.contains("X-Tandem-Schema-Relaxed: f: "), "{parameters}: {loose}");
    }
    let one_of = post(&server, "", &tool(r#"{"oneOf":[{"type":"object"}]}"#, true));
    assert!(one_of.starts_with("HTTP/1.1 200") && !one_of.contains("X-Tandem-Schema-Relaxed"), "{one_of}");
    let open = post(&server, "", &tool(r#"{"title":"T","description":"d","$defs":{}}"#, true));
    assert!(open.starts_with("HTTP/1.1 200") && !open.contains("X-Tandem-Schema-Relaxed"), "{open}");
}

#[test]
fn a_hostile_schema_gets_400_and_the_next_request_is_answered() {
    let server = server("hi", "stop", ServerConfig::default());
    let names: Vec<String> = (0..45_000).map(|at| format!(r#""n{at}""#)).collect();
    let wide = format!(r#"{{"type":[{}],"required":[{}]}}"#, vec![r#""object""#; 45_000].join(","), names.join(","));
    let long = format!(r#"{{"type":"object","properties":{{"{}":{{"type":"string"}}}}}}"#, "n".repeat(900_000));
    for schema in [wide, long] {
        let started = Instant::now();
        let format = format!(r#""response_format":{{"type":"json_schema","json_schema":{{"name":"a","schema":{schema}}}}}"#);
        let refused = post(&server, "", &format);
        assert!(refused.starts_with("HTTP/1.1 400") && refused.len() < 2000, "{}", &refused[..200.min(refused.len())]);
        assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
        assert!(post(&server, "", r#""max_tokens":5"#).starts_with("HTTP/1.1 200"));
    }
}

#[test]
fn relaxed_schema_keywords_are_named_in_a_header() {
    let server = server("hi", "stop", ServerConfig::default());
    let loose = TOOLS.replace(r#"{"type":"string"}"#, r#"{"type":"string","pattern":"^a"}"#);
    assert!(post(&server, "", &loose).contains("X-Tandem-Schema-Relaxed: get_weather: 'pattern' at '#/properties/city'\r\n"));
    assert!(!post(&server, "", TOOLS).contains("X-Tandem-Schema-Relaxed"));
    let format = r#""response_format":{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"string","pattern":"^a"}}}"#;
    let refused = post(&server, "", format);
    assert!(refused.starts_with("HTTP/1.1 400") && refused.contains("'pattern'"), "{refused}");
}

#[test]
fn a_key_is_checked_before_the_body_arrives() {
    let key = ApiKey::new("test-key").expect("key");
    let server = server("hi", "stop", ServerConfig { api_key: Some(key), ..ServerConfig::default() });
    let started = Instant::now();
    let refused = send(&server, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100000\r\n\r\n");
    assert!(refused.starts_with("HTTP/1.1 401") && refused.contains("WWW-Authenticate: Bearer"), "{refused}");
    assert!(started.elapsed() < Duration::from_secs(3));
    assert!(post(&server, "Authorization: Bearer test-key\r\n", r#""max_tokens":5"#).starts_with("HTTP/1.1 200"));
    let health = |headers: &str| send(&server, &format!("GET /health HTTP/1.1\r\nHost: localhost\r\n{headers}\r\n"));
    assert!(health("").ends_with("\r\n\r\n{\"status\":\"ok\"}"), "{}", health(""));
    assert!(health("Authorization: Bearer wrong\r\n").ends_with("{\"status\":\"ok\"}"));
    assert!(health("Authorization: Bearer test-key\r\n").contains("\"active\":0"));
    assert!(send(&server, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 401"));
}

#[test]
fn a_reply_names_its_encoding() {
    let server = server("Zürich", "stop", ServerConfig::default());
    let answer = post(&server, "", r#""max_tokens":9"#);
    assert!(answer.contains("\r\nContent-Type: application/json; charset=utf-8\r\n"), "{answer}");
    assert!(answer.contains("Zürich"), "{answer}");
}

#[test]
fn the_health_page_reads_no_body_from_a_client_without_the_key() {
    let config = ServerConfig { api_key: Some(ApiKey::new("test-key").expect("key")), ..ServerConfig::default() };
    let server = server("hello", "stop", config);
    let health = "GET /health HTTP/1.1\r\nHost: localhost\r\n";
    assert!(send(&server, &format!("{health}\r\n")).starts_with("HTTP/1.1 200"));

    let started = Instant::now();
    let refused = send(&server, &format!("{health}Content-Length: 2000000\r\n\r\n"));
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");
    assert!(started.elapsed() < Duration::from_secs(3), "the server waited for the body");
}

#[test]
fn an_open_address_needs_a_key() {
    let config = |api_key| ServerConfig { bind_addr: "0.0.0.0:0".to_string(), api_key, ..ServerConfig::default() };
    let backend = Arc::new(Scripted { text: "hi", finish_reason: "stop" });
    let refused = HttpServer::start(config(None), backend).err().expect("no key").to_string();
    assert!(refused.contains("API key"), "{refused}");
    assert_eq!(served_addresses(&config(ApiKey::new("test-key").ok())).expect("addresses").len(), 1);
}

#[test]
fn slow_requests_are_cut_off_and_a_full_server_refuses_newcomers() {
    let config = ServerConfig {
        max_connections: 4,
        header_timeout: Duration::from_millis(300),
        read_timeout: Duration::from_millis(900),
        ..ServerConfig::default()
    };
    let server = server("hi", "stop", config);
    let slow_header = send(&server, "GET /health HTTP/1.1\r\nHost: local");
    assert!(slow_header.starts_with("HTTP/1.1 408"), "{slow_header}");
    let started = Instant::now();
    let slow_body = send(&server, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{");
    assert!(slow_body.starts_with("HTTP/1.1 408"), "{slow_body}");
    assert!(started.elapsed() < Duration::from_secs(4));

    let config = ServerConfig { max_connections: 4, header_timeout: Duration::from_secs(2), ..ServerConfig::default() };
    let server = self::server("hi", "stop", config);
    let mut held: Vec<TcpStream> = (0..4).map(|_| TcpStream::connect(server.local_addr()).expect("connect")).collect();
    let refused = send(&server, "");
    assert!(refused.starts_with("HTTP/1.1 503") && refused.contains("Retry-After: "), "{refused}");
    let mut oldest = held.remove(0);
    oldest.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
    oldest.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").expect("write");
    let mut answer = String::new();
    oldest.read_to_string(&mut answer).expect("read");
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    drop(held);
}

#[test]
fn a_refused_client_that_already_sent_its_request_reads_why() {
    let held_for = Duration::from_secs(20);
    let config =
        ServerConfig { max_connections: 1, header_timeout: held_for, idle_timeout: held_for, ..ServerConfig::default() };
    let server = server("hi", "stop", config);
    let held = TcpStream::connect(server.local_addr()).expect("connect");
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 300000\r\n\r\n{}",
        "x".repeat(300_000)
    );
    let started = Instant::now();
    for attempt in 0..30 {
        let mut stream = TcpStream::connect(server.local_addr()).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
        let sent = stream.write_all(request.as_bytes());
        std::thread::sleep(Duration::from_millis(5));
        let mut answer = String::new();
        let read = stream.read_to_string(&mut answer);
        assert!(answer.starts_with("HTTP/1.1 503"), "attempt {attempt}: {sent:?} {read:?} {answer:?}");
    }
    assert!(started.elapsed() < Duration::from_secs(10), "{:?}", started.elapsed());
    drop(held);
}

#[test]
fn silent_newcomers_do_not_delay_the_next_refusal() {
    let config = ServerConfig { max_connections: 1, header_timeout: Duration::from_secs(20), ..ServerConfig::default() };
    let server = server("hi", "stop", config);
    let held: Vec<TcpStream> = (0..6).map(|_| TcpStream::connect(server.local_addr()).expect("connect")).collect();
    let started = Instant::now();
    let refused = send(&server, "");
    assert!(refused.starts_with("HTTP/1.1 503"), "{refused}");
    assert!(started.elapsed() < Duration::from_millis(900), "{:?}", started.elapsed());
    drop(held);
}

#[test]
fn a_rebound_host_name_is_refused() {
    let server = server("hi", "stop", ServerConfig::default());
    let refused = send(&server, "GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n");
    assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
}

#[test]
fn a_header_that_decides_something_may_come_only_once() {
    let server = server("hi", "stop", ServerConfig::default());
    for twice in [
        "Host: evil.example\r\nHost: localhost\r\n",
        "Host: localhost\r\nOrigin: https://evil.example\r\nOrigin: http://localhost\r\n",
        "Authorization: Bearer a\r\nAuthorization: Bearer b\r\n",
        "Content-Length: 0\r\nContent-Length: 5\r\n",
    ] {
        let refused = send(&server, &format!("GET /v1/models HTTP/1.1\r\n{twice}\r\n"));
        assert!(refused.starts_with("HTTP/1.1 400"), "{twice:?}: {refused}");
    }
}

#[test]
fn a_loopback_server_answers_only_requests_addressed_to_loopback() {
    let server = server("hi", "stop", ServerConfig::default());
    let ask = |headers: &str| send(&server, &format!("GET /v1/models HTTP/1.1\r\n{headers}\r\n"));
    for hostile in [
        "Host: rebound.example\r\n",
        "Host: 192.168.1.5:8080\r\n",
        "Host: 127.0.0.1.rebound.example\r\n",
        "Host: [::1].rebound.example\r\n",
        "Host: 127.0.0.1:8080@rebound.example\r\n",
        "Host: localhost\r\nOrigin: https://evil.example\r\n",
        "Host: localhost\r\nOrigin: null\r\n",
        "Host: localhost\r\nOrigin: http://localhost:80@evil.example\r\n",
        "Host: localhost\r\nOrigin: http://[::1].evil.example\r\n",
        "Host: localhost:99999\r\n",
        "Host: localhost:0\r\n",
        "Host: localhost:\r\n",
        "Host: localhost:+80\r\n",
        "Host: [localhost]\r\n",
        "Host: [127.0.0.1]\r\n",
        "Host: localhost\r\nOrigin: x://localhost:99999999\r\n",
    ] {
        let refused = ask(hostile);
        assert!(refused.starts_with("HTTP/1.1 403"), "{hostile:?}: {refused}");
    }
    for local in [
        "",
        "Host: LOCALHOST:8080\r\n",
        "Host: 127.8.9.1\r\n",
        "Host: [::1]:8080\r\n",
        "Host: localhost:8080\r\nOrigin: http://127.0.0.1:3000\r\n",
        "Host: localhost:8080\r\nOrigin: http://[::1]:8080\r\n",
    ] {
        let answer = ask(local);
        assert!(answer.starts_with("HTTP/1.1 200"), "{local:?}: {answer}");
    }
}

#[test]
fn a_body_that_stops_arriving_is_given_up_on_before_the_read_deadline() {
    let config = ServerConfig { idle_timeout: Duration::from_millis(300), ..ServerConfig::default() };
    let server = server("hi", "stop", config);
    let started = Instant::now();
    let stalled = send(&server, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{");
    assert!(stalled.starts_with("HTTP/1.1 408"), "{stalled}");
    assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
}

#[test]
fn headers_sent_one_byte_at_a_time_run_out_of_time() {
    let config = ServerConfig { header_timeout: Duration::from_millis(400), ..ServerConfig::default() };
    let server = server("hi", "stop", config);
    let mut stream = TcpStream::connect(server.local_addr()).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
    let mut sender = stream.try_clone().expect("clone");
    let started = Instant::now();
    let drip = std::thread::spawn(move || {
        for byte in "GET /health HTTP/1.1\r\nX-Slow: ".bytes().chain([b'a'; 90]) {
            if sender.write_all(&[byte]).is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
    });
    let mut answer = [0u8; 12];
    stream.read_exact(&mut answer).expect("read");
    assert_eq!(&answer, b"HTTP/1.1 408");
    assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
    drip.join().expect("drip");
}

#[test]
fn a_slow_but_steady_upload_outlives_the_header_deadline_and_the_idle_limit() {
    let config = ServerConfig {
        header_timeout: Duration::from_millis(400),
        idle_timeout: Duration::from_millis(400),
        ..ServerConfig::default()
    };
    let server = server("hi", "stop", config);
    let body = r#"{"messages":[{"role":"user","content":"a slow but steady client"}]}"#;
    let mut stream = TcpStream::connect(server.local_addr()).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n", body.len());
    stream.write_all(head.as_bytes()).expect("head");
    for piece in body.as_bytes().chunks(8) {
        std::thread::sleep(Duration::from_millis(80));
        stream.write_all(piece).expect("body");
    }
    let mut answer = String::new();
    stream.read_to_string(&mut answer).expect("read");
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
}

#[test]
fn a_client_that_waits_for_100_continue_is_told_to_send_the_body() {
    let server = server("hi", "stop", ServerConfig::default());
    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let mut stream = TcpStream::connect(server.local_addr()).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(2))).expect("timeout");
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-Continue\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).expect("head");
    let mut interim = [0u8; 25];
    stream.read_exact(&mut interim).expect("interim answer before the body");
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    stream.write_all(body.as_bytes()).expect("body");
    let mut answer = String::new();
    stream.read_to_string(&mut answer).expect("read");
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
}

#[test]
fn a_refused_client_that_waits_for_100_continue_gets_only_the_final_status() {
    let keyed = ServerConfig { api_key: ApiKey::new("test-key").ok(), ..ServerConfig::default() };
    let open = server("hi", "stop", ServerConfig::default());
    let keyed = server("hi", "stop", keyed);
    for (server, headers, status) in [
        (&open, "Host: localhost\r\nContent-Length: 40000000\r\n", "HTTP/1.1 413"),
        (&open, "Host: evil.example\r\nContent-Length: 9\r\n", "HTTP/1.1 403"),
        (&keyed, "Host: localhost\r\nContent-Length: 9\r\n", "HTTP/1.1 401"),
    ] {
        let request = format!("POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue\r\n{headers}\r\n");
        let refused = send(server, &request);
        assert!(refused.starts_with(status), "{status}: {refused}");
    }
}

#[test]
fn an_old_protocol_client_is_never_sent_100_continue() {
    let config = ServerConfig { idle_timeout: Duration::from_millis(300), ..ServerConfig::default() };
    let server = server("hi", "stop", config);
    let answer = send(
        &server,
        "POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 9\r\n\r\n",
    );
    assert!(answer.starts_with("HTTP/1.1 408"), "{answer}");
}

#[test]
fn top_p_zero_and_out_of_range_are_rejected_at_the_http_boundary() {
    let server = server("hi", "stop", ServerConfig::default());
    for bad in ["0.0", "-0.1", "1.1"] {
        let refused = post(&server, "", &format!(r#""top_p":{bad}"#));
        assert!(refused.starts_with("HTTP/1.1 400"), "{bad}: {refused}");
        assert!(refused.contains("top_p"), "{bad}: {refused}");
    }
    for good in ["0.01", "1.0"] {
        let ok = post(&server, "", &format!(r#""top_p":{good}"#));
        assert!(ok.starts_with("HTTP/1.1 200"), "{good}: {ok}");
    }
}

#[test]
fn chunked_request_bodies_and_bad_expect_headers_are_handled() {
    let server = server("hi", "stop", ServerConfig::default());
    let json = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let (a, b) = json.split_at(12);
    let chunked = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n\
         {:x}\r\n{a}\r\n{:x}\r\n{b}\r\n0\r\n\r\n",
        a.len(),
        b.len()
    );
    let answer = send(&server, &chunked);
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");

    let conflict = send(
        &server,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    );
    assert!(conflict.starts_with("HTTP/1.1 400"), "{conflict}");

    let expect = send(
        &server,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: something-else\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert!(expect.starts_with("HTTP/1.1 417"), "{expect}");
}

#[test]
fn streaming_emits_keepalive_during_long_wait_before_first_token() {
    struct Delayed;
    impl EngineBackend for Delayed {
        fn submit(&self, _request: CompletionRequest) -> Result<SubmissionHandle, RejectInfo> {
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(750));
                let _ = tx.send(StreamEvent::Token { text: "ok".to_string(), token_id: 0, is_marker: false });
                let _ = tx.send(StreamEvent::Done { finish_reason: "stop", prompt_tokens: 1, completion_tokens: 1 });
            });
            Ok(SubmissionHandle { req_id: 1, events: rx })
        }
        fn cancel(&self, _req_id: u64) {}
        fn health(&self) -> HealthSnapshot {
            HealthSnapshot { status: "ok".to_string(), ..HealthSnapshot::default() }
        }
        fn models(&self) -> Vec<ModelEntry> {
            Vec::new()
        }
    }
    let config = ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..ServerConfig::default() };
    let server = HttpServer::start(config, Arc::new(Delayed)).expect("server");
    let answer = post(&server, "", r#""stream":true"#);
    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    assert!(answer.contains(": keepalive\n\n"), "{answer}");
    let keepalive_at = answer.find(": keepalive\n\n").unwrap();
    let token_at = answer.find("\"content\":\"ok\"").unwrap();
    assert!(keepalive_at < token_at, "{answer}");
}
