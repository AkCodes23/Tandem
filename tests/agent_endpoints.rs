use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use tandem::json::{JsonValue, parse_json};
use tandem::server::{
    ApiKey, ChatMessage, CompletionRequest, EngineBackend, HealthSnapshot, HttpServer, ModelEntry, RejectInfo,
    ServerConfig, StreamEvent, SubmissionHandle,
};

const CODEX: &str = include_str!("fixtures/agents/codex.json");
const CODEX_SMALL: &str = include_str!("fixtures/agents/codex_small.json");
const CODEX_TURNS: &str = include_str!("fixtures/agents/codex_turns.json");
const PI: &str = include_str!("fixtures/agents/pi.json");
const PI_TURNS: &str = include_str!("fixtures/agents/pi_turns.json");
const CRUSH: &str = include_str!("fixtures/agents/crush.json");
const CRUSH_TURNS: &str = include_str!("fixtures/agents/crush_turns.json");
const OPENCODE: &str = include_str!("fixtures/agents/opencode.json");
const OPENCODE_TURNS: &str = include_str!("fixtures/agents/opencode_turns.json");
const RESPONSES_STREAM: &str = include_str!("fixtures/agents/responses_stream.txt");
const MESSAGES_STREAM: &str = include_str!("fixtures/agents/messages_stream.txt");

const TEXT: &str = "|<think>|I should look first.|</think>|\n\nDone.";
const CALL: &str = "|<think>|I should look first.|</think>|\n\n|<tool_call>|\n\
    {\"name\": \"bash\", \"arguments\": {\"command\": \"ls -1\"}}\n|</tool_call>|";
const CUT_CALL: &str = "|<tool_call>|\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls";
const SHELL: &str = "|<think>|I should look first.|</think>|\n\n|<tool_call>|\n\
    {\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls -1\"}}\n|</tool_call>|";
const CUT_SHELL: &str = "|<tool_call>|\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls";
const GROUPED: &str = "|<tool_call>|\n{\"name\": \"message_user.request_user_input\", \"arguments\": {}}\n|</tool_call>|";
const TOO_LONG: &str = "prompt is too long: 30000 tokens > 24576 maximum";

#[derive(Clone, Copy)]
enum Script {
    Answer(&'static str, &'static str),
    TooLong,
    Breaks,
    Stops(&'static str, &'static str),
}

fn say(events: &mpsc::Sender<StreamEvent>, text: &str) {
    for (at, piece) in text.split('|').enumerate() {
        let is_marker = at % 2 == 1;
        let characters: Vec<char> = piece.chars().collect();
        for part in characters.chunks(if is_marker { characters.len().max(1) } else { 3 }) {
            let text = part.iter().collect();
            let _ = events.send(StreamEvent::Token { text, token_id: 0, is_marker });
        }
    }
}

struct Scripted {
    script: Script,
    seen: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl EngineBackend for Scripted {
    fn submit(&self, request: CompletionRequest) -> Result<SubmissionHandle, RejectInfo> {
        self.seen.lock().unwrap().push(request);
        let (events_tx, events) = mpsc::channel();
        match self.script {
            Script::TooLong => return Err(RejectInfo::TooLong { reason: TOO_LONG.to_string() }),
            Script::Breaks => {
                let _ = events_tx.send(StreamEvent::Token { text: "Do".to_string(), token_id: 0, is_marker: false });
                let _ = events_tx.send(StreamEvent::Error { message: "the card failed".to_string() });
            }
            Script::Stops(text, stop) => {
                say(&events_tx, text);
                let _ = events_tx.send(StreamEvent::Stopped { text: stop.to_string() });
                let done = StreamEvent::Done { finish_reason: "stop", prompt_tokens: 152, completion_tokens: 30 };
                let _ = events_tx.send(done);
            }
            Script::Answer(text, finish_reason) => {
                say(&events_tx, text);
                let done = StreamEvent::Done { finish_reason, prompt_tokens: 152, completion_tokens: 30 };
                let _ = events_tx.send(done);
            }
        }
        Ok(SubmissionHandle { req_id: 1, events })
    }

    fn cancel(&self, _req_id: u64) {}

    fn health(&self) -> HealthSnapshot {
        HealthSnapshot::default()
    }

    fn models(&self) -> Vec<ModelEntry> {
        Vec::new()
    }

    fn count_tokens(&self, request: CompletionRequest) -> Result<usize, RejectInfo> {
        Ok(request.messages.len() * 100 + request.chat.tools.len())
    }

    fn prompt_tokens(&self, _req_id: u64) -> Option<usize> {
        Some(152)
    }
}

struct Server {
    http: HttpServer,
    seen: Arc<Mutex<Vec<CompletionRequest>>>,
}

fn server_with(script: Script, config: ServerConfig) -> Server {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let config = ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..config };
    let backend = Scripted { script, seen: Arc::clone(&seen) };
    Server { http: HttpServer::start(config, Arc::new(backend)).expect("server"), seen }
}

fn server(text: &'static str, finish_reason: &'static str) -> Server {
    server_with(Script::Answer(text, finish_reason), ServerConfig::default())
}

impl Server {
    fn post_with(&self, path: &str, headers: &str, body: &str) -> String {
        let mut stream = TcpStream::connect(self.http.local_addr()).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
        let head = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\n{headers}Content-Length: {}\r\n\r\n", body.len());
        stream.write_all(head.as_bytes()).expect("write");
        stream.write_all(body.as_bytes()).expect("write");
        let mut answer = String::new();
        stream.read_to_string(&mut answer).expect("read");
        answer
    }

    fn post(&self, path: &str, body: &str) -> String {
        self.post_with(path, "", body)
    }

    fn asked(&self) -> CompletionRequest {
        self.seen.lock().unwrap().last().expect("a submitted request").clone()
    }
}

fn field<'a>(value: &'a JsonValue, path: &str) -> &'a JsonValue {
    path.split('.').fold(value, |value, key| match value {
        JsonValue::Array(items) => key.parse::<usize>().ok().and_then(|at| items.get(at)).unwrap_or(&JsonValue::Null),
        other => other.as_object().and_then(|object| object.get(key)).unwrap_or(&JsonValue::Null),
    })
}

fn text<'a>(value: &'a JsonValue, path: &str) -> &'a str {
    field(value, path).as_str().unwrap_or("")
}

fn json(source: &str) -> JsonValue {
    parse_json(source).expect("JSON")
}

fn body(answer: &str) -> JsonValue {
    json(answer.split_once("\r\n\r\n").expect("body").1)
}

fn events(stream: &str) -> Vec<(String, JsonValue)> {
    let mut name = String::new();
    let mut events = Vec::new();
    for line in stream.lines() {
        if let Some(found) = line.strip_prefix("event: ") {
            name = found.to_string();
        } else if let Some(data) = line.strip_prefix("data: ") {
            let data = json(data);
            assert_eq!(text(&data, "type"), name);
            events.push((name.clone(), data));
        }
    }
    events
}

fn kind_of(name: &str, data: &JsonValue) -> String {
    let detail = ["item.type", "content_block.type", "delta.type"].map(|path| text(data, path)).concat();
    format!("{name} {detail}").trim().to_string()
}

fn order(stream: &str, additions: &[&str]) -> Vec<String> {
    let mut order: Vec<String> = events(stream).iter().map(|(name, data)| kind_of(name, data)).collect();
    order.retain(|kind| !additions.iter().any(|added| kind.ends_with(added)));
    order.dedup();
    order
}

fn streamed(recorded: &str) -> String {
    let body = json(recorded);
    let fields: Vec<String> = body
        .as_object()
        .expect("object")
        .iter()
        .filter(|(key, _)| *key != "stream")
        .map(|(key, value)| format!("\"{key}\": {}", value.dump()))
        .collect();
    format!("{{{}, \"stream\": true}}", fields.join(", "))
}

fn roles(request: &CompletionRequest) -> Vec<&str> {
    request.messages.iter().map(|message| message.role.as_str()).collect()
}

fn tool_names(request: &CompletionRequest) -> Vec<&str> {
    request.chat.tools.iter().map(|tool| tool.name.as_str()).collect()
}

fn calls(message: &ChatMessage) -> Vec<(&str, String)> {
    message.tool_calls.iter().map(|call| (call.name.as_str(), call.arguments.dump())).collect()
}

#[test]
fn recorded_codex_requests_reach_the_engine_as_chat() {
    let server = server(TEXT, "stop");
    for recorded in [CODEX, CODEX_SMALL] {
        let answer = server.post("/v1/responses", recorded);
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
        let asked = server.asked();
        let names = tool_names(&asked);
        assert!(names.contains(&"exec_command") && names.contains(&"message_user.request_user_input"), "{names:?}");
        assert!(!names.contains(&"web_search"));
        assert_eq!(asked.max_tokens, 8192);
        assert_eq!(asked.chat.thinking, None);
        assert!(asked.chat.grammar.is_some() && asked.stream);
        let roles = roles(&asked);
        assert_eq!(roles[0], "system");
        assert!(roles[1..].iter().all(|role| *role == "user"), "{roles:?}");
        assert_eq!(asked.messages.last().unwrap().content, "Fix the bug in calc.py, then say done.");
    }
}

#[test]
fn a_recorded_codex_conversation_keeps_thinking_calls_and_results_together() {
    let server = server(TEXT, "stop");
    assert!(server.post("/v1/responses", CODEX_TURNS).starts_with("HTTP/1.1 200 OK"));
    let asked = server.asked();
    let turns = &asked.messages[asked.messages.iter().position(|message| message.role == "assistant").unwrap()..];
    let roles: Vec<&str> = turns.iter().map(|message| message.role.as_str()).collect();
    assert_eq!(&roles[..6], ["assistant", "tool", "assistant", "tool", "assistant", "user"]);
    assert_eq!(turns[0].reasoning.as_deref(), Some("The user wants a fix. I should look at the file first."));
    assert_eq!(calls(&turns[0]), [("exec_command", r#"{"cmd": "ls -1"}"#.to_string())]);
    assert!(turns[1].content.contains("README.md"));
    assert_eq!(turns[4].content, "The file adds the numbers correctly now. Done.");
}

#[test]
fn recorded_messages_requests_reach_the_engine_as_chat() {
    let server = server(TEXT, "stop");
    for (recorded, tool, max_tokens) in [(PI, "bash", 4096), (CRUSH, "view", 0), (OPENCODE, "read", 0)] {
        let answer = server.post("/v1/messages?beta=true", recorded);
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
        let (asked, sent) = (server.asked(), json(recorded));
        assert!(tool_names(&asked).contains(&tool), "{:?}", tool_names(&asked));
        assert_eq!(asked.chat.tools.len(), field(&sent, "tools").as_array().unwrap().len());
        assert_eq!(asked.chat.thinking, Some(false));
        assert_eq!(roles(&asked), ["system", "user"]);
        assert!(asked.messages[0].content.starts_with(text(&sent, "system.0.text")));
        assert!(asked.messages[1].content.contains("Fix the bug in calc.py"));
        if max_tokens > 0 {
            assert_eq!(asked.max_tokens, max_tokens);
        }
        assert_eq!(asked.max_tokens as f64, field(&sent, "max_tokens").as_f64().unwrap());
    }
}

#[test]
fn recorded_messages_conversations_keep_thinking_calls_and_results_together() {
    let server = server(TEXT, "stop");
    for recorded in [PI_TURNS, CRUSH_TURNS, OPENCODE_TURNS] {
        assert!(server.post("/v1/messages", recorded).starts_with("HTTP/1.1 200 OK"));
        let asked = server.asked();
        let at = asked.messages.iter().position(|message| message.role == "assistant").unwrap();
        let (call, result) = (&asked.messages[at], &asked.messages[at + 1]);
        assert_eq!(call.reasoning.as_deref(), Some("The user wants a fix. I should look at the file first."));
        assert_eq!(call.tool_calls.len(), 1);
        assert_eq!(result.role, "tool");
        assert!(result.content.contains("def add") || result.content.contains("README"), "{}", result.content);
    }
}

#[test]
fn messages_specific_fields_are_translated() {
    let server = server(TEXT, "stop");
    let sent = r#"{"model":"m","max_tokens":999999,"thinking":{"type":"adaptive"},"stop_sequences":["END"],
        "system":[{"type":"text","text":"x-anthropic-billing-header: cch=1"},{"type":"text","text":"Be brief."}],
        "tool_choice":{"type":"any","disable_parallel_tool_use":true},"metadata":{"user_id":"u"},
        "tools":[{"type":"web_search_20250305","name":"web_search"},{"name":"bash","input_schema":{"type":"object"}}],
        "messages":[{"role":"user","content":"a"},
          {"role":"assistant","content":[{"type":"text","text":"b"}]},
          {"role":"assistant","content":[{"type":"tool_use","id":"t","name":"bash","input":{"command":"x"}}]},
          {"role":"system","content":"note"},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","is_error":true,"content":"no"},
            {"type":"text","text":"again"}]}]}"#;
    let answer = server.post("/v1/messages", sent);
    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    let asked = server.asked();
    assert_eq!(roles(&asked), ["system", "user", "assistant", "tool", "system", "user"]);
    assert_eq!(asked.messages[0].content, "Be brief.");
    assert_eq!(asked.messages[2].content, "b");
    assert_eq!(calls(&asked.messages[2]), [("bash", r#"{"command": "x"}"#.to_string())]);
    assert_eq!(asked.messages[3].content, "Error: no");
    assert_eq!(asked.messages[5].content, "again");
    assert_eq!(tool_names(&asked), ["bash"]);
    assert_eq!(asked.chat.thinking, Some(true));
    let billed = sent.replace("\"system\":[{\"type\":\"text\",\"text\":\"x-anthropic-billing-header: cch=1\"},{\"type\":\"text\",\"text\":\"Be brief.\"}]",
        "\"system\":\"x-anthropic-billing-header: cch=2\\nBe brief.\"");
    server.post("/v1/messages", &billed);
    assert_eq!(server.asked().messages[0].content, "Be brief.");
}

#[test]
fn a_responses_stream_follows_the_recorded_order() {
    let added = ["function_call_arguments.delta", "function_call_arguments.done"];
    let answer = server(SHELL, "stop").post("/v1/responses", &streamed(CODEX));
    assert!(answer.contains("Content-Type: text/event-stream"), "{answer}");
    assert_eq!(order(&answer, &added), order(RESPONSES_STREAM, &added));
    let events = events(&answer);
    for (seq, (_, data)) in events.iter().enumerate() {
        assert_eq!(field(data, "sequence_number").as_f64(), Some(seq as f64));
    }
    assert!(events.iter().any(|(name, _)| name == "response.function_call_arguments.done"));
    let done = &events.last().unwrap().1;
    let call = field(done, "response.output.1");
    assert_eq!(text(call, "type"), "function_call");
    assert_eq!(text(call, "status"), "completed");
    assert_eq!(text(call, "name"), "exec_command");
    assert_eq!(text(call, "arguments"), r#"{"cmd": "ls -1"}"#);
    assert!(text(call, "call_id").starts_with("call_") && !text(done, "response.id").is_empty());
    assert_eq!(field(done, "response.usage.input_tokens").as_f64(), Some(152.0));
    assert_eq!(field(done, "response.usage.total_tokens").as_f64(), Some(182.0));
}

#[test]
fn a_messages_stream_follows_the_recorded_order() {
    let added = ["signature_delta"];
    let server = server(CALL, "stop");
    let answer = server.post("/v1/messages", &streamed(PI));
    assert_eq!(order(&answer, &added), order(MESSAGES_STREAM, &[]));
    let events = events(&answer);
    assert!(events.iter().any(|(_, data)| !text(data, "delta.signature").is_empty()));
    let input: String = events.iter().map(|(_, data)| text(data, "delta.partial_json")).collect();
    assert_eq!(input, r#"{"command": "ls -1"}"#);
    let tail = &events[events.len() - 2].1;
    assert_eq!(text(tail, "delta.stop_reason"), "tool_use");
    assert_eq!(field(tail, "usage.output_tokens").as_f64(), Some(30.0));
    assert_eq!(text(&events[0].1, "message.model"), "qwen3-8b");
    assert_eq!(field(&events[0].1, "message.usage.input_tokens").as_f64(), Some(152.0));
    let id = events.iter().map(|(_, data)| text(data, "content_block.id")).find(|id| !id.is_empty());
    assert!(id.unwrap().starts_with("toolu_"));
}

#[test]
fn text_answers_stream_in_both_forms() {
    let server = server(TEXT, "stop");
    let responses = server.post("/v1/responses", &streamed(CODEX_SMALL));
    assert_eq!(order(&responses, &[]), [
        "response.created",
        "response.output_item.added reasoning",
        "response.reasoning_text.delta",
        "response.output_item.done reasoning",
        "response.output_item.added message",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done message",
        "response.completed",
    ]);
    let messages = server.post("/v1/messages", &streamed(CRUSH));
    assert_eq!(order(&messages, &["signature_delta"]), [
        "message_start",
        "content_block_start thinking",
        "content_block_delta thinking_delta",
        "content_block_stop",
        "content_block_start text",
        "content_block_delta text_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]);
}

#[test]
fn a_cut_answer_is_reported_as_cut_and_the_half_call_is_not_offered() {
    for finish_reason in ["length", "deadline"] {
        let responses = server(CUT_SHELL, finish_reason).post("/v1/responses", &streamed(CODEX));
        let order_seen = order(&responses, &["function_call_arguments.delta"]);
        assert_eq!(order_seen, ["response.created", "response.output_item.added function_call", "response.incomplete"]);
        let last = events(&responses).pop().unwrap().1;
        assert_eq!(text(&last, "response.incomplete_details.reason"), "max_output_tokens");
        assert_eq!(field(&last, "response.output").as_array().unwrap().len(), 0);
        let server = server(CUT_CALL, finish_reason);
        let messages = server.post("/v1/messages", &streamed(PI));
        assert_eq!(order(&messages, &[])[3..], ["content_block_stop", "message_delta", "message_stop"]);
        assert!(messages.contains(r#""stop_reason":"max_tokens""#), "{messages}");
        let whole = body(&server.post("/v1/messages", &streamed(PI).replace("\"stream\": true", "\"stream\": false")));
        assert_eq!(field(&whole, "content").as_array().unwrap().len(), 0);
        assert_eq!(text(&whole, "stop_reason"), "max_tokens");
    }
}

#[test]
fn a_full_context_uses_the_words_the_agents_know() {
    let server = server_with(Script::TooLong, ServerConfig::default());
    let responses = server.post("/v1/responses", &streamed(CODEX));
    assert!(responses.starts_with("HTTP/1.1 400 "), "{responses}");
    assert_eq!(text(&body(&responses), "error.code"), "context_length_exceeded");
    assert_eq!(text(&body(&responses), "error.message"), TOO_LONG);
    let messages = server.post("/v1/messages", &streamed(PI));
    assert!(messages.starts_with("HTTP/1.1 400 "), "{messages}");
    let error = body(&messages);
    assert_eq!(text(&error, "type"), "error");
    assert_eq!(text(&error, "error.type"), "invalid_request_error");
    assert_eq!(text(&error, "error.message"), TOO_LONG);
}

#[test]
fn a_failure_inside_a_stream_has_the_form_of_that_api() {
    let server = server_with(Script::Breaks, ServerConfig::default());
    let responses = server.post("/v1/responses", &streamed(CODEX_SMALL));
    let last = events(&responses).pop().unwrap();
    assert_eq!(last.0, "response.failed");
    assert_eq!(text(&last.1, "response.error.message"), "the card failed");
    let messages = server.post("/v1/messages", &streamed(PI));
    let last = events(&messages).pop().unwrap();
    assert_eq!(last.0, "error");
    assert_eq!(text(&last.1, "error.type"), "api_error");
}

#[test]
fn a_grouped_call_comes_back_as_name_and_namespace() {
    let answer = server(GROUPED, "stop").post("/v1/responses", &streamed(CODEX));
    let last = events(&answer).pop().unwrap().1;
    assert_eq!(text(&last, "response.output.0.name"), "request_user_input");
    assert_eq!(text(&last, "response.output.0.namespace"), "message_user");
    let server = server(TEXT, "stop");
    let history = r#"{"input":[{"type":"message","role":"user","content":"hi"},
        {"type":"configuration_update"},{"type":"compaction_trigger"},
        {"type":"function_call","name":"b","namespace":"a","call_id":"c","arguments":"{\"x\":1}"},
        {"type":"function_call_output","call_id":"c","output":[{"type":"input_text","text":"ok"}]}]}"#;
    let answer = server.post("/v1/responses", history);
    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    let asked = server.asked();
    assert_eq!(calls(&asked.messages[1]), [("a.b", r#"{"x": 1}"#.to_string())]);
    assert_eq!(asked.messages[2].content, "ok");
}

#[test]
fn whole_answers_carry_the_same_items() {
    let server = server(CALL, "stop");
    let answer = body(&server.post("/v1/messages", &streamed(PI).replace("\"stream\": true", "\"stream\": false")));
    assert_eq!(text(&answer, "type"), "message");
    assert_eq!(text(&answer, "content.0.type"), "thinking");
    assert_eq!(text(&answer, "content.0.thinking"), "I should look first.");
    assert_eq!(text(&answer, "content.1.input.command"), "ls -1");
    assert_eq!(text(&answer, "stop_reason"), "tool_use");
    assert_eq!(field(&answer, "usage.input_tokens").as_f64(), Some(152.0));
    let answer = body(&server.post("/v1/responses", r#"{"input":"hi","tools":[{"type":"function","name":"bash"}]}"#));
    assert_eq!(text(&answer, "status"), "completed");
    assert_eq!(text(&answer, "output.1.name"), "bash");
}

#[test]
fn what_cannot_be_done_is_refused_by_name() {
    let server = server(TEXT, "stop");
    let image = r#"{"max_tokens":9,"messages":[{"role":"user","content":[{"type":"image","source":{}}]}]}"#;
    let answer = server.post("/v1/messages", image);
    assert!(answer.starts_with("HTTP/1.1 400 ") && text(&body(&answer), "error.message").contains("'image'"), "{answer}");
    for (sent, expected) in [
        (r#"{"input":[{"type":"message","role":"user","content":[{"type":"input_image"}]}]}"#, "'input_image'"),
        (r#"{"input":[{"type":"item_reference","id":"x"}]}"#, "'item_reference'"),
        (r#"{"input":"hi","previous_response_id":"resp_1"}"#, "'previous_response_id'"),
    ] {
        let answer = server.post("/v1/responses", sent);
        assert!(answer.starts_with("HTTP/1.1 400 "), "{answer}");
        assert!(text(&body(&answer), "error.message").contains(expected), "{answer}");
    }
    assert!(server.seen.lock().unwrap().is_empty());
}

#[test]
fn a_request_without_tools_still_gets_its_thinking_apart() {
    let server = server(TEXT, "stop");
    let answer = body(&server.post("/v1/responses", r#"{"input":"hi","reasoning":{"effort":"none"}}"#));
    assert_eq!(server.asked().chat.thinking, Some(false));
    assert_eq!(text(&answer, "output.0.type"), "reasoning");
    assert_eq!(text(&answer, "output.1.content.0.text"), "Done.");
}

#[test]
fn tokens_are_counted_without_an_answer() {
    let server = server(TEXT, "stop");
    let answer = server.post("/v1/messages/count_tokens?beta=true", PI);
    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    assert_eq!(field(&body(&answer), "input_tokens").as_f64(), Some(204.0));
    assert!(server.seen.lock().unwrap().is_empty());
}

#[test]
fn the_new_routes_keep_every_check() {
    let key = ApiKey::new("test-key").expect("key");
    let server = server_with(Script::Answer(TEXT, "stop"), ServerConfig { api_key: Some(key), ..ServerConfig::default() });
    for path in ["/v1/messages", "/v1/messages/count_tokens", "/v1/responses"] {
        let sent = if path.ends_with("responses") { r#"{"input":"hi"}"# } else { PI };
        assert!(server.post(path, sent).starts_with("HTTP/1.1 401 "), "{path}");
        assert!(server.post_with(path, "x-api-key: wrong\r\n", sent).starts_with("HTTP/1.1 401 "), "{path}");
        for header in ["x-api-key: test-key\r\n", "Authorization: Bearer test-key\r\n"] {
            assert!(server.post_with(path, header, sent).starts_with("HTTP/1.1 200 "), "{path}");
        }
        let elsewhere = "x-api-key: test-key\r\nOrigin: https://evil.example\r\n";
        assert!(server.post_with(path, elsewhere, sent).starts_with("HTTP/1.1 403 "), "{path}");
    }
}

const SCHEMA: &str = r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}"#;

#[test]
fn a_wanted_format_becomes_a_grammar_or_is_refused() {
    let server = server(TEXT, "stop");
    let responses = |format: &str| format!(r#"{{"input":"hi","text":{{"verbosity":"low","format":{format}}}}}"#);
    let messages = |format: &str| {
        format!(r#"{{"max_tokens":9,"messages":[{{"role":"user","content":"hi"}}],"output_config":{{"effort":"high","format":{format}}}}}"#)
    };
    for (path, sent, has_grammar) in [
        ("/v1/responses", responses(&format!(r#"{{"type":"json_schema","name":"n","strict":true,"schema":{SCHEMA}}}"#)), true),
        ("/v1/responses", responses(r#"{"type":"json_object"}"#), true),
        ("/v1/responses", responses(r#"{"type":"text"}"#), false),
        ("/v1/messages", messages(&format!(r#"{{"type":"json_schema","schema":{SCHEMA}}}"#)), true),
    ] {
        let answer = server.post(path, &sent);
        assert!(answer.starts_with("HTTP/1.1 200 "), "{sent}: {answer}");
        assert_eq!(server.asked().chat.grammar.is_some(), has_grammar, "{sent}");
    }
    for (path, sent) in [("/v1/responses", responses(r#"{"type":"grammar"}"#)), ("/v1/messages", messages(r#"{"type":"xml"}"#))] {
        let answer = server.post(path, &sent);
        assert!(answer.starts_with("HTTP/1.1 400 ") && answer.contains("format"), "{sent}: {answer}");
    }
}

#[test]
fn what_would_change_the_answer_and_cannot_be_done_is_refused() {
    let server = server(TEXT, "stop");
    let turn = r#""max_tokens":9,"messages":[{"role":"user","content":"hi"}]"#;
    for (path, sent, named) in [
        ("/v1/responses", r#"{"input":"hi","conversation":"c"}"#.to_string(), "'conversation'"),
        ("/v1/responses", r#"{"input":"hi","prompt":{"id":"p"}}"#.to_string(), "'prompt'"),
        ("/v1/responses", r#"{"input":"hi","background":true}"#.to_string(), "'background'"),
        ("/v1/responses", r#"{"input":"hi","instructions":["be brief"]}"#.to_string(), "'instructions'"),
        ("/v1/responses", r#"{"input":"hi","max_tool_calls":1}"#.to_string(), "'max_tool_calls'"),
        ("/v1/responses", r#"{"input":"hi","top_logprobs":2}"#.to_string(), "'top_logprobs'"),
        ("/v1/responses", r#"{"input":"hi","tools":[{"type":"custom","name":"apply_patch"}]}"#.to_string(), "'custom'"),
        ("/v1/responses", r#"{"input":"hi","tools":[{"type":"image_generation"}]}"#.to_string(), "'image_generation'"),
        ("/v1/messages", format!(r#"{{{turn},"tools":[{{"type":"bash_20250124","name":"bash"}}]}}"#), "'bash_20250124'"),
        ("/v1/messages", format!(r#"{{{turn},"tool_choice":"any"}}"#), "'tool_choice'"),
        ("/v1/messages", format!(r#"{{{turn},"mcp_servers":[{{}}]}}"#), "'mcp_servers'"),
        ("/v1/messages", format!(r#"{{{turn},"container":"c"}}"#), "'container'"),
    ] {
        let answer = server.post(path, &sent);
        assert!(answer.starts_with("HTTP/1.1 400 "), "{sent}: {answer}");
        assert!(text(&body(&answer), "error.message").contains(named), "{sent}: {answer}");
    }
    assert!(server.seen.lock().unwrap().is_empty());
}

#[test]
fn these_fields_are_ignored_on_purpose() {
    let server = server(TEXT, "stop");
    let ask = |path: &str, sent: &str| {
        let answer = server.post(path, sent);
        assert!(answer.starts_with("HTTP/1.1 200 "), "{sent}: {answer}");
        server.asked()
    };
    let plain = ask("/v1/responses", r#"{"input":"hi"}"#);
    for ignored in [
        r#""client_metadata":{}"#, r#""include":["reasoning.encrypted_content"]"#, r#""prompt_cache_key":"k""#,
        r#""store":false"#, r#""metadata":{}"#, r#""user":"u""#, r#""safety_identifier":"s""#,
        r#""service_tier":"auto""#, r#""truncation":"auto""#, r#""stream_options":{}"#, r#""text":{"verbosity":"low"}"#,
        r#""reasoning":{"summary":"auto"}"#, r#""tools":[{"type":"web_search"}]"#, r#""background":false"#,
    ] {
        assert_eq!(ask("/v1/responses", &format!(r#"{{"input":"hi",{ignored}}}"#)), plain, "{ignored}");
    }
    let turn = r#""max_tokens":9,"messages":[{"role":"user","content":"hi"}]"#;
    let plain = ask("/v1/messages", &format!("{{{turn}}}"));
    for ignored in [
        r#""metadata":{}"#, r#""context_management":{}"#, r#""output_config":{"effort":"high"}"#,
        r#""service_tier":"auto""#, r#""anthropic_beta":[]"#, r#""tools":[{"type":"web_search_20250305","name":"web_search"}]"#,
    ] {
        assert_eq!(ask("/v1/messages", &format!("{{{turn},{ignored}}}")), plain, "{ignored}");
    }
}

#[test]
fn tool_results_follow_the_order_of_their_calls() {
    let server = server(TEXT, "stop");
    let results = |asked: &CompletionRequest| -> Vec<String> {
        asked.messages.iter().filter(|message| message.role == "tool").map(|message| message.content.clone()).collect()
    };
    let messages = |first: &str, second: &str| {
        format!(
            r#"{{"max_tokens":9,"messages":[{{"role":"user","content":"hi"}},
            {{"role":"assistant","content":[{{"type":"tool_use","id":"a","name":"f","input":{{}}}},{{"type":"tool_use","id":"b","name":"g","input":{{}}}}]}},
            {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"{first}","content":"of {first}"}},
              {{"type":"tool_result","tool_use_id":"{second}","content":"of {second}"}}]}}]}}"#
        )
    };
    server.post("/v1/messages", &messages("b", "a"));
    assert_eq!(results(&server.asked()), ["of a", "of b"]);
    assert!(server.post("/v1/messages", &messages("a", "z")).starts_with("HTTP/1.1 400 "));
    let call = |id: &str| format!(r#"{{"type":"function_call","name":"f","call_id":"{id}","arguments":"{{}}"}}"#);
    let output = |id: &str| format!(r#"{{"type":"function_call_output","call_id":"{id}","output":"of {id}"}}"#);
    let items = |items: &[String]| format!(r#"{{"input":[{}]}}"#, items.join(","));
    server.post("/v1/responses", &items(&[call("a"), call("b"), output("b"), output("a")]));
    assert_eq!(results(&server.asked()), ["of a", "of b"]);
    let answer = server.post("/v1/responses", &items(&[call("a"), output("z")]));
    assert!(answer.starts_with("HTTP/1.1 400 ") && answer.contains("'z'"), "{answer}");
}

#[test]
fn recordings_in_the_repository_hold_no_borrowed_text() {
    for recorded in [CODEX, CODEX_SMALL, CODEX_TURNS, PI, PI_TURNS, CRUSH, CRUSH_TURNS, OPENCODE, OPENCODE_TURNS] {
        let longest = recorded.lines().map(str::len).max().unwrap_or(0);
        assert!(longest < 140, "{longest}");
    }
}

#[test]
fn the_matched_stop_text_is_named_on_messages_and_not_on_chat() {
    let server = server_with(Script::Stops("Done", "END"), ServerConfig::default());
    let turn = r#""max_tokens":9,"stop_sequences":["END"],"messages":[{"role":"user","content":"hi"}]"#;
    let whole = body(&server.post("/v1/messages", &format!("{{{turn}}}")));
    assert_eq!(server.asked().chat.stop, ["END"]);
    assert_eq!(text(&whole, "stop_reason"), "stop_sequence");
    assert_eq!(text(&whole, "stop_sequence"), "END");
    let stream = server.post("/v1/messages", &format!(r#"{{{turn},"stream":true}}"#));
    let tail = events(&stream).into_iter().find(|(name, _)| name == "message_delta").expect("delta").1;
    assert_eq!(text(&tail, "delta.stop_reason"), "stop_sequence");
    assert_eq!(text(&tail, "delta.stop_sequence"), "END");
    let chat = body(&server.post("/v1/chat/completions", &format!("{{{turn}}}")));
    assert_eq!(text(&chat, "choices.0.finish_reason"), "stop");
}

#[test]
fn a_call_cut_by_a_stop_text_is_not_offered_anywhere() {
    let messages = r#"{"max_tokens":9,"stop_sequences":["-1"],"messages":[{"role":"user","content":"hi"}],
        "tools":[{"name":"bash","input_schema":{"type":"object"}}],"stream":STREAM}"#;
    let chat = r#"{"max_tokens":9,"stop":["-1"],"messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"bash"}}],"stream":STREAM}"#;
    let responses = r#"{"input":"hi","stop":["-1"],"tools":[{"type":"function","name":"bash"}],"stream":STREAM}"#;
    let server = server_with(Script::Stops(CUT_CALL, "-1"), ServerConfig::default());
    for stream in ["true", "false"] {
        for (path, sent) in [("/v1/messages", messages), ("/v1/chat/completions", chat), ("/v1/responses", responses)] {
            let sent = sent.replace("STREAM", stream);
            let answer = server.post(path, &sent);
            assert!(answer.starts_with("HTTP/1.1 200 "), "{answer}");
            let has_call = ["tool_use", "tool_calls", "function_call"].iter().any(|kind| answer.contains(kind));
            assert!(!has_call, "{path}: {answer}");
        }
    }
    let server = server_with(Script::Stops(CALL, "END"), ServerConfig::default());
    let answer = server.post("/v1/messages", &messages.replace("-1", "END").replace("STREAM", "true"));
    let input: String = events(&answer).iter().map(|(_, data)| text(data, "delta.partial_json")).collect();
    assert_eq!(input, r#"{"command": "ls -1"}"#);
}

#[test]
fn messages_with_thinking_enabled_and_no_max_tokens_gets_thinking_budget() {
    let server = server(TEXT, "stop");
    let sent = r#"{"model":"m","thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}]}"#;
    let answer = server.post("/v1/messages", sent);
    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    let asked = server.asked();
    assert_eq!(asked.chat.thinking, Some(true));
    assert_eq!(asked.max_tokens, tandem::server::THINKING_TOKENS);
}

#[test]
fn messages_wire_errors_use_anthropic_envelope() {
    let key = ApiKey::new("test-key").expect("key");
    let server = server_with(Script::Answer(TEXT, "stop"), ServerConfig { api_key: Some(key), ..ServerConfig::default() });
    let unauth = server.post("/v1/messages", PI);
    assert!(unauth.starts_with("HTTP/1.1 401 "), "{unauth}");
    let parsed = body(&unauth);
    assert_eq!(text(&parsed, "type"), "error");
    assert_eq!(text(&parsed, "error.type"), "authentication_error");

    let forbidden = server.post_with("/v1/messages", "x-api-key: test-key\r\nOrigin: https://evil.example\r\n", PI);
    assert!(forbidden.starts_with("HTTP/1.1 403 "), "{forbidden}");
    let parsed = body(&forbidden);
    assert_eq!(text(&parsed, "type"), "error");
    assert_eq!(text(&parsed, "error.type"), "permission_error");
}

#[test]
fn messages_rejects_invalid_thinking_budget_tokens() {
    let server = server(TEXT, "stop");
    let sent = r#"{"model":"m","thinking":{"type":"enabled","budget_tokens":0},"messages":[{"role":"user","content":"hi"}]}"#;
    let answer = server.post("/v1/messages", sent);
    assert!(answer.starts_with("HTTP/1.1 400 "), "{answer}");
    assert!(answer.contains("budget_tokens"), "{answer}");
}
