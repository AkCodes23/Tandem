mod messages;
mod responses;

use std::io;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::json::{JsonObject, JsonValue, json_escape, parse_json};

use super::chat::Delta;
use super::http::{CompletionRequest, EngineBackend, SubmissionHandle};
use super::request::{completion_request, completion_request_without_grammar};
use super::response::{self, Failure, Format, Output};

type Parsed<T> = std::result::Result<T, String>;

const RESPONSES: &str = "/v1/responses";
const MESSAGES: &str = "/v1/messages";
const COUNT_TOKENS: &str = "/v1/messages/count_tokens";

pub fn is_route(path: &str) -> bool {
    [RESPONSES, MESSAGES, COUNT_TOKENS].contains(&path)
}

pub struct Server {
    pub backend: Arc<dyn EngineBackend>,
    pub shutdown: Arc<AtomicBool>,
    pub max_deadline_ms: u64,
}

pub fn answer(writer: &mut TcpStream, path: &str, body: &[u8], server: Server) -> io::Result<()> {
    match path {
        RESPONSES => responses::answer(writer, body, server),
        COUNT_TOKENS => messages::count(writer, body, server),
        _ => messages::answer(writer, body, server),
    }
}

struct Translated {
    fields: Vec<(&'static str, JsonValue)>,
    thinking: Option<bool>,
    default_length: Option<usize>,
}

impl Translated {
    fn into_fields(mut self) -> (JsonObject, Option<bool>) {
        let deferred_thinking = if self.thinking == Some(true) {
            self.fields.push(("chat_template_kwargs", node([("enable_thinking", JsonValue::Bool(true))])));
            None
        } else {
            self.thinking
        };
        (self.fields.into_iter().map(|(key, value)| (key.to_string(), value)).collect(), deferred_thinking)
    }

    fn into_request(self, max_deadline_ms: u64) -> Parsed<CompletionRequest> {
        let default_length = self.default_length;
        let (fields, deferred_thinking) = self.into_fields();
        let mut request = completion_request(&fields, max_deadline_ms)?;
        if let Some(thinking) = deferred_thinking {
            request.chat.thinking = Some(thinking);
        }
        if let Some(length) = default_length {
            request.max_tokens = length;
        }
        Ok(request)
    }

    fn into_request_for_count(self, max_deadline_ms: u64) -> Parsed<CompletionRequest> {
        let (fields, deferred_thinking) = self.into_fields();
        let mut request = completion_request_without_grammar(&fields, max_deadline_ms)?;
        if let Some(thinking) = deferred_thinking {
            request.chat.thinking = Some(thinking);
        }
        Ok(request)
    }
}

fn read_object(body: &[u8]) -> Parsed<JsonObject> {
    let body = std::str::from_utf8(body).map_err(|_| "request body must be valid UTF-8".to_string())?;
    match parse_json(body)? {
        JsonValue::Object(object) => Ok(object),
        _ => Err("request body must be a JSON object".to_string()),
    }
}

fn string(text: impl Into<String>) -> JsonValue {
    JsonValue::String(text.into())
}

fn node<const N: usize>(pairs: [(&str, JsonValue); N]) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(key, value)| (key.to_string(), value)).collect())
}

fn str_of<'a>(object: &'a JsonObject, key: &str) -> Option<&'a str> {
    object.get(key).and_then(JsonValue::as_str)
}

fn need<'a>(object: &'a JsonObject, key: &str) -> Parsed<&'a str> {
    str_of(object, key).ok_or_else(|| format!("a string '{key}' is missing"))
}

fn objects<'a>(value: Option<&'a JsonValue>, what: &str) -> Parsed<Vec<&'a JsonObject>> {
    let refused = || format!("'{what}' must be an array of objects");
    match value {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => items.iter().map(|item| item.as_object().ok_or_else(refused)).collect(),
        Some(_) => Err(refused()),
    }
}

fn unsupported(what: &str, kind: &str) -> String {
    format!("unsupported {what} '{kind}': this server reads text and function calls only")
}

fn join_text(content: Option<&JsonValue>, kinds: &[&str]) -> Parsed<String> {
    if let Some(JsonValue::String(text)) = content {
        return Ok(text.clone());
    }
    let mut texts = Vec::new();
    for part in objects(content, "content")? {
        match need(part, "type")? {
            kind if kinds.contains(&kind) => texts.push(need(part, "text")?),
            kind => return Err(unsupported("content part", kind)),
        }
    }
    Ok(texts.join("\n"))
}

fn copy_into(fields: &mut Vec<(&'static str, JsonValue)>, source: &JsonObject, keys: &[(&str, &'static str)]) {
    for (from, to) in keys {
        if let Some(value) = source.get(from).filter(|value| !value.is_null()) {
            fields.push((to, value.clone()));
        }
    }
}

fn refuse_present(object: &JsonObject, keys: &[&str]) -> Parsed<()> {
    let is_set = |key: &&&str| {
        object.get(key).is_some_and(|value| !value.is_null() && value.as_array().is_none_or(|items| !items.is_empty()))
    };
    match keys.iter().find(is_set) {
        Some(key) => Err(format!("'{key}' is not supported by this server, which keeps no state and runs no tools")),
        None => Ok(()),
    }
}

fn response_format(format: Option<&JsonValue>) -> Parsed<Option<JsonValue>> {
    let format = match format {
        None | Some(JsonValue::Null) => return Ok(None),
        Some(format) => format.as_object().ok_or("'format' must be an object")?,
    };
    match need(format, "type")? {
        "text" => Ok(None),
        "json_object" => Ok(Some(node([("type", string("json_object"))]))),
        "json_schema" => {
            let mut wrapper = Vec::new();
            copy_into(&mut wrapper, format, &[("schema", "schema"), ("strict", "strict")]);
            let wrapper = wrapper.into_iter().map(|(key, value)| (key.to_string(), value)).collect();
            Ok(Some(node([("type", string("json_schema")), ("json_schema", JsonValue::Object(wrapper))])))
        }
        kind => Err(format!("unsupported 'format' type '{kind}'")),
    }
}

fn function_tool(name: String, source: &JsonObject, schema: &str) -> JsonValue {
    let mut function = vec![("name", string(name))];
    copy_into(&mut function, source, &[("description", "description")]);
    if let Some(schema) = source.get(schema) {
        function.push(("parameters", schema.clone()));
    }
    if source.get("strict").and_then(JsonValue::as_bool) == Some(true) {
        function.push(("strict", JsonValue::Bool(true)));
    }
    let function = function.into_iter().map(|(key, value)| (key.to_string(), value)).collect();
    node([("type", string("function")), ("function", JsonValue::Object(function))])
}

fn named_choice(name: String) -> JsonValue {
    node([("type", string("function")), ("function", node([("name", string(name))]))])
}

enum Turn {
    Text { role: &'static str, content: String },
    Assistant { content: String, reasoning: String, calls: Vec<(String, JsonValue)> },
    Result { call_at: usize, content: String },
}

#[derive(Default)]
struct Turns(Vec<Turn>);

fn append(to: &mut String, text: &str, gap: &str) {
    if !to.is_empty() && !text.is_empty() {
        to.push_str(gap);
    }
    to.push_str(text);
}

impl Turns {
    fn text(&mut self, role: &'static str, text: String) {
        let is_leading = self.0.iter().all(|turn| matches!(turn, Turn::Text { role: "system", .. }));
        match self.0.last_mut() {
            Some(Turn::Text { content, .. }) if role == "system" && is_leading => append(content, &text, "\n\n"),
            _ => self.0.push(Turn::Text { role, content: text }),
        }
    }

    fn assistant(&mut self) -> (&mut String, &mut String, &mut Vec<(String, JsonValue)>) {
        if !matches!(self.0.last(), Some(Turn::Assistant { .. })) {
            self.0.push(Turn::Assistant { content: String::new(), reasoning: String::new(), calls: Vec::new() });
        }
        match self.0.last_mut() {
            Some(Turn::Assistant { content, reasoning, calls }) => (content, reasoning, calls),
            _ => unreachable!("an assistant turn was just pushed"),
        }
    }

    fn say(&mut self, text: &str) {
        append(self.assistant().0, text, "\n");
    }

    fn think(&mut self, text: &str) {
        append(self.assistant().1, text, "\n");
    }

    fn call(&mut self, id: &str, name: String, arguments: JsonValue) {
        let function = node([("name", string(name)), ("arguments", arguments)]);
        self.assistant().2.push((id.to_string(), node([("function", function)])));
    }

    fn result(&mut self, id: &str, content: String) -> Parsed<()> {
        let called = self.0.iter().enumerate().rev().find_map(|(at, turn)| match turn {
            Turn::Assistant { calls, .. } => Some((at, calls.iter().position(|(known, _)| known == id)?)),
            _ => None,
        });
        let (turn_at, call_at) = called.ok_or_else(|| format!("the tool result for '{id}' matches no call"))?;
        let mut at = turn_at + 1;
        while matches!(self.0.get(at), Some(Turn::Result { call_at: earlier, .. }) if *earlier <= call_at) {
            at += 1;
        }
        self.0.insert(at, Turn::Result { call_at, content });
        Ok(())
    }

    fn into_json(self) -> JsonValue {
        let turns = self.0.into_iter().map(|turn| match turn {
            Turn::Text { role, content } => node([("role", string(role)), ("content", string(content))]),
            Turn::Result { content, .. } => node([("role", string("tool")), ("content", string(content))]),
            Turn::Assistant { content, reasoning, calls } => {
                let mut fields = vec![("role", string("assistant")), ("content", string(content))];
                if !reasoning.is_empty() {
                    fields.push(("reasoning_content", string(reasoning)));
                }
                if !calls.is_empty() {
                    let calls = calls.into_iter().map(|(_, call)| call).collect();
                    fields.push(("tool_calls", JsonValue::Array(calls)));
                }
                JsonValue::Object(fields.into_iter().map(|(key, value)| (key.to_string(), value)).collect())
            }
        });
        JsonValue::Array(turns.collect())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Text,
    Call(String),
}

struct Part {
    kind: Kind,
    text: String,
}

impl Part {
    fn is_complete(&self) -> bool {
        !matches!(self.kind, Kind::Call(_)) || parse_json(&self.text).is_ok()
    }
}

#[derive(Clone, Copy)]
struct Totals {
    finish_reason: &'static str,
    prompt_tokens: usize,
    completion_tokens: usize,
}

impl Totals {
    fn is_cut(&self) -> bool {
        [super::engine_loop::FINISH_LENGTH, super::engine_loop::FINISH_DEADLINE].contains(&self.finish_reason)
    }
}

trait Dialect {
    fn begin(&mut self) -> String;
    fn alive(&self) -> String;
    fn opened(&mut self, at: usize, part: &Part) -> String;
    fn grew(&mut self, at: usize, part: &Part, piece: &str) -> String;
    fn closed(&mut self, at: usize, part: &Part) -> String;
    fn end(&mut self, parts: &[Part], totals: Totals) -> String;
    fn body(&self, parts: &[Part], totals: Totals) -> String;
    fn failed(&mut self, failure: &Failure) -> String;
    fn stopped(&mut self, _text: &str) {}
    fn refuse(writer: &mut TcpStream, failure: &Failure) -> io::Result<()>;
}

struct Assembled<D> {
    dialect: D,
    parts: Vec<Part>,
    is_open: bool,
    totals: Totals,
}

impl<D: Dialect> Assembled<D> {
    fn new(dialect: D) -> Self {
        let totals = Totals { finish_reason: "stop", prompt_tokens: 0, completion_tokens: 0 };
        Self { dialect, parts: Vec::new(), is_open: false, totals }
    }

    fn close(&mut self) -> String {
        let was_open = std::mem::take(&mut self.is_open);
        match self.parts.last().filter(|_| was_open) {
            Some(part) => self.dialect.closed(self.parts.len() - 1, part),
            None => String::new(),
        }
    }

    fn open(&mut self, kind: Kind) -> String {
        let mut out = self.close();
        self.parts.push(Part { kind, text: String::new() });
        self.is_open = true;
        let at = self.parts.len() - 1;
        out.push_str(&self.dialect.opened(at, &self.parts[at]));
        out
    }

    fn grow(&mut self, kind: Option<Kind>, piece: &str) -> String {
        if piece.is_empty() {
            return String::new();
        }
        let is_same = |kind: &Kind| self.is_open && self.parts.last().is_some_and(|part| part.kind == *kind);
        let mut out = match kind {
            Some(kind) if !is_same(&kind) => self.open(kind),
            _ => String::new(),
        };
        let Some(at) = self.parts.len().checked_sub(1) else {
            return out;
        };
        self.parts[at].text.push_str(piece);
        out.push_str(&self.dialect.grew(at, &self.parts[at], piece));
        out
    }
}

impl<D: Dialect> Format for Assembled<D> {
    fn start(&mut self) -> String {
        self.dialect.begin()
    }

    fn delta(&mut self, delta: &Delta) -> String {
        match delta {
            Delta::Reasoning(text) => self.grow(Some(Kind::Reasoning), text),
            Delta::Content(text) => self.grow(Some(Kind::Text), text),
            Delta::CallStart { name, .. } => self.open(Kind::Call(name.clone())),
            Delta::Arguments { text, .. } => self.grow(None, text),
        }
    }

    fn alive(&mut self) -> String {
        self.dialect.alive()
    }

    fn finish(&mut self, finish_reason: &'static str, prompt_tokens: usize, completion_tokens: usize) -> String {
        self.totals = Totals { finish_reason, prompt_tokens, completion_tokens };
        let mut out = self.close();
        out.push_str(&self.dialect.end(&self.parts, self.totals));
        out
    }

    fn body(&self) -> String {
        self.dialect.body(&self.parts, self.totals)
    }

    fn failed(&mut self, failure: &Failure) -> String {
        self.dialect.failed(failure)
    }

    fn stopped(&mut self, text: &str) {
        self.dialect.stopped(text);
    }

    fn refuse(writer: &mut TcpStream, failure: &Failure) -> io::Result<()> {
        D::refuse(writer, failure)
    }
}

fn event(name: &str, fields: &str) -> String {
    format!("event: {name}\ndata: {{\"type\":\"{name}\"{fields}}}\n\n")
}

fn quoted(text: &str) -> String {
    format!("\"{}\"", json_escape(text))
}

fn run<D: Dialect>(
    writer: &mut TcpStream,
    request: CompletionRequest,
    server: Server,
    dialect: impl FnOnce(&SubmissionHandle) -> D,
) -> io::Result<()> {
    let output = Output::parsing(&request.chat);
    let format = |handle: &SubmissionHandle| Assembled::new(dialect(handle));
    response::answer(writer, request, output, server.backend, server.shutdown, format)
}
