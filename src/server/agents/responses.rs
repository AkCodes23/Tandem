use std::io;
use std::net::TcpStream;

use crate::json::{JsonObject, JsonValue, json_escape};

use super::super::response::{Failure, request_seed};
use super::{
    Dialect, Kind, Parsed, Part, Server, Totals, Translated, Turns, copy_into, event, function_tool, join_text,
    named_choice, need, objects, quoted, read_object, refuse_present, response_format, run, str_of, string,
    unsupported,
};

const DEFAULT_LENGTH: usize = 8192;
const TEXT_PARTS: [&str; 3] = ["input_text", "output_text", "text"];
const COPIED: [(&str, &str); 7] = [
    ("model", "model"),
    ("stream", "stream"),
    ("max_output_tokens", "max_tokens"),
    ("temperature", "temperature"),
    ("top_p", "top_p"),
    ("parallel_tool_calls", "parallel_tool_calls"),
    ("stop", "stop"),
];

type Grouped = Vec<(String, String, String)>;

pub fn answer(writer: &mut TcpStream, body: &[u8], server: Server) -> io::Result<()> {
    let parsed = read_object(body).and_then(|body| {
        let (translated, grouped) = translate(&body)?;
        let request = translated.into_request(server.max_deadline_ms)?;
        Ok((str_of(&body, "model").unwrap_or("default").to_string(), grouped, request))
    });
    match parsed {
        Ok((model, grouped, request)) => run(writer, request, server, |handle| {
            let (created, seed) = request_seed(handle.req_id);
            Responses { seed, created, model: quoted(&model), grouped, seq: 0 }
        }),
        Err(reason) => Responses::refuse(writer, &Failure::invalid(reason)),
    }
}

fn refuse_unhandled(body: &JsonObject) -> Parsed<()> {
    refuse_present(body, &["previous_response_id", "conversation", "prompt", "max_tool_calls"])?;
    if body.get("background").and_then(JsonValue::as_bool) == Some(true) {
        return Err("'background' is not supported: this server answers on the same connection".to_string());
    }
    if body.get("top_logprobs").and_then(JsonValue::as_f64).is_some_and(|wanted| wanted > 0.0) {
        return Err("'top_logprobs' is not supported".to_string());
    }
    if body.get("instructions").is_some_and(|text| !text.is_null() && text.as_str().is_none()) {
        return Err("'instructions' must be a string".to_string());
    }
    Ok(())
}

fn translate(body: &JsonObject) -> Parsed<(Translated, Grouped)> {
    refuse_unhandled(body)?;
    let mut turns = Turns::default();
    if let Some(instructions) = str_of(body, "instructions").filter(|text| !text.is_empty()) {
        turns.text("system", instructions.to_string());
    }
    match body.get("input") {
        Some(JsonValue::String(text)) => turns.text("user", text.clone()),
        input => {
            for item in objects(input, "input")? {
                read_item(&mut turns, item)?;
            }
        }
    }
    let (tools, grouped) = tools(body)?;
    let mut fields = vec![("messages", turns.into_json()), ("tools", tools)];
    copy_into(&mut fields, body, &COPIED);
    tool_choice(body, &mut fields)?;
    let wanted = body.get("text").and_then(JsonValue::as_object);
    if let Some(format) = response_format(wanted.and_then(|wanted| wanted.get("format")))? {
        fields.push(("response_format", format));
    }
    let effort = body.get("reasoning").and_then(JsonValue::as_object).and_then(|wanted| str_of(wanted, "effort"));
    let thinking = (effort == Some("none")).then_some(false);
    let default_length = body.get("max_output_tokens").is_none_or(JsonValue::is_null).then_some(DEFAULT_LENGTH);
    Ok((Translated { fields, thinking, default_length }, grouped))
}

fn read_item(turns: &mut Turns, item: &JsonObject) -> Parsed<()> {
    match str_of(item, "type").unwrap_or("message") {
        "message" => {
            let content = join_text(item.get("content"), &TEXT_PARTS)?;
            match need(item, "role")? {
                "system" | "developer" => turns.text("system", content),
                "user" => turns.text("user", content),
                "assistant" => turns.say(&content),
                role => return Err(format!("unknown message role '{role}'")),
            }
        }
        "reasoning" => {
            let content = item.get("content").filter(|content| !content.is_null());
            turns.think(&join_text(content, &["reasoning_text", "text"])?);
        }
        "function_call" => {
            let name = need(item, "name")?;
            let name = str_of(item, "namespace").map_or_else(|| name.to_string(), |space| format!("{space}.{name}"));
            turns.call(need(item, "call_id")?, name, string(need(item, "arguments")?));
        }
        "function_call_output" => {
            turns.result(need(item, "call_id")?, join_text(item.get("output"), &TEXT_PARTS)?)?;
        }
        "configuration_update" | "compaction_trigger" => {}
        kind => return Err(unsupported("input item", kind)),
    }
    Ok(())
}

fn tools(body: &JsonObject) -> Parsed<(JsonValue, Grouped)> {
    let (mut tools, mut grouped) = (Vec::new(), Grouped::new());
    for tool in objects(body.get("tools"), "tools")? {
        match need(tool, "type")? {
            "function" => tools.push(function_tool(need(tool, "name")?.to_string(), tool, "parameters")),
            "namespace" => {
                let space = need(tool, "name")?;
                for inner in objects(tool.get("tools"), "tools")? {
                    if need(inner, "type")? != "function" {
                        return Err(unsupported("tool type", need(inner, "type")?));
                    }
                    let name = need(inner, "name")?;
                    let full = format!("{space}.{name}");
                    tools.push(function_tool(full.clone(), inner, "parameters"));
                    grouped.push((full, space.to_string(), name.to_string()));
                }
            }
            kind if kind.starts_with("web_search") => {}
            kind => return Err(unsupported("tool type", kind)),
        }
    }
    Ok((JsonValue::Array(tools), grouped))
}

fn tool_choice(body: &JsonObject, fields: &mut Vec<(&'static str, JsonValue)>) -> Parsed<()> {
    let value = match body.get("tool_choice") {
        None | Some(JsonValue::Null) => return Ok(()),
        Some(JsonValue::Object(choice)) => {
            let name = need(choice, "name")?;
            let space = str_of(choice, "namespace");
            named_choice(space.map_or_else(|| name.to_string(), |space| format!("{space}.{name}")))
        }
        Some(choice) => choice.clone(),
    };
    fields.push(("tool_choice", value));
    Ok(())
}

struct Responses {
    seed: u64,
    created: u64,
    model: String,
    grouped: Grouped,
    seq: u64,
}

impl Responses {
    fn emit(&mut self, name: &str, fields: &str) -> String {
        let seq = self.seq;
        self.seq += 1;
        event(name, &format!(r#","sequence_number":{seq}{fields}"#))
    }

    fn id(&self, prefix: &str, at: usize) -> String {
        format!("{prefix}_{:016x}{at:04x}", self.seed)
    }

    fn item_id(&self, at: usize, part: &Part) -> String {
        let prefix = match part.kind {
            Kind::Reasoning => "rs",
            Kind::Text => "msg",
            Kind::Call(_) => "fc",
        };
        self.id(prefix, at)
    }

    fn item(&self, at: usize, part: &Part, status: &str) -> String {
        let (id, text) = (self.item_id(at, part), json_escape(&part.text));
        match &part.kind {
            Kind::Reasoning => format!(
                r#"{{"type":"reasoning","id":"{id}","summary":[],"content":[{{"type":"reasoning_text","text":"{text}"}}]{status}}}"#
            ),
            Kind::Text => format!(
                r#"{{"type":"message","id":"{id}","role":"assistant","content":[{{"type":"output_text","text":"{text}","annotations":[]}}]{status}}}"#
            ),
            Kind::Call(full) => {
                let grouped = self.grouped.iter().find(|(known, _, _)| known == full);
                let name = grouped.map_or_else(
                    || format!(r#""name":{}"#, quoted(full)),
                    |(_, space, name)| format!(r#""name":{},"namespace":{}"#, quoted(name), quoted(space)),
                );
                let call = self.id("call", at);
                format!(r#"{{"type":"function_call","id":"{id}","call_id":"{call}",{name},"arguments":"{text}"{status}}}"#)
            }
        }
    }

    fn response(&self, status: &str, output: &str, rest: &str) -> String {
        format!(
            r#"{{"id":"resp_{:016x}","object":"response","created_at":{},"model":{},"status":"{status}","output":[{output}]{rest}}}"#,
            self.seed, self.created, self.model
        )
    }

    fn finished(&self, parts: &[Part], totals: Totals) -> (&'static str, String) {
        let output: Vec<String> = parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.is_complete())
            .map(|(at, part)| self.item(at, part, r#","status":"completed""#))
            .collect();
        let mut rest = format!(
            r#","usage":{{"input_tokens":{},"output_tokens":{},"total_tokens":{}}}"#,
            totals.prompt_tokens,
            totals.completion_tokens,
            totals.prompt_tokens + totals.completion_tokens
        );
        let status = if totals.is_cut() { "incomplete" } else { "completed" };
        if totals.is_cut() {
            rest.push_str(r#","incomplete_details":{"reason":"max_output_tokens"}"#);
        }
        (status, self.response(status, &output.join(","), &rest))
    }

    fn lifecycle(&mut self, name: &str, response: &str) -> String {
        self.emit(name, &format!(r#","response":{response}"#))
    }

    fn item_event(&mut self, name: &str, at: usize, item: &str) -> String {
        self.emit(name, &format!(r#","output_index":{at},"item":{item}"#))
    }
}

impl Dialect for Responses {
    fn begin(&mut self) -> String {
        self.lifecycle("response.created", &self.response("in_progress", "", ""))
    }

    fn alive(&self) -> String {
        ": keepalive\n\n".to_string()
    }

    fn opened(&mut self, at: usize, part: &Part) -> String {
        let item = self.item(at, part, r#","status":"in_progress""#);
        self.item_event("response.output_item.added", at, &item)
    }

    fn grew(&mut self, at: usize, part: &Part, piece: &str) -> String {
        let (name, content) = match part.kind {
            Kind::Reasoning => ("response.reasoning_text.delta", r#","content_index":0"#),
            Kind::Text => ("response.output_text.delta", r#","content_index":0"#),
            Kind::Call(_) => ("response.function_call_arguments.delta", ""),
        };
        let id = self.item_id(at, part);
        let delta = quoted(piece);
        self.emit(name, &format!(r#","item_id":"{id}","output_index":{at}{content},"delta":{delta}"#))
    }

    fn closed(&mut self, at: usize, part: &Part) -> String {
        if !part.is_complete() {
            return String::new();
        }
        let id = self.item_id(at, part);
        let text = quoted(&part.text);
        let mut out = match &part.kind {
            Kind::Text => {
                let mut events = self.emit(
                    "response.output_text.done",
                    &format!(r#","item_id":"{id}","output_index":{at},"content_index":0,"text":{text}"#),
                );
                let content_part = format!(r#"{{"type":"output_text","text":{text},"annotations":[]}}"#);
                events.push_str(&self.emit(
                    "response.content_part.done",
                    &format!(r#","item_id":"{id}","output_index":{at},"content_index":0,"part":{content_part}"#),
                ));
                events
            }
            Kind::Call(_) => self.emit(
                "response.function_call_arguments.done",
                &format!(r#","item_id":"{id}","output_index":{at},"arguments":{text}"#),
            ),
            Kind::Reasoning => String::new(),
        };
        out.push_str(&self.item_event("response.output_item.done", at, &self.item(at, part, r#","status":"completed""#)));
        out
    }

    fn end(&mut self, parts: &[Part], totals: Totals) -> String {
        let (status, response) = self.finished(parts, totals);
        self.lifecycle(&format!("response.{status}"), &response)
    }

    fn body(&self, parts: &[Part], totals: Totals) -> String {
        self.finished(parts, totals).1
    }

    fn failed(&mut self, failure: &Failure) -> String {
        let error = format!(r#","error":{{"code":"{}","message":{}}}"#, failure.code, quoted(&failure.message));
        self.lifecycle("response.failed", &self.response("failed", "", &error))
    }

    fn refuse(writer: &mut TcpStream, failure: &Failure) -> io::Result<()> {
        failure.write(writer)
    }
}
