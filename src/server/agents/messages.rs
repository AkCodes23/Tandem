use std::io;
use std::net::TcpStream;
use std::sync::Arc;

use crate::json::{JsonObject, JsonValue, json_escape};

use super::super::response::{Failure, request_seed, write_json_response};
use super::{
    Dialect, Kind, Parsed, Part, Server, Totals, Translated, Turns, copy_into, event, function_tool, join_text,
    named_choice, need, objects, quoted, read_object, refuse_present, response_format, run, str_of, string,
    unsupported,
};

const BILLING_HEAD: &str = "x-anthropic-billing-header";
const SIGNATURE: &str = "tandem";
const SAMPLING: [(&str, &str); 6] = [
    ("model", "model"),
    ("stream", "stream"),
    ("max_tokens", "max_tokens"),
    ("temperature", "temperature"),
    ("top_p", "top_p"),
    ("top_k", "top_k"),
];

pub fn answer(writer: &mut TcpStream, body: &[u8], server: Server) -> io::Result<()> {
    let parsed = read_object(body).and_then(|body| {
        let request = translate(&body)?.into_request(server.max_deadline_ms)?;
        Ok((str_of(&body, "model").unwrap_or("default").to_string(), request))
    });
    match parsed {
        Ok((model, request)) => {
            let backend = Arc::clone(&server.backend);
            run(writer, request, server, |handle| {
                let (_, seed) = request_seed(handle.req_id);
                let input_tokens = backend.prompt_tokens(handle.req_id).unwrap_or(0);
                Messages { seed, model: quoted(&model), stop: None, input_tokens }
            })
        }
        Err(reason) => Messages::refuse(writer, &Failure::invalid(reason)),
    }
}

pub fn count(writer: &mut TcpStream, body: &[u8], server: Server) -> io::Result<()> {
    let request = read_object(body).and_then(|body| translate(&body)?.into_request_for_count(server.max_deadline_ms));
    let counted = match request {
        Ok(request) => server.backend.count_tokens(request).map_err(Failure::from),
        Err(reason) => Err(Failure::invalid(reason)),
    };
    match counted {
        Ok(tokens) => write_json_response(writer, 200, "OK", &[], &format!(r#"{{"input_tokens":{tokens}}}"#)),
        Err(failure) => Messages::refuse(writer, &failure),
    }
}

fn translate(body: &JsonObject) -> Parsed<Translated> {
    refuse_present(body, &["mcp_servers", "container"])?;
    let mut turns = Turns::default();
    let system = system_text(body.get("system"))?;
    if !system.is_empty() {
        turns.text("system", system);
    }
    for message in objects(body.get("messages"), "messages")? {
        read_message(&mut turns, message)?;
    }
    let mut fields = vec![("messages", turns.into_json()), ("tools", tools(body)?)];
    copy_into(&mut fields, body, &SAMPLING);
    tool_choice(body, &mut fields)?;
    let output = body.get("output_config").and_then(JsonValue::as_object);
    if let Some(format) = response_format(output.and_then(|output| output.get("format")))? {
        fields.push(("response_format", format));
    }
    if let Some(stop) = stop_sequences(body)? {
        fields.push(("stop", stop));
    }
    let thinking_obj = body.get("thinking").and_then(JsonValue::as_object);
    if let Some(budget) = thinking_obj.and_then(|thinking| thinking.get("budget_tokens")) {
        let valid = budget.as_f64().is_some_and(|n| n.is_finite() && n >= 1.0 && n.fract() == 0.0);
        if !valid {
            return Err("'thinking.budget_tokens' must be a positive integer".to_string());
        }
    }
    let thinking = thinking_obj.and_then(|thinking| str_of(thinking, "type"));
    let thinking = Some(matches!(thinking, Some("enabled" | "adaptive")));
    Ok(Translated { fields, thinking, default_length: None })
}

fn system_text(system: Option<&JsonValue>) -> Parsed<String> {
    match system {
        Some(JsonValue::String(text)) => Ok(match text.strip_prefix(BILLING_HEAD) {
            Some(rest) => rest.split_once('\n').map_or("", |(_, after)| after).to_string(),
            None => text.clone(),
        }),
        system => {
            let mut texts = Vec::new();
            for block in objects(system, "system")? {
                let text = need(block, "text")?;
                if !text.starts_with(BILLING_HEAD) {
                    texts.push(text);
                }
            }
            Ok(texts.join("\n\n"))
        }
    }
}

fn read_message(turns: &mut Turns, message: &JsonObject) -> Parsed<()> {
    let content = message.get("content");
    match need(message, "role")? {
        "system" => turns.text("system", join_text(content, &["text"])?),
        "user" => read_user(turns, content)?,
        "assistant" => match content {
            Some(JsonValue::String(text)) => turns.say(text),
            content => {
                for block in objects(content, "content")? {
                    read_assistant_block(turns, block)?;
                }
            }
        },
        role => return Err(format!("unknown message role '{role}'")),
    }
    Ok(())
}

fn read_assistant_block(turns: &mut Turns, block: &JsonObject) -> Parsed<()> {
    match need(block, "type")? {
        "text" => turns.say(need(block, "text")?),
        "thinking" => turns.think(need(block, "thinking")?),
        "redacted_thinking" => {}
        "tool_use" => {
            let input = block.get("input").ok_or("a 'tool_use' block needs an 'input' object")?;
            turns.call(need(block, "id")?, need(block, "name")?.to_string(), input.clone());
        }
        kind => return Err(unsupported("content block", kind)),
    }
    Ok(())
}

fn read_user(turns: &mut Turns, content: Option<&JsonValue>) -> Parsed<()> {
    if let Some(JsonValue::String(text)) = content {
        turns.text("user", text.clone());
        return Ok(());
    }
    let (mut texts, mut has_results) = (Vec::new(), false);
    for block in objects(content, "content")? {
        match need(block, "type")? {
            "text" => texts.push(need(block, "text")?),
            "tool_result" => {
                has_results = true;
                let result = join_text(block.get("content"), &["text"])?;
                let is_error = block.get("is_error").and_then(JsonValue::as_bool) == Some(true);
                let result = if is_error { format!("Error: {result}") } else { result };
                turns.result(need(block, "tool_use_id")?, result)?;
            }
            kind => return Err(unsupported("content block", kind)),
        }
    }
    if !texts.is_empty() || !has_results {
        turns.text("user", texts.join("\n"));
    }
    Ok(())
}

fn tools(body: &JsonObject) -> Parsed<JsonValue> {
    let mut tools = Vec::new();
    for tool in objects(body.get("tools"), "tools")? {
        match str_of(tool, "type") {
            Some(kind) if kind.starts_with("web_search") => {}
            None | Some("custom") => tools.push(function_tool(need(tool, "name")?.to_string(), tool, "input_schema")),
            Some(kind) => return Err(unsupported("tool type", kind)),
        }
    }
    Ok(JsonValue::Array(tools))
}

fn tool_choice(body: &JsonObject, fields: &mut Vec<(&'static str, JsonValue)>) -> Parsed<()> {
    let choice = match body.get("tool_choice") {
        None | Some(JsonValue::Null) => return Ok(()),
        Some(choice) => choice.as_object().ok_or("'tool_choice' must be an object")?,
    };
    let value = match need(choice, "type")? {
        "auto" => string("auto"),
        "any" => string("required"),
        "none" => string("none"),
        "tool" => named_choice(need(choice, "name")?.to_string()),
        other => return Err(format!("unknown 'tool_choice' type '{other}'")),
    };
    fields.push(("tool_choice", value));
    if choice.get("disable_parallel_tool_use").and_then(JsonValue::as_bool) == Some(true) {
        fields.push(("parallel_tool_calls", JsonValue::Bool(false)));
    }
    Ok(())
}

fn stop_sequences(body: &JsonObject) -> Parsed<Option<JsonValue>> {
    let refused = || "'stop_sequences' must be an array of non-empty strings".to_string();
    match body.get("stop_sequences") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(stop @ JsonValue::Array(items)) => {
            let is_text = |item: &JsonValue| item.as_str().is_some_and(|text| !text.is_empty());
            let is_valid = items.iter().all(is_text);
            is_valid.then(|| (!items.is_empty()).then(|| stop.clone())).ok_or_else(refused)
        }
        Some(_) => Err(refused()),
    }
}

struct Messages {
    seed: u64,
    model: String,
    stop: Option<String>,
    input_tokens: usize,
}

impl Messages {
    fn block(&self, at: usize, part: &Part, text: &str) -> String {
        match &part.kind {
            Kind::Reasoning => {
                let signature = if text.is_empty() { "" } else { SIGNATURE };
                format!(r#"{{"type":"thinking","thinking":"{}","signature":"{signature}"}}"#, json_escape(text))
            }
            Kind::Text => format!(r#"{{"type":"text","text":"{}"}}"#, json_escape(text)),
            Kind::Call(name) => {
                let input = if text.is_empty() { "{}" } else { text };
                let id = format!("toolu_{:016x}{at:04x}", self.seed);
                format!(r#"{{"type":"tool_use","id":"{id}","name":{},"input":{input}}}"#, quoted(name))
            }
        }
    }

    fn ending(&self, totals: Totals) -> (&'static str, String) {
        match &self.stop {
            Some(text) => ("\"stop_sequence\"", quoted(text)),
            None => (stop_reason(totals), "null".to_string()),
        }
    }

    fn message(&self, content: &str, (stop_reason, stop): (&str, String), totals: Totals) -> String {
        format!(
            r#"{{"id":"msg_{:016x}","type":"message","role":"assistant","model":{},"content":[{content}],"stop_reason":{stop_reason},"stop_sequence":{stop},"usage":{}}}"#,
            self.seed,
            self.model,
            usage(totals)
        )
    }
}

fn usage(totals: Totals) -> String {
    format!(r#"{{"input_tokens":{},"output_tokens":{}}}"#, totals.prompt_tokens, totals.completion_tokens)
}

fn stop_reason(totals: Totals) -> &'static str {
    match totals.finish_reason {
        _ if totals.is_cut() => "\"max_tokens\"",
        "tool_calls" => "\"tool_use\"",
        _ => "\"end_turn\"",
    }
}

fn delta(at: usize, delta: &str) -> String {
    event("content_block_delta", &format!(r#","index":{at},"delta":{{{delta}}}"#))
}

fn error_of(failure: &Failure) -> String {
    let kind = match failure.status {
        400 => "invalid_request_error",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        _ => "api_error",
    };
    format!(r#""error":{{"type":"{kind}","message":"{}"}}"#, json_escape(&failure.message))
}

impl Dialect for Messages {
    fn begin(&mut self) -> String {
        let initial = Totals { finish_reason: "stop", prompt_tokens: self.input_tokens, completion_tokens: 0 };
        event("message_start", &format!(r#","message":{}"#, self.message("", ("null", "null".to_string()), initial)))
    }

    fn alive(&self) -> String {
        event("ping", "")
    }

    fn opened(&mut self, at: usize, part: &Part) -> String {
        let block = self.block(at, part, "");
        event("content_block_start", &format!(r#","index":{at},"content_block":{block}"#))
    }

    fn grew(&mut self, at: usize, part: &Part, piece: &str) -> String {
        let piece = quoted(piece);
        delta(at, &match part.kind {
            Kind::Reasoning => format!(r#""type":"thinking_delta","thinking":{piece}"#),
            Kind::Text => format!(r#""type":"text_delta","text":{piece}"#),
            Kind::Call(_) => format!(r#""type":"input_json_delta","partial_json":{piece}"#),
        })
    }

    fn closed(&mut self, at: usize, part: &Part) -> String {
        let signature = match part.kind {
            Kind::Reasoning => delta(at, &format!(r#""type":"signature_delta","signature":"{SIGNATURE}""#)),
            _ => String::new(),
        };
        signature + &event("content_block_stop", &format!(r#","index":{at}"#))
    }

    fn end(&mut self, _parts: &[Part], totals: Totals) -> String {
        let (reason, stop) = self.ending(totals);
        let fields = format!(r#","delta":{{"stop_reason":{reason},"stop_sequence":{stop}}},"usage":{}"#, usage(totals));
        event("message_delta", &fields) + &event("message_stop", "")
    }

    fn body(&self, parts: &[Part], totals: Totals) -> String {
        let blocks: Vec<String> = parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.is_complete())
            .map(|(at, part)| self.block(at, part, &part.text))
            .collect();
        self.message(&blocks.join(","), self.ending(totals), totals)
    }

    fn stopped(&mut self, text: &str) {
        self.stop = Some(text.to_string());
    }

    fn failed(&mut self, failure: &Failure) -> String {
        event("error", &format!(",{}", error_of(failure)))
    }

    fn refuse(writer: &mut TcpStream, failure: &Failure) -> io::Result<()> {
        let body = format!(r#"{{"type":"error",{}}}"#, error_of(failure));
        let seconds = failure.retry_after_ms.map(|ms| ms.div_ceil(1000).max(1).to_string());
        let seconds = seconds.or_else(|| (failure.status == 503).then(|| "1".to_string()));
        let headers: Vec<(&str, &str)> = seconds.iter().map(|wait| ("Retry-After", wait.as_str())).collect();
        write_json_response(writer, failure.status, failure.phrase, &headers, &body)
    }
}
