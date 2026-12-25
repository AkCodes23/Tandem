use crate::json::{JsonObject, JsonValue, parse_json};
use crate::tokenizer::Tokenizer;

use super::chat::{
    ChatMessage, ChatOptions, ToolCall, ToolChoice, can_think, check_name, compile_output, parse_response_format, parse_tool_choice,
    parse_tools,
};

const MAX_MODEL_NAME_BYTES: usize = 256;
const DEFAULT_MAX_TOKENS: usize = 1024;
pub const THINKING_TOKENS: usize = 3072;
const MAX_STOP_TEXTS: usize = 16;
const MAX_STOP_BYTES: usize = 256;
const MAX_EXACT_INT_F64: f64 = 9_007_199_254_740_992.0;

type Parsed<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, PartialEq)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub prompt: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: Option<u64>,
    pub stream: bool,
    pub deadline_ms: Option<u64>,
    pub chat: ChatOptions,
}

impl CompletionRequest {
    pub fn prompt_bytes(&self) -> usize {
        let messages: usize = self.messages.iter().map(message_bytes).sum();
        let tools: usize = self.chat.tools.iter().map(|tool| tool.definition.dump().len()).sum();
        messages + tools + self.prompt.as_ref().map_or(0, String::len)
    }

    pub fn thinks_first(&self, tokenizer: &Tokenizer) -> bool {
        let is_chat = self.prompt.is_none();
        self.chat.thinking.unwrap_or(is_chat) && can_think(tokenizer)
    }
}

fn message_bytes(message: &ChatMessage) -> usize {
    let arguments = |call: &ToolCall| call.written.as_ref().map_or_else(|| call.arguments.dump().len(), String::len);
    let calls: usize = message.tool_calls.iter().map(|call| call.name.len() + arguments(call)).sum();
    message.role.len() + message.content.len() + message.reasoning.as_ref().map_or(0, String::len) + calls
}

pub fn parse_completion_request(input: &str, max_deadline_ms: u64) -> Parsed<CompletionRequest> {
    let body = parse_json(input)?;
    let obj = body.as_object().ok_or_else(|| "request body must be a JSON object".to_string())?;
    completion_request(obj, max_deadline_ms)
}

pub fn completion_request(obj: &JsonObject, max_deadline_ms: u64) -> Parsed<CompletionRequest> {
    build_completion_request(obj, max_deadline_ms, true)
}

pub fn completion_request_without_grammar(obj: &JsonObject, max_deadline_ms: u64) -> Parsed<CompletionRequest> {
    build_completion_request(obj, max_deadline_ms, false)
}

fn build_completion_request(
    obj: &JsonObject,
    max_deadline_ms: u64,
    compile_grammar: bool,
) -> Parsed<CompletionRequest> {
    let model = obj.get("model").and_then(JsonValue::as_str).unwrap_or("default").to_string();
    if model.len() > MAX_MODEL_NAME_BYTES {
        return Err(format!("'model' must be at most {MAX_MODEL_NAME_BYTES} bytes"));
    }
    if parse_count(obj, "n", 1)? != 1 {
        return Err("'n' must be 1".to_string());
    }
    let messages = parse_messages(obj)?;
    let prompt = parse_prompt(obj, &messages)?;
    let chat = parse_chat_options(obj, &messages, compile_grammar)?;
    if prompt.is_some() && chat.uses_model_template {
        return Err("'tools' need 'messages', not 'prompt'".to_string());
    }
    let default_length = if chat.thinking == Some(true) { THINKING_TOKENS } else { DEFAULT_MAX_TOKENS };
    let top_p = parse_bounded_f32(obj, "top_p", 1.0, 1.0)?;
    if top_p <= 0.0 {
        return Err("'top_p' must be a finite number in (0.0, 1.0]".to_string());
    }
    Ok(CompletionRequest {
        model,
        messages,
        prompt,
        max_tokens: parse_max_tokens(obj)?.unwrap_or(default_length),
        temperature: parse_bounded_f32(obj, "temperature", 2.0, 0.0)?,
        top_p,
        top_k: parse_count(obj, "top_k", 0)?,
        seed: parse_seed(obj)?,
        stream: parse_flag(obj, "stream")?.unwrap_or(false),
        deadline_ms: parse_deadline(obj, max_deadline_ms)?,
        chat,
    })
}

fn parse_chat_options(obj: &JsonObject, messages: &[ChatMessage], compile_grammar: bool) -> Parsed<ChatOptions> {
    let mut tools = parse_tools(obj)?;
    let choice = parse_tool_choice(obj, &tools)?;
    let format = parse_response_format(obj)?;
    let parallel = parse_flag(obj, "parallel_tool_calls")?.unwrap_or(true);
    let thinking = parse_thinking(obj)?;
    let mut relaxed = Vec::new();
    let grammar = if compile_grammar {
        compile_output(&tools, &choice, parallel, format.as_ref(), &mut relaxed)?
    } else {
        None
    };
    if choice == ToolChoice::None {
        tools.clear();
    }
    let has_calls = messages.iter().any(|message| message.role == "tool" || !message.tool_calls.is_empty());
    let uses_model_template = !tools.is_empty() || has_calls || (thinking.is_some() && !messages.is_empty());
    if uses_model_template {
        check_roles(messages)?;
    }
    Ok(ChatOptions { tools, grammar, thinking, uses_model_template, relaxed, stop: parse_stop(obj)? })
}

fn parse_stop(obj: &JsonObject) -> Parsed<Vec<String>> {
    let texts = match obj.get("stop") {
        None | Some(JsonValue::Null) => return Ok(Vec::new()),
        Some(JsonValue::Array(texts)) => texts.iter().map(|text| text.as_str().map(str::to_string)).collect(),
        Some(text) => text.as_str().map(|text| vec![text.to_string()]),
    };
    let is_valid = |texts: &Vec<String>| {
        texts.len() <= MAX_STOP_TEXTS && texts.iter().all(|text| (1..=MAX_STOP_BYTES).contains(&text.len()))
    };
    texts.filter(is_valid).ok_or_else(|| {
        format!("'stop' must be a string or up to {MAX_STOP_TEXTS} strings of 1 to {MAX_STOP_BYTES} bytes")
    })
}

fn check_roles(messages: &[ChatMessage]) -> Parsed<()> {
    const ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];
    match messages.iter().find(|message| !ROLES.contains(&message.role.as_str())) {
        Some(message) => Err(format!("unknown message role '{}'", message.role)),
        None => Ok(()),
    }
}

fn parse_thinking(obj: &JsonObject) -> Parsed<Option<bool>> {
    let options = match obj.get("chat_template_kwargs") {
        None | Some(JsonValue::Null) => return Ok(None),
        Some(JsonValue::Object(options)) => options,
        Some(_) => return Err("'chat_template_kwargs' must be an object".to_string()),
    };
    match options.iter().find(|(key, _)| *key != "enable_thinking") {
        Some((key, _)) => Err(format!("unsupported 'chat_template_kwargs' key '{key}'")),
        None => parse_flag(options, "enable_thinking"),
    }
}

fn parse_messages(obj: &JsonObject) -> Parsed<Vec<ChatMessage>> {
    let Some(messages) = obj.get("messages") else {
        return Ok(Vec::new());
    };
    let items = messages.as_array().ok_or_else(|| "'messages' must be an array".to_string())?;
    items.iter().map(parse_message).collect()
}

fn parse_message(item: &JsonValue) -> Parsed<ChatMessage> {
    let message = item.as_object().ok_or_else(|| "each message must be an object".to_string())?;
    let role = message
        .get("role")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "message missing string 'role'".to_string())?;
    let role = if role == "developer" { "system" } else { role };
    let tool_calls = parse_tool_calls(message, role)?;
    let content = match message.get("content") {
        Some(JsonValue::String(text)) => text.clone(),
        Some(JsonValue::Array(parts)) => join_text_parts(parts)?,
        None | Some(JsonValue::Null) if !tool_calls.is_empty() => String::new(),
        _ => return Err("message missing string 'content'".to_string()),
    };
    let reasoning = match message.get("reasoning_content") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(text)) => Some(text.clone()),
        Some(_) => return Err("'reasoning_content' must be a string".to_string()),
    };
    if role == "tool" && message.get("tool_call_id").is_some_and(|id| id.as_str().is_none()) {
        return Err("'tool_call_id' must be a string".to_string());
    }
    Ok(ChatMessage { role: role.to_string(), content, reasoning, tool_calls })
}

fn join_text_parts(parts: &[JsonValue]) -> Parsed<String> {
    let texts: Option<Vec<&str>> = parts
        .iter()
        .map(|part| {
            let part = part.as_object()?;
            let is_text = part.get("type").and_then(JsonValue::as_str) == Some("text");
            part.get("text").and_then(JsonValue::as_str).filter(|_| is_text)
        })
        .collect();
    texts.map(|texts| texts.concat()).ok_or_else(|| "only 'text' content parts are supported".to_string())
}

fn parse_tool_calls(message: &JsonObject, role: &str) -> Parsed<Vec<ToolCall>> {
    let calls = match message.get("tool_calls") {
        None | Some(JsonValue::Null) => return Ok(Vec::new()),
        Some(JsonValue::Array(calls)) => calls,
        Some(_) => return Err("'tool_calls' must be an array".to_string()),
    };
    if role != "assistant" && !calls.is_empty() {
        return Err("only assistant messages may carry 'tool_calls'".to_string());
    }
    calls.iter().map(parse_tool_call).collect()
}

fn parse_tool_call(call: &JsonValue) -> Parsed<ToolCall> {
    let function = call.as_object().and_then(|call| call.get("function")).and_then(JsonValue::as_object);
    let function = function.ok_or_else(|| "each tool call needs a 'function' object".to_string())?;
    let name = function.get("name").and_then(JsonValue::as_str);
    let name = name.ok_or_else(|| "each tool call needs a string 'function.name'".to_string())?;
    check_name(name)?;
    let (arguments, written) = match function.get("arguments") {
        Some(JsonValue::String(text)) if text.trim().is_empty() => (JsonValue::Object(JsonObject::default()), None),
        Some(JsonValue::String(text)) => match parse_json(text) {
            Ok(arguments) => (arguments, Some(text.clone())),
            Err(_) => (JsonValue::String(text.clone()), None),
        },
        Some(arguments @ JsonValue::Object(_)) => (arguments.clone(), None),
        _ => return Err(format!("the call to '{name}' needs 'function.arguments' as a JSON string")),
    };
    Ok(ToolCall { name: name.to_string(), arguments, written })
}

fn parse_prompt(obj: &JsonObject, messages: &[ChatMessage]) -> Parsed<Option<String>> {
    let prompt = match obj.get("prompt") {
        Some(JsonValue::String(text)) => Some(text.clone()),
        Some(JsonValue::Null) | None => None,
        Some(_) => return Err("'prompt' must be a string".to_string()),
    };
    let has_prompt = prompt.as_deref().is_some_and(|prompt| !prompt.is_empty());
    match (messages.is_empty(), has_prompt) {
        (true, false) => Err("either non-empty 'messages' or 'prompt' is required".to_string()),
        (false, true) => Err("send either 'messages' or 'prompt', not both".to_string()),
        _ => Ok(prompt.filter(|_| has_prompt)),
    }
}

fn parse_flag(obj: &JsonObject, key: &str) -> Parsed<Option<bool>> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(format!("'{key}' must be a boolean")),
    }
}

fn parse_positive(obj: &JsonObject, key: &str) -> Parsed<Option<u64>> {
    match opt_number(obj, key)? {
        None => Ok(None),
        Some(n) if n >= 1.0 && n.fract() == 0.0 => Ok(Some(n as u64)),
        Some(_) => Err(format!("'{key}' must be a positive integer")),
    }
}

fn parse_max_tokens(obj: &JsonObject) -> Parsed<Option<usize>> {
    let newer = parse_positive(obj, "max_completion_tokens")?;
    let older = parse_positive(obj, "max_tokens")?;
    Ok(newer.or(older).map(|count| usize::try_from(count).unwrap_or(usize::MAX)))
}

fn parse_deadline(obj: &JsonObject, max_deadline_ms: u64) -> Parsed<Option<u64>> {
    match parse_positive(obj, "deadline_ms")? {
        Some(deadline) if deadline > max_deadline_ms => {
            Err(format!("'deadline_ms' may be at most {max_deadline_ms} on this server"))
        }
        deadline => Ok(deadline),
    }
}

fn opt_number(obj: &JsonObject, key: &str) -> Parsed<Option<f64>> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(n)) => Ok(Some(n.value())),
        Some(_) => Err(format!("'{key}' must be a number")),
    }
}

fn parse_bounded_f32(obj: &JsonObject, key: &str, max: f32, default: f32) -> Parsed<f32> {
    let Some(raw) = opt_number(obj, key)? else {
        return Ok(default);
    };
    let value = raw as f32;
    if !value.is_finite() || value < 0.0 || value > max {
        return Err(format!("'{key}' must be a finite number in 0.0..={max}"));
    }
    Ok(value)
}

fn parse_count(obj: &JsonObject, key: &str, default: usize) -> Parsed<usize> {
    let Some(raw) = opt_number(obj, key)? else {
        return Ok(default);
    };
    if raw < 0.0 || raw.fract() != 0.0 || raw >= usize::MAX as f64 {
        return Err(format!("'{key}' must be a non-negative integer"));
    }
    Ok(raw as usize)
}

fn parse_seed(obj: &JsonObject) -> Parsed<Option<u64>> {
    let Some(raw) = opt_number(obj, "seed")? else {
        return Ok(None);
    };
    if raw < 0.0 || raw.fract() != 0.0 || raw >= MAX_EXACT_INT_F64 {
        return Err("'seed' must be a non-negative integer below 2^53".to_string());
    }
    Ok(Some(raw as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":
        {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#;

    fn parse(body: &str) -> Parsed<CompletionRequest> {
        parse_completion_request(body, 600_000)
    }

    fn with(fields: &str) -> Parsed<CompletionRequest> {
        parse(&format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{fields}}}"#))
    }

    #[test]
    fn a_call_that_was_cut_does_not_lock_the_chat() {
        for cut in ["", r#"{\"city\": \"Par"#, "{} trailing"] {
            let call = format!(r#"{{"id":"c","type":"function","function":{{"name":"f","arguments":"{cut}"}}}}"#);
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","tool_calls":[{call}]}}]}}"#);
            let call = parse(&body).unwrap().messages[1].tool_calls[0].clone();
            let text = parse_json(&format!("\"{cut}\"")).unwrap();
            let expected = if cut.is_empty() { JsonValue::Object(JsonObject::default()) } else { text };
            assert_eq!((call.arguments, call.written), (expected, None), "{cut}");
        }
    }

    #[test]
    fn padded_call_arguments_count_towards_the_prompt_size() {
        let request = |padding: usize| {
            let arguments = format!(r#"{{{}\"city\":1}}"#, " ".repeat(padding));
            let call = format!(r#"{{"id":"c","type":"function","function":{{"name":"f","arguments":"{arguments}"}}}}"#);
            parse(&format!(r#"{{"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","tool_calls":[{call}]}}]}}"#))
        };
        let (short, long) = (request(0).unwrap().prompt_bytes(), request(50_000).unwrap().prompt_bytes());
        assert_eq!(long - short, 50_000);
    }

    #[test]
    fn json_parser_handles_escapes_surrogates_and_nested_chat_payload() {
        let payload = r#"{
            "model": "qwen2.5-0.5b",
            "messages": [{"role": "user", "content": "Hi\n\"world\" \u0041 \uD83D\uDE00"}],
            "max_tokens": 64,
            "temperature": 0.25,
            "stream": true,
            "deadline_ms": 5000
        }"#;
        let req = parse(payload).unwrap();
        assert_eq!(req.model, "qwen2.5-0.5b");
        assert_eq!(req.messages, [ChatMessage::new("user", "Hi\n\"world\" A \u{1F600}")]);
        assert_eq!(req.max_tokens, 64);
        assert!((req.temperature - 0.25).abs() < 1e-6);
        assert!(req.stream);
        assert_eq!(req.deadline_ms, Some(5000));
        assert!(req.chat.is_plain());

        assert!(parse_json("{").is_err());
        assert!(parse(r#"{"max_tokens": 0, "prompt": "x"}"#).is_err());
        assert!(parse(r#"{"model": "x"}"#).is_err());
    }

    #[test]
    fn oversized_or_ambiguous_payloads_are_refused() {
        let long_model = format!(r#"{{"model":"{}","prompt":"a"}}"#, "m".repeat(MAX_MODEL_NAME_BYTES + 1));
        assert!(parse(&long_model).unwrap_err().contains("'model'"));
        let both = r#"{"prompt":"a","messages":[{"role":"user","content":"b"}]}"#;
        assert!(parse(both).unwrap_err().contains("not both"));
        assert!(with(r#","deadline_ms":600001"#).unwrap_err().contains("at most 600000"));
        assert_eq!(with(r#","deadline_ms":600000"#).unwrap().deadline_ms, Some(600_000));
    }

    #[test]
    fn agent_style_messages_are_accepted() {
        let body = r#"{"messages":[
            {"role":"developer","content":[{"type":"text","text":"Be "},{"type":"text","text":"brief."}]},
            {"role":"user","content":"Weather?"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
              "function":{"name":"get_weather","arguments":"{\"b\": 1.0, \"a\":[2]}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"sunny"}],
            "max_completion_tokens":99,"max_tokens":7,"stream_options":{"include_usage":true}}"#;
        let req = parse(body).unwrap();
        assert_eq!(req.messages[0], ChatMessage::new("system", "Be brief."));
        assert_eq!(req.messages[2].tool_calls[0].arguments.dump(), r#"{"b": 1.0, "a": [2]}"#);
        assert!(req.chat.uses_model_template && req.chat.grammar.is_none());
        assert_eq!(req.max_tokens, 99);
    }

    #[test]
    fn stop_texts_are_read_and_several_answers_are_refused() {
        let stop = |field: &str| with(&format!(r#","stop":{field}"#)).map(|request| request.chat.stop);
        assert_eq!(stop(r#""END""#).unwrap(), ["END"]);
        assert_eq!(stop(r#"["a","b"]"#).unwrap(), ["a", "b"]);
        assert!(stop("null").unwrap().is_empty());
        for bad in ["3", "\"\"", r#"[""]"#, "[1]"] {
            assert!(stop(bad).unwrap_err().contains("'stop'"), "{bad}");
        }
        assert!(with(r#","n":1"#).is_ok());
        assert!(with(r#","n":2"#).unwrap_err().contains("'n'"));
    }

    #[test]
    fn a_request_without_a_length_gets_one_that_holds_an_answer() {
        let length = |fields: &str| with(fields).unwrap().max_tokens;
        let switch = |on: bool| format!(r#","chat_template_kwargs":{{"enable_thinking":{on}}}"#);
        assert_eq!(length(""), DEFAULT_MAX_TOKENS);
        assert_eq!(length(&format!(r#","tools":[{WEATHER}]"#)), DEFAULT_MAX_TOKENS);
        assert_eq!(length(&switch(false)), DEFAULT_MAX_TOKENS);
        assert_eq!(length(&switch(true)), THINKING_TOKENS);
        assert_eq!(length(&format!(r#"{},"max_tokens":9"#, switch(true))), 9);
    }

    #[test]
    fn tool_choice_none_hides_the_tools() {
        let req = with(&format!(r#","tools":[{WEATHER}],"tool_choice":"none""#)).unwrap();
        assert!(req.chat.tools.is_empty() && req.chat.grammar.is_none());
        assert!(with(r#","tools":[]"#).unwrap().chat.is_plain());
        assert!(with(r#","response_format":{"type":"text"}"#).unwrap().chat.is_plain());
    }

    #[test]
    fn bad_tool_and_format_fields_are_refused_by_name() {
        let named = |choice: &str| format!(r#","tools":[{WEATHER}],"tool_choice":{choice}"#);
        for (fields, expected) in [
            (r#","tools":{}"#.to_string(), "'tools' must be an array"),
            (r#","tools":[{"type":"web"}]"#.to_string(), "tools[0]: only tools of type 'function'"),
            (r#","tools":[{"type":"function","function":{"name":"a b"}}]"#.to_string(), "a function name must be"),
            (format!(r#","tools":[{WEATHER},{WEATHER}]"#), "used twice"),
            (r#","tool_choice":"required""#.to_string(), "needs a non-empty 'tools'"),
            (named(r#""sometimes""#), "unknown 'tool_choice'"),
            (named(r#"{"type":"function","function":{"name":"other"}}"#), "not in 'tools'"),
            (named(r#"{"name":"get_weather"}"#), "must look like"),
            (r#","response_format":{"type":"yaml"}"#.to_string(), "'response_format.type'"),
            (r#","response_format":{"type":"json_schema","json_schema":{"name":"x"}}"#.to_string(), "is missing"),
            (r#","response_format":{"type":"json_object","schema":{"type":"string","pattern":"a"}}"#.to_string(), "'pattern' at '#'"),
            (r#","parallel_tool_calls":1"#.to_string(), "'parallel_tool_calls' must be a boolean"),
            (r#","chat_template_kwargs":{"x":1}"#.to_string(), "key 'x'"),
            (r#","max_completion_tokens":0"#.to_string(), "'max_completion_tokens' must be a positive"),
            (r#","top_p":0.0"#.to_string(), "'top_p'"),
            (r#","top_p":-0.1"#.to_string(), "'top_p'"),
            (r#","top_p":1.1"#.to_string(), "'top_p'"),
        ] {
            let reason = with(&fields).expect_err(&fields);
            assert!(reason.contains(expected), "{fields}: {reason}");
        }
        let strict = WEATHER.replace(r#""description""#, r#""strict":true,"description""#).replace(r#""string""#, r#""string","format":"x""#);
        assert!(with(&format!(r#","tools":[{strict}]"#)).unwrap_err().contains("'format' at"));
        let loose = strict.replace(r#""strict":true,"#, "");
        let relaxed = with(&format!(r#","tools":[{loose}]"#)).unwrap().chat.relaxed;
        assert_eq!(relaxed, ["get_weather: 'format' at '#/properties/city'"]);
        let messages = r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#;
        assert!(parse(messages).unwrap_err().contains("only 'text'"));
        let prompt = format!(r#"{{"prompt":"x","tools":[{WEATHER}]}}"#);
        assert!(parse(&prompt).unwrap_err().contains("need 'messages'"));
    }
}
