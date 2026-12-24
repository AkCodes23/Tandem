use crate::tokenizer::Tokenizer;

use super::{ChatMessage, ChatOptions, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, can_think};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const MARKERS: [&str; 8] = [
    IM_START, IM_END, TOOL_CALL_OPEN, TOOL_CALL_CLOSE, THINK_OPEN, THINK_CLOSE, "<tool_response>", "</tool_response>",
];
const QWEN_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
    You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name and \
    arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n";
const CALL_EXAMPLE: &str = "{\"name\": <function-name>, \"arguments\": <args-json-object>}";
const NO_THOUGHT: &str = "<think>\n\n</think>\n\n";
const MINICPM5_MARK: &str = "<tool_def_sep>";
const DOUBLED_BRACES: &str = "{{\\\"name\\\": <function-name>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Qwen25,
    Qwen3,
    MiniCpm5,
}

pub fn writes_every_chat(tokenizer: &Tokenizer) -> bool {
    matches!(family_of(tokenizer), Ok(Family::MiniCpm5 | Family::Qwen3))
}

fn family_of(tokenizer: &Tokenizer) -> Result<Family, String> {
    let template = tokenizer.chat_template().unwrap_or_default();
    let has_turns = [IM_START, IM_END].iter().all(|name| tokenizer.token_id(name).is_some());
    if has_turns && can_think(tokenizer) && template.contains(MINICPM5_MARK) {
        return Ok(Family::MiniCpm5);
    }
    let can_call = [TOOL_CALL_OPEN, TOOL_CALL_CLOSE]
        .iter()
        .all(|name| tokenizer.token_id(name).is_some_and(|id| tokenizer.is_marker_token(id)));
    let is_known = has_turns && can_call && template.contains(TOOL_CALL_OPEN) && template.contains("<args-json-object>");
    match is_known {
        true if can_think(tokenizer) => Ok(Family::Qwen3),
        true if template.contains(QWEN_SYSTEM) => Ok(Family::Qwen25),
        _ => Err("tools are supported for the Qwen2.5 and Qwen3 chat templates, and this model has another one"
            .to_string()),
    }
}

struct Writer<'a> {
    tokenizer: &'a Tokenizer,
    tokens: Vec<u32>,
    text: String,
}

impl Writer<'_> {
    fn content(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn template(&mut self, mut text: &str) {
        while let Some((at, name, id)) = self.next_marker(text) {
            self.content(&text[..at]);
            self.flush();
            self.tokens.push(id);
            text = &text[at + name.len()..];
        }
        self.content(text);
    }

    fn next_marker(&self, text: &str) -> Option<(usize, &'static str, u32)> {
        let found = MARKERS.iter().filter_map(|name| {
            let id = self.tokenizer.token_id(name).filter(|&id| self.tokenizer.is_special_token(id))?;
            Some((text.find(name)?, *name, id))
        });
        found.min_by_key(|(at, _, _)| *at)
    }

    fn flush(&mut self) {
        let first = self.tokens.is_empty();
        self.tokens.extend(self.tokenizer.encode_plain(&std::mem::take(&mut self.text), first));
    }
}

pub fn render_chat(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    options: &ChatOptions,
) -> Result<Vec<u32>, String> {
    let family = family_of(tokenizer)?;
    let mut writer = Writer { tokenizer, tokens: Vec::new(), text: String::new() };
    if family == Family::MiniCpm5 {
        check_has_no_tools(messages, options)?;
        writer.tokens.extend(tokenizer.bos_token_id());
    }
    write_system(&mut writer, family, messages, options);
    let last_query = last_query(messages);
    for (at, message) in messages.iter().enumerate() {
        match message.role.as_str() {
            "system" if at == 0 => {}
            "tool" => write_tool_result(&mut writer, messages, at),
            "assistant" if family == Family::Qwen3 => {
                write_thinking_turn(&mut writer, message, at > last_query, at + 1 == messages.len());
            }
            "assistant" if family == Family::MiniCpm5 => write_minicpm5_turn(&mut writer, message),
            "assistant" if !message.tool_calls.is_empty() => write_calling_turn(&mut writer, message),
            role => {
                writer.template(IM_START);
                writer.content(&format!("{role}\n{}", message.content));
                writer.template("<|im_end|>\n");
            }
        }
    }
    writer.template("<|im_start|>assistant\n");
    if family != Family::Qwen25 && options.thinking == Some(false) {
        writer.template(NO_THOUGHT);
    } else if family == Family::MiniCpm5 && options.grammar.is_none() {
        writer.template("<think>\n");
    }
    writer.flush();
    Ok(writer.tokens)
}

fn write_system(writer: &mut Writer, family: Family, messages: &[ChatMessage], options: &ChatOptions) {
    let given = messages.first().filter(|message| message.role == "system").map(|message| message.content.as_str());
    let system = match family {
        Family::Qwen25 => Some(given.unwrap_or(QWEN_SYSTEM)),
        Family::Qwen3 | Family::MiniCpm5 => given,
    };
    if system.is_none() && options.tools.is_empty() {
        return;
    }
    writer.template("<|im_start|>system\n");
    writer.content(system.unwrap_or_default());
    if !options.tools.is_empty() {
        writer.template(if system.is_some() { "\n\n" } else { "" });
        writer.template(TOOLS_HEAD);
        for tool in &options.tools {
            writer.content("\n");
            writer.content(&tool.definition.dump());
        }
        writer.template(TOOLS_TAIL);
        let doubled = writer.tokenizer.chat_template().is_some_and(|template| template.contains(DOUBLED_BRACES));
        writer.template(&if doubled { format!("{{{CALL_EXAMPLE}}}") } else { CALL_EXAMPLE.to_string() });
        writer.template("\n</tool_call>");
    }
    writer.template("<|im_end|>\n");
}

fn last_query(messages: &[ChatMessage]) -> usize {
    let is_query = |message: &ChatMessage| {
        let has = |tag| message.content.contains(tag);
        message.role == "user" && !(has("<tool_response>") && has("</tool_response>"))
    };
    messages.iter().rposition(is_query).unwrap_or(messages.len().saturating_sub(1))
}

fn write_tool_result(writer: &mut Writer, messages: &[ChatMessage], at: usize) {
    let is_tool = |at: Option<usize>| at.and_then(|at| messages.get(at)).is_some_and(|message| message.role == "tool");
    if !is_tool(at.checked_sub(1)) {
        writer.template("<|im_start|>user");
    }
    writer.template("\n<tool_response>\n");
    writer.content(&messages[at].content);
    writer.template("\n</tool_response>");
    if !is_tool(Some(at + 1)) {
        writer.template("<|im_end|>\n");
    }
}

fn write_call(writer: &mut Writer, name: &str, arguments: &str) {
    writer.template("<tool_call>\n");
    writer.content(&format!("{{\"name\": \"{name}\", \"arguments\": {arguments}}}"));
    writer.template("\n</tool_call>");
}

fn write_calling_turn(writer: &mut Writer, message: &ChatMessage) {
    writer.template("<|im_start|>assistant");
    if !message.content.is_empty() {
        writer.content("\n");
        writer.content(&message.content);
    }
    for call in &message.tool_calls {
        writer.content("\n");
        write_call(writer, &call.name, &call.arguments.dump());
    }
    writer.template("<|im_end|>\n");
}

fn write_thinking_turn(writer: &mut Writer, message: &ChatMessage, is_after_query: bool, is_last: bool) {
    let (reasoning, content) = split_reasoning(message);
    writer.template("<|im_start|>assistant\n");
    if is_after_query && (is_last || !reasoning.is_empty()) {
        writer.template("<think>\n");
        writer.content(reasoning.trim_matches('\n'));
        writer.template("\n</think>\n\n");
        writer.content(content.trim_start_matches('\n'));
    } else {
        writer.content(content);
    }
    for (at, call) in message.tool_calls.iter().enumerate() {
        if at > 0 || !content.is_empty() {
            writer.content("\n");
        }
        let arguments = call.written.clone().unwrap_or_else(|| call.arguments.dump());
        write_call(writer, &call.name, &arguments);
    }
    writer.template("<|im_end|>\n");
}

fn check_has_no_tools(messages: &[ChatMessage], options: &ChatOptions) -> Result<(), String> {
    let has_calls = messages.iter().any(|message| message.role == "tool" || !message.tool_calls.is_empty());
    match has_calls || !options.tools.is_empty() {
        true => Err("tools are supported for the Qwen2.5 and Qwen3 chat templates, not for MiniCPM5".to_string()),
        false => Ok(()),
    }
}

fn write_minicpm5_turn(writer: &mut Writer, message: &ChatMessage) {
    let (reasoning, content) = split_reasoning(message);
    writer.template("<|im_start|>assistant\n");
    if !reasoning.is_empty() {
        writer.template("<think>\n");
        writer.content(reasoning.trim_matches('\n'));
        writer.template("\n</think>\n\n");
        writer.content(content.trim_start_matches('\n'));
    } else if ![THINK_OPEN, THINK_CLOSE].iter().any(|tag| content.contains(tag)) {
        writer.template(NO_THOUGHT);
        writer.content(content.trim_start_matches('\n'));
    } else {
        writer.content(content);
    }
    writer.template("<|im_end|>\n");
}

fn split_reasoning(message: &ChatMessage) -> (&str, &str) {
    let content = message.content.as_str();
    if let Some(reasoning) = &message.reasoning {
        return (reasoning, content);
    }
    let (Some((before, _)), Some((_, after))) = (content.split_once(THINK_CLOSE), content.rsplit_once(THINK_CLOSE)) else {
        return ("", content);
    };
    let before = before.trim_end_matches('\n');
    let reasoning = before.rsplit_once(THINK_OPEN).map_or(before, |(_, reasoning)| reasoning);
    (reasoning.trim_start_matches('\n'), after.trim_start_matches('\n'))
}
