mod output;
mod template;
mod tools;

use std::sync::Arc;

use crate::grammar::Grammar;
use crate::json::JsonValue;
use crate::tokenizer::Tokenizer;

pub use output::{Delta, OutputParser};
pub use template::{render_chat, writes_every_chat};
pub use tools::{Tool, ToolChoice, check_name, compile_output, parse_response_format, parse_tool_choice, parse_tools};

pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: JsonValue,
    pub written: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into(), ..Self::default() }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatOptions {
    pub tools: Vec<Tool>,
    pub grammar: Option<Arc<Grammar>>,
    pub thinking: Option<bool>,
    pub uses_model_template: bool,
    pub has_default_length: bool,
    pub relaxed: Vec<String>,
}

impl ChatOptions {
    pub fn is_plain(&self) -> bool {
        self.grammar.is_none() && !self.uses_model_template
    }
}

pub fn ends_in_open_thinking(tokenizer: &Tokenizer, prompt: &[u32]) -> bool {
    let marker = tokenizer.token_id(THINK_OPEN);
    marker.is_some() && prompt.iter().rev().nth(1).copied() == marker
}

pub fn can_think(tokenizer: &Tokenizer) -> bool {
    let has_marker = |name| tokenizer.token_id(name).is_some_and(|id| tokenizer.is_marker_token(id));
    has_marker(THINK_OPEN)
        && has_marker(THINK_CLOSE)
        && tokenizer.chat_template().is_some_and(|template| template.contains("enable_thinking"))
}
