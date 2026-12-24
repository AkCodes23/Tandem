//! Turns an OpenAI-style request into prompt tokens.

use crate::server::chat::{render_chat, writes_every_chat};
use crate::server::http::{ChatMessage, CompletionRequest, RejectInfo};
use crate::server::request::THINKING_TOKENS;
use crate::tokenizer::Tokenizer;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const MAX_PROMPT_BYTES_PER_TOKEN: usize = 64;
const LEAST_ANSWER_TOKENS: usize = 256;
const LEAST_ANSWER_SHARE: usize = 4;

/// Prompt tokens for `request`.
///
/// A raw `prompt` is encoded as written, control-token spellings included, because that field is
/// the escape hatch for a caller that builds its own template. Message roles and content are
/// encoded as plain text and the ChatML control tokens are added by id, so text from a user
/// cannot open or close a turn.
pub fn build_prompt_tokens(
    tokenizer: &Tokenizer,
    request: &CompletionRequest,
    add_bos: bool,
) -> Result<Vec<u32>, String> {
    if let Some(prompt) = request.prompt.as_deref().filter(|p| !p.is_empty()) {
        return Ok(tokenizer.encode(prompt, add_bos));
    }
    if request.messages.is_empty() {
        return Err("either non-empty 'messages' or 'prompt' is required".to_string());
    }
    let mut tokens = match request.chat.uses_model_template || writes_every_chat(tokenizer) {
        true => render_chat(tokenizer, &request.messages, &request.chat)?,
        false => chatml_tokens(tokenizer, &request.messages)?,
    };
    if add_bos
        && let Some(bos) = tokenizer.bos_token_id()
        && tokens.first().copied() != Some(bos)
    {
        tokens.insert(0, bos);
    }
    Ok(tokens)
}

pub fn count_prompt(
    tokenizer: &Tokenizer,
    request: &CompletionRequest,
    add_bos: bool,
    max_context: usize,
) -> Result<usize, RejectInfo> {
    check_bytes(request, max_context)?;
    let tokens = build_prompt_tokens(tokenizer, request, add_bos).map_err(|reason| RejectInfo::Invalid { reason })?;
    Ok(tokens.len())
}

fn too_long(size: usize, unit: &str, most: usize) -> RejectInfo {
    RejectInfo::TooLong { reason: format!("prompt is too long: {size} {unit} > {most} maximum") }
}

fn check_bytes(request: &CompletionRequest, max_context: usize) -> Result<(), RejectInfo> {
    let max_bytes = max_context.saturating_mul(MAX_PROMPT_BYTES_PER_TOKEN);
    match request.prompt_bytes() > max_bytes {
        true => Err(too_long(request.prompt_bytes(), "bytes", max_bytes)),
        false => Ok(()),
    }
}

pub fn fit_prompt(
    tokenizer: &Tokenizer,
    request: &mut CompletionRequest,
    add_bos: bool,
    max_context: usize,
) -> Result<Vec<u32>, RejectInfo> {
    check_bytes(request, max_context)?;
    let least_answer = LEAST_ANSWER_TOKENS.min(max_context / LEAST_ANSWER_SHARE);
    let may_think = request.chat.thinking.is_none() && request.thinks_first(tokenizer);
    loop {
        if may_think && request.max_tokens < THINKING_TOKENS {
            request.chat.thinking = Some(false);
        }
        let tokens =
            build_prompt_tokens(tokenizer, request, add_bos).map_err(|reason| RejectInfo::Invalid { reason })?;
        let longest = max_context.saturating_sub(request.max_tokens.min(least_answer));
        if tokens.len() > longest {
            return Err(too_long(tokens.len(), "tokens", longest));
        }
        request.max_tokens = request.max_tokens.min(max_context - tokens.len());
        let is_settled = !may_think || request.chat.thinking.is_some() || request.max_tokens >= THINKING_TOKENS;
        if is_settled {
            return Ok(tokens);
        }
    }
}

pub fn next_prompt_start(
    tokenizer: &Tokenizer,
    asked: &CompletionRequest,
    answer: &str,
    add_bos: bool,
) -> Result<Vec<u32>, String> {
    let turns = [ChatMessage::new("assistant", answer), ChatMessage::new("user", "")];
    let messages = asked.messages.iter().cloned().chain(turns).collect();
    let mut tokens = build_prompt_tokens(tokenizer, &CompletionRequest { messages, ..asked.clone() }, add_bos)?;
    let turn_end = tokenizer.token_id(IM_END);
    let known = tokens.iter().rposition(|&token| Some(token) == turn_end).unwrap_or(0);
    tokens.truncate(known);
    Ok(tokens)
}

/// Renders `messages` as a ChatML conversation that ends with an open assistant turn.
fn chatml_tokens(tokenizer: &Tokenizer, messages: &[ChatMessage]) -> Result<Vec<u32>, String> {
    let missing = || {
        format!(
            "this model's vocabulary has no {IM_START} / {IM_END} tokens, so 'messages' cannot be \
             rendered; send a pre-formatted 'prompt' instead"
        )
    };
    let im_start = tokenizer.token_id(IM_START).ok_or_else(missing)?;
    let im_end = tokenizer.token_id(IM_END).ok_or_else(missing)?;

    let mut tokens = Vec::new();
    let mut first_text = true;
    let mut add_text = |text: &str, tokens: &mut Vec<u32>| {
        tokens.extend(tokenizer.encode_plain(text, first_text));
        first_text = false;
    };
    for message in messages {
        tokens.push(im_start);
        add_text(&format!("{}\n{}", message.role, message.content), &mut tokens);
        tokens.push(im_end);
        add_text("\n", &mut tokens);
    }
    tokens.push(im_start);
    add_text("assistant\n", &mut tokens);
    Ok(tokens)
}
