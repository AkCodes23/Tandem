//! Turns an OpenAI-style request into prompt tokens.

use crate::server::chat::{render_chat, writes_every_chat};
use crate::server::http::{ChatMessage, CompletionRequest};
use crate::tokenizer::Tokenizer;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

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
