use std::collections::HashMap;

use crate::error::{Result, TandemError};
use crate::gguf::{GgufFile, GgufValue};

mod bpe;
mod nfc;
mod pretokenize;
mod spm;
mod text_stream;
mod unicode_letters;
mod unicode_nfc;

use bpe::BpeMerges;
pub use pretokenize::PreTokenizerStyle;
use pretokenize::{build_byte_unicode_tables, pretokenize};
pub use text_stream::TextStream;

/// Control tokens that end a turn or a document in the model families this engine loads. A model
/// can emit any of them, whichever one its metadata names as `eos`.
const STOP_TOKEN_NAMES: [&str; 8] = [
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    "<|end|>",
    "<end_of_turn>",
    "</s>",
];

const SPM_SPACE: char = '\u{2581}';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    ByteLevelBpe,
    SentencePiece,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl TokenType {
    fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }

    fn is_special(self) -> bool {
        matches!(self, Self::Control | Self::UserDefined)
    }
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    kind: TokenizerKind,
    pre_style: PreTokenizerStyle,
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    token_types: Vec<TokenType>,
    scores: Vec<f32>,
    merges: BpeMerges,
    special_tokens: Vec<(String, u32)>,
    special_first_bytes: [bool; 256],
    unicode_to_byte: HashMap<char, u8>,
    spm_byte_tokens: [Option<u32>; 256],
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    stop_token_ids: Vec<u32>,
    unk_token_id: Option<u32>,
    add_bos_token: bool,
    add_space_prefix: bool,
    chat_template: Option<String>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model = gguf
            .get_metadata("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .unwrap_or("gpt2");

        let pre = gguf
            .get_metadata("tokenizer.ggml.pre")
            .and_then(GgufValue::as_str);

        let token_values = gguf
            .get_metadata("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_string_array)
            .ok_or_else(|| {
                TandemError::invalid_input(
                    "tokenizer.from_gguf",
                    "missing or invalid 'tokenizer.ggml.tokens' string array",
                )
            })?;

        if token_values.is_empty() {
            return Err(TandemError::invalid_input(
                "tokenizer.from_gguf",
                "'tokenizer.ggml.tokens' must be non-empty",
            ));
        }

        let tokens: Vec<String> = token_values.into_iter().map(ToOwned::to_owned).collect();

        let merges: Vec<String> = gguf
            .get_metadata("tokenizer.ggml.merges")
            .and_then(GgufValue::as_string_array)
            .map(|arr| arr.into_iter().map(ToOwned::to_owned).collect())
            .unwrap_or_default();

        let scores: Vec<f32> = gguf
            .get_metadata("tokenizer.ggml.scores")
            .and_then(GgufValue::as_f32_array)
            .unwrap_or_default();

        let token_types: Vec<TokenType> = gguf
            .get_metadata("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_i32_array)
            .map(|arr| arr.into_iter().map(TokenType::from_i32).collect())
            .unwrap_or_else(|| vec![TokenType::Normal; tokens.len()]);

        let bos_token_id = gguf
            .get_metadata("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u32);
        let eos_token_id = gguf
            .get_metadata("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u32);
        let unk_token_id = gguf
            .get_metadata("tokenizer.ggml.unknown_token_id")
            .and_then(GgufValue::as_u32);
        let add_bos_token = gguf
            .get_metadata("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(bos_token_id.is_some());
        let add_space_prefix = gguf
            .get_metadata("tokenizer.ggml.add_space_prefix")
            .and_then(GgufValue::as_bool)
            .unwrap_or(model == "llama" || model == "spm");
        let chat_template = gguf
            .get_metadata("tokenizer.chat_template")
            .and_then(GgufValue::as_str)
            .map(ToOwned::to_owned);

        let kind = if !merges.is_empty() || model == "gpt2" || model == "bpe" {
            TokenizerKind::ByteLevelBpe
        } else if model == "llama" || model == "gemma" || model == "spm" {
            TokenizerKind::SentencePiece
        } else {
            return Err(TandemError::invalid_input(
                "tokenizer.from_gguf",
                format!("unsupported tokenizer.ggml.model '{model}'"),
            ));
        };

        let pre_style = match (kind, pre) {
            // SentencePiece files do not use a byte-level pre-tokenizer, and many carry no `pre`
            // key or a name that means nothing here. The value is unused, so it is not checked.
            (TokenizerKind::SentencePiece, _) => PreTokenizerStyle::Gpt2,
            (TokenizerKind::ByteLevelBpe, Some(name)) => PreTokenizerStyle::from_gguf_pre(name)?,
            (TokenizerKind::ByteLevelBpe, None) => {
                eprintln!(
                    "warning: this GGUF names no tokenizer.ggml.pre, so text is split with the \
                     gpt-2 pre-tokenizer; a model built for another one will see different tokens"
                );
                PreTokenizerStyle::Gpt2
            }
        };

        let mut tokenizer = Self::from_parts(
            kind,
            pre_style,
            tokens,
            merges,
            scores,
            token_types,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
            chat_template,
        )?;
        let turn_ends = ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"];
        let ids = turn_ends.iter().filter_map(|key| gguf.get_metadata(key)?.as_u32());
        tokenizer.stop_token_ids.extend(ids);
        Ok(tokenizer)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        kind: TokenizerKind,
        pre_style: PreTokenizerStyle,
        tokens: Vec<String>,
        merges: Vec<String>,
        scores: Vec<f32>,
        mut token_types: Vec<TokenType>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        unk_token_id: Option<u32>,
        add_bos_token: bool,
        add_space_prefix: bool,
        chat_template: Option<String>,
    ) -> Result<Self> {
        if tokens.is_empty() {
            return Err(TandemError::invalid_input(
                "Tokenizer::from_parts",
                "vocabulary must be non-empty",
            ));
        }
        if token_types.len() != tokens.len() {
            token_types.resize(tokens.len(), TokenType::Normal);
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut spm_byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();

        for (idx, tok) in tokens.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| {
                TandemError::invalid_input("Tokenizer::from_parts", "vocab size exceeds u32")
            })?;
            token_to_id.entry(tok.clone()).or_insert(id);

            if let Some(byte_val) = parse_spm_hex_byte(tok) {
                spm_byte_tokens[byte_val as usize] = Some(id);
            }

            let is_bos_or_eos = bos_token_id == Some(id) || eos_token_id == Some(id);
            if (token_types[idx].is_special() || is_bos_or_eos) && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }

        // Longest special token first so overlapping delimiters match deterministically.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let stop_token_ids = special_tokens
            .iter()
            .filter(|(name, id)| {
                eos_token_id == Some(*id) || STOP_TOKEN_NAMES.contains(&name.as_str())
            })
            .map(|&(_, id)| id)
            .collect();

        let mut special_first_bytes = [false; 256];
        for (name, _) in &special_tokens {
            special_first_bytes[usize::from(name.as_bytes()[0])] = true;
        }

        let (byte_to_unicode, unicode_to_byte) = build_byte_unicode_tables();
        let merges = BpeMerges::new(&merges, &token_to_id, tokens.len() as u32, &byte_to_unicode);

        let normalized_scores = if scores.len() == tokens.len() {
            scores
        } else {
            (0..tokens.len()).map(|i| -(i as f32)).collect()
        };

        Ok(Self {
            kind,
            pre_style,
            tokens,
            token_to_id,
            token_types,
            scores: normalized_scores,
            merges,
            special_tokens,
            special_first_bytes,
            unicode_to_byte,
            spm_byte_tokens,
            bos_token_id,
            eos_token_id,
            stop_token_ids,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
            chat_template,
        })
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn unk_token_id(&self) -> Option<u32> {
        self.unk_token_id
    }

    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Whether generation ends at this token. Its text is not part of the answer.
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_token_ids.contains(&token_id)
    }

    pub fn is_special_token(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.token_types.len() {
            return false;
        }
        self.token_types[idx].is_special()
            || self.bos_token_id == Some(token_id)
            || self.eos_token_id == Some(token_id)
    }

    pub fn is_marker_token(&self, token_id: u32) -> bool {
        self.token_types.get(token_id as usize) == Some(&TokenType::UserDefined)
    }

    pub fn append_text_bytes(&self, token_id: u32, out: &mut Vec<u8>) {
        let (Some(piece), Some(kind)) = (self.token_str(token_id), self.token_types.get(token_id as usize)) else {
            return;
        };
        if self.is_special_token(token_id) || !matches!(kind, TokenType::Normal | TokenType::Byte) {
            return;
        }
        if self.kind == TokenizerKind::SentencePiece {
            match parse_spm_hex_byte(piece) {
                Some(byte) => out.push(byte),
                None => out.extend(piece.replace(SPM_SPACE, " ").bytes()),
            }
            return;
        }
        for ch in piece.chars() {
            match self.unicode_to_byte.get(&ch) {
                Some(&byte) => out.push(byte),
                None => out.extend(ch.encode_utf8(&mut [0; 4]).bytes()),
            }
        }
    }

    pub fn token_str(&self, token_id: u32) -> Option<&str> {
        self.tokens.get(token_id as usize).map(String::as_str)
    }

    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.token_to_id.get(piece).copied()
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let segments = self.split_special_tokens(text);

        let mut is_first_text_segment = true;
        for seg in segments {
            match seg {
                TextSegment::Special(id) => {
                    out.push(id);
                }
                TextSegment::Plain(slice) => {
                    if slice.is_empty() {
                        continue;
                    }
                    match self.kind {
                        TokenizerKind::ByteLevelBpe => self.encode_bpe_segment(slice, &mut out),
                        TokenizerKind::SentencePiece => {
                            self.encode_spm_segment(slice, is_first_text_segment, &mut out);
                        }
                    }
                    is_first_text_segment = false;
                }
            }
        }

        // BOS deduplication: prepend BOS only if requested and not already present at index 0.
        if add_bos
            && let Some(bos) = self.bos_token_id
            && out.first().copied() != Some(bos)
        {
            out.insert(0, bos);
        }

        out
    }

    /// Encodes `text` as ordinary text. A control-token spelling such as `<|im_start|>` inside it
    /// becomes ordinary pieces, so text from a user cannot inject control tokens.
    ///
    /// `first_segment` marks the start of the whole prompt. It only changes SentencePiece models,
    /// which add a space before the first piece of text.
    pub fn encode_plain(&self, text: &str, first_segment: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        match self.kind {
            TokenizerKind::ByteLevelBpe => self.encode_bpe_segment(text, &mut out),
            TokenizerKind::SentencePiece => self.encode_spm_segment(text, first_segment, &mut out),
        }
        match out.iter().any(|&id| self.is_special_token(id)) {
            true => self.split_special_pieces(out),
            false => out,
        }
    }

    /// Re-encodes any control token the plain encoder produced as single characters.
    ///
    /// A vocabulary can spell a control token out of ordinary characters, and a longest-match
    /// encoder will then find it. One character is never a control token, so this breaks the
    /// last path by which text from a user could become one.
    fn split_special_pieces(&self, ids: Vec<u32>) -> Vec<u32> {
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if !self.is_special_token(id) {
                out.push(id);
                continue;
            }
            let piece = self.token_str(id).unwrap_or_default().to_string();
            for ch in piece.chars() {
                let mut buf = [0u8; 4];
                let single = ch.encode_utf8(&mut buf);
                match self.token_id(single).filter(|&c| !self.is_special_token(c)) {
                    Some(char_id) => out.push(char_id),
                    None => out.extend(self.unk_token_id),
                }
            }
        }
        out
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut stream = TextStream::new();
        let mut out: String = tokens.iter().map(|&token| stream.push(self, token)).collect();
        out.push_str(&stream.finish());
        out
    }

    pub fn decode_token(&self, token: u32) -> String {
        self.decode(&[token])
    }

    fn split_special_tokens<'a>(&self, text: &'a str) -> Vec<TextSegment<'a>> {
        if self.special_tokens.is_empty() || text.is_empty() {
            return vec![TextSegment::Plain(text)];
        }
        let mut segments = Vec::new();
        let mut cursor = 0usize;
        let mut plain_start = 0usize;
        let bytes = text.as_bytes();

        while cursor < bytes.len() {
            let mut matched: Option<(usize, u32)> = None;
            if !self.special_first_bytes[usize::from(bytes[cursor])] {
                cursor += 1;
                continue;
            }
            let rest = &text[cursor..];
            for (tok_str, tok_id) in &self.special_tokens {
                if rest.starts_with(tok_str.as_str()) {
                    matched = Some((tok_str.len(), *tok_id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if cursor > plain_start {
                    segments.push(TextSegment::Plain(&text[plain_start..cursor]));
                }
                segments.push(TextSegment::Special(id));
                cursor += len;
                plain_start = cursor;
            } else {
                let ch = rest.chars().next().unwrap();
                cursor += ch.len_utf8();
            }
        }

        if plain_start < text.len() {
            segments.push(TextSegment::Plain(&text[plain_start..]));
        }
        segments
    }

    fn encode_bpe_segment(&self, text: &str, out: &mut Vec<u32>) {
        let emit_characters = |symbol: &str, out: &mut Vec<u32>| {
            for ch in symbol.chars() {
                out.extend(self.token_id(ch.encode_utf8(&mut [0; 4])).or(self.unk_token_id));
            }
        };
        let text = match self.pre_style {
            PreTokenizerStyle::Qwen2 => nfc::joined(text),
            _ => text.into(),
        };
        self.merges.encode(pretokenize(&text, self.pre_style), emit_characters, out);
    }

    fn encode_spm_segment(&self, text: &str, prepend_space: bool, out: &mut Vec<u32>) {
        let mut normalized = String::with_capacity(text.len() + 4);
        if self.add_space_prefix && prepend_space && !text.starts_with(SPM_SPACE) {
            normalized.push(SPM_SPACE);
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push(SPM_SPACE);
            } else {
                normalized.push(ch);
            }
        }

        let vocab = spm::SpmVocab {
            token_to_id: &self.token_to_id,
            scores: &self.scores,
            byte_tokens: &self.spm_byte_tokens,
            unk_token_id: self.unk_token_id,
        };
        spm::encode(&normalized, &vocab, out);
    }
}

enum TextSegment<'a> {
    Special(u32),
    Plain(&'a str),
}

fn parse_spm_hex_byte(piece: &str) -> Option<u8> {
    if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests;
