//! Incremental token-to-text decoding.

use super::{SPM_SPACE, Tokenizer, TokenizerKind, parse_spm_hex_byte};

/// Turns a stream of tokens into text. A token can end in the middle of a UTF-8 character, so the
/// stream holds those bytes back until the character is complete.
#[derive(Debug, Clone, Default)]
pub struct TextStream {
    pending: Vec<u8>,
    has_text: bool,
}

impl TextStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Text that `token` completes. Unknown ids produce none.
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> String {
        let mut out = String::new();
        let Some(piece) = tokenizer.token_str(token) else {
            return out;
        };
        if tokenizer.is_special_token(token) {
            self.flush(&mut out);
            out.push_str(piece);
            return out;
        }
        match tokenizer.kind {
            TokenizerKind::ByteLevelBpe => self.push_byte_level(tokenizer, piece, &mut out),
            TokenizerKind::SentencePiece => self.push_sentencepiece(tokenizer, piece, &mut out),
        }
        self.has_text = true;
        out
    }

    /// Ends the stream. Bytes of a character that never completed become U+FFFD.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.flush(&mut out);
        self.has_text = false;
        out
    }

    fn push_byte_level(&mut self, tokenizer: &Tokenizer, piece: &str, out: &mut String) {
        for ch in piece.chars() {
            if let Some(&byte) = tokenizer.unicode_to_byte.get(&ch) {
                self.pending.push(byte);
            } else {
                self.flush(out);
                out.push(ch);
            }
        }
        self.take_complete(out);
    }

    fn push_sentencepiece(&mut self, tokenizer: &Tokenizer, piece: &str, out: &mut String) {
        if let Some(byte) = parse_spm_hex_byte(piece) {
            self.pending.push(byte);
            self.take_complete(out);
            return;
        }
        self.flush(out);
        let text = piece.replace(SPM_SPACE, " ");
        // Encoding put a space before the text, so the first one is not part of it.
        let is_added_space = !self.has_text && tokenizer.add_space_prefix;
        out.push_str(text.strip_prefix(' ').filter(|_| is_added_space).unwrap_or(&text));
    }

    /// Moves every finished character to `out` and keeps the bytes of an unfinished last one.
    fn take_complete(&mut self, out: &mut String) {
        while let Err(error) = std::str::from_utf8(&self.pending) {
            let Some(invalid) = error.error_len() else {
                let rest = self.pending.split_off(error.valid_up_to());
                self.flush(out);
                self.pending = rest;
                return;
            };
            let rest = self.pending.split_off(error.valid_up_to() + invalid);
            self.flush(out);
            self.pending = rest;
        }
        self.flush(out);
    }

    fn flush(&mut self, out: &mut String) {
        out.push_str(&String::from_utf8_lossy(&self.pending));
        self.pending.clear();
    }
}
