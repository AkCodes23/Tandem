//! Splitting text into byte-level BPE pieces, and the GPT-2 byte-to-unicode table.

use std::collections::HashMap;

use crate::error::{Result, TandemError};
use crate::tokenizer::unicode_letters::is_unicode_letter;

/// Which reference pre-tokenizer regex a vocabulary expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerStyle {
    Llama3,
    Qwen2,
    Gpt2,
    MiniCpm5,
}

impl PreTokenizerStyle {
    /// Maps a `tokenizer.ggml.pre` value to a style this engine actually implements.
    ///
    /// Returns an error for every other name, including `deepseek-llm`, `deepseek-coder` and
    /// `falcon`, whose regexes differ. Guessing one of them would tokenize text wrongly and the
    /// model would answer as if given different words.
    pub fn from_gguf_pre(pre: &str) -> Result<Self> {
        match pre {
            "qwen2" | "deepseek-r1-qwen" => Ok(Self::Qwen2),
            "gpt-2" | "gpt2" => Ok(Self::Gpt2),
            "llama3" | "llama-v3" | "llama-bpe" => Ok(Self::Llama3),
            "minicpm5" => Ok(Self::MiniCpm5),
            other => Err(TandemError::invalid_input(
                "tokenizer.from_gguf",
                format!(
                    "unsupported tokenizer.ggml.pre '{other}': this engine implements the \
                     qwen2, gpt-2, llama3 and minicpm5 pre-tokenizers only, and the others split \
                     text differently"
                ),
            )),
        }
    }
}

/// GPT-2 byte-level alphabet: every byte maps to one printable code point and back.
pub fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_unicode = ['\0'; 256];
    let mut unicode_to_byte = HashMap::with_capacity(256);
    let mut next_extra = 256u32;

    for b in 0u16..=255u16 {
        let is_direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let codepoint = if is_direct {
            u32::from(b)
        } else {
            let cp = next_extra;
            next_extra += 1;
            cp
        };
        let ch = char::from_u32(codepoint).expect("valid GPT-2 byte-level unicode codepoint");
        byte_to_unicode[b as usize] = ch;
        unicode_to_byte.insert(ch, b as u8);
    }

    (byte_to_unicode, unicode_to_byte)
}

/// Splits `text` the way the reference pre-tokenizer regex for `style` would.
///
/// Letters are category L, matching the regexes' `\p{L}`, not `char::is_alphabetic`.
/// The GPT-2 regex differs from the Llama3 and Qwen2 ones in three places, so those rules are
/// chosen by `style`: what may precede a word, whether a space may precede digits, and whether
/// newlines join the piece before them.
pub fn pretokenize(text: &str, style: PreTokenizerStyle) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let end = next_piece_end(&chars, i, style);
        let start_byte = chars[i].0;
        let end_byte = chars.get(end).map_or(text.len(), |&(b, _)| b);
        pieces.push(&text[start_byte..end_byte]);
        i = end;
    }
    pieces
}

/// Index just past the piece starting at `i`, trying the regex alternatives in their own order.
fn next_piece_end(chars: &[(usize, char)], i: usize, style: PreTokenizerStyle) -> usize {
    match_contraction(&chars[i..], style != PreTokenizerStyle::Gpt2)
        .map(|adv| i + adv)
        .or_else(|| match_word(chars, i, style))
        .or_else(|| match_number(chars, i, style))
        .or_else(|| match_symbols(chars, i, style))
        .or_else(|| match_whitespace(chars, i, style))
        .unwrap_or(i + 1)
}

fn is_symbol(c: char) -> bool {
    !c.is_whitespace() && !is_unicode_letter(c) && !c.is_numeric()
}

/// `[^\r\n\p{L}\p{N}]?\p{L}+`, or ` ?\p{L}+` for GPT-2.
fn match_word(chars: &[(usize, char)], i: usize, style: PreTokenizerStyle) -> Option<usize> {
    let mut j = i;
    if !is_unicode_letter(chars[i].1) {
        let c = chars[i].1;
        let prefix_ok = if style == PreTokenizerStyle::Gpt2 {
            c == ' '
        } else {
            c != '\r' && c != '\n' && !c.is_numeric()
        };
        if !prefix_ok || !chars.get(i + 1).is_some_and(|&(_, n)| is_unicode_letter(n)) {
            return None;
        }
        j = i + 1;
    }
    while j < chars.len() && is_unicode_letter(chars[j].1) {
        j += 1;
    }
    Some(j)
}

/// `\p{N}` for Qwen2, `\p{N}{1,3}` for Llama3, ` ?\p{N}+` for GPT-2.
fn match_number(chars: &[(usize, char)], i: usize, style: PreTokenizerStyle) -> Option<usize> {
    let (space_allowed, max_digits) = match style {
        PreTokenizerStyle::Qwen2 => (false, 1),
        PreTokenizerStyle::Llama3 | PreTokenizerStyle::MiniCpm5 => (false, 3),
        PreTokenizerStyle::Gpt2 => (true, usize::MAX),
    };
    let mut j = i;
    if !chars[i].1.is_numeric() {
        let leads_digits =
            space_allowed && chars[i].1 == ' ' && chars.get(i + 1).is_some_and(|&(_, n)| n.is_numeric());
        if !leads_digits {
            return None;
        }
        j = i + 1;
    }
    let mut taken = 0usize;
    while j < chars.len() && taken < max_digits && chars[j].1.is_numeric() {
        j += 1;
        taken += 1;
    }
    Some(j)
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n]*`. GPT-2 has no `[\r\n]*`, so it leaves newlines alone.
fn match_symbols(chars: &[(usize, char)], i: usize, style: PreTokenizerStyle) -> Option<usize> {
    let mut j = i;
    if !is_symbol(chars[i].1) {
        let leads_symbols =
            chars[i].1 == ' ' && chars.get(i + 1).is_some_and(|&(_, n)| is_symbol(n));
        if !leads_symbols {
            return None;
        }
        j = i + 1;
    }
    while j < chars.len() && is_symbol(chars[j].1) {
        j += 1;
    }
    if style != PreTokenizerStyle::Gpt2 {
        while j < chars.len() && matches!(chars[j].1, '\r' | '\n') {
            j += 1;
        }
    }
    Some(j)
}

/// `\s*[\r\n]+` then `\s+(?!\S)` then `\s+`. GPT-2 has no `\s*[\r\n]+`.
fn match_whitespace(chars: &[(usize, char)], i: usize, style: PreTokenizerStyle) -> Option<usize> {
    if !chars[i].1.is_whitespace() {
        return None;
    }
    let mut j = i;
    let mut last_newline = None;
    while j < chars.len() && chars[j].1.is_whitespace() {
        if matches!(chars[j].1, '\r' | '\n') {
            last_newline = Some(j);
        }
        j += 1;
    }
    if style != PreTokenizerStyle::Gpt2
        && let Some(nl) = last_newline
    {
        return Some(nl + 1);
    }
    // `\s+(?!\S)`: the last space of a run goes with the word that follows it.
    let ends_at_digits =
        style == PreTokenizerStyle::MiniCpm5 && chars.get(j).is_some_and(|&(_, next)| next.is_numeric());
    if j < chars.len() && j - i > 1 && !ends_at_digits {
        return Some(j - 1);
    }
    Some(j)
}

fn match_contraction(chars: &[(usize, char)], case_insensitive: bool) -> Option<usize> {
    if chars.len() < 2 || chars[0].1 != '\'' {
        return None;
    }
    let norm = |ch: char| {
        if case_insensitive {
            ch.to_ascii_lowercase()
        } else {
            ch
        }
    };
    let c1 = norm(chars[1].1);
    if chars.len() >= 3 {
        let c2 = norm(chars[2].1);
        if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
            return Some(3);
        }
    }
    if matches!(c1, 's' | 't' | 'm' | 'd') {
        return Some(2);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_combining_mark_is_not_a_letter_even_though_rust_calls_it_alphabetic() {
        // U+093E DEVANAGARI VOWEL SIGN AA is Other_Alphabetic, so char::is_alphabetic accepts it,
        // but its category is Mc, so the reference regexes' \p{L} does not.
        let mark = '\u{093E}';
        assert!(mark.is_alphabetic());
        assert!(!is_unicode_letter(mark));

        // U+216B ROMAN NUMERAL TWELVE is category Nl: alphabetic in Rust, not a \p{L} letter.
        let numeral = '\u{216B}';
        assert!(numeral.is_alphabetic());
        assert!(!is_unicode_letter(numeral));

        // Ordinary letters in several scripts are still letters.
        for c in ['a', 'Z', 'é', 'Ж', 'あ', '漢', '\u{0905}'] {
            assert!(is_unicode_letter(c), "{c} must be a letter");
        }
    }

    #[test]
    fn a_letter_followed_by_a_combining_mark_splits_where_the_regex_splits() {
        // "क" + vowel sign: the letter is one piece, the mark joins the punctuation/symbol run.
        let pieces = pretokenize("\u{0915}\u{093E}", PreTokenizerStyle::Llama3);
        assert_eq!(pieces, vec!["\u{0915}", "\u{093E}"]);
    }

    #[test]
    fn the_gpt2_style_splits_where_the_gpt2_regex_splits_and_not_where_llama3_does() {
        // GPT-2 is ` ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`: a space joins the
        // digits, '!' does not swallow the newlines, and there is no `\s*[\r\n]+` rule.
        assert_eq!(
            pretokenize("in 2024!\n\nx", PreTokenizerStyle::Gpt2),
            vec!["in", " 2024", "!", "\n", "\n", "x"]
        );
        // Llama3 keeps the space apart, caps digits at three and pulls the newlines into "!".
        assert_eq!(
            pretokenize("in 2024!\n\nx", PreTokenizerStyle::Llama3),
            vec!["in", " ", "202", "4", "!\n\n", "x"]
        );
        // Qwen2 is Llama3 with one digit at a time.
        assert_eq!(
            pretokenize("in 2024!\n\nx", PreTokenizerStyle::Qwen2),
            vec!["in", " ", "2", "0", "2", "4", "!\n\n", "x"]
        );
        // Only Llama3 and Qwen2 allow a non-space character to lead a word.
        assert_eq!(pretokenize("(hi", PreTokenizerStyle::Llama3), vec!["(hi"]);
        assert_eq!(pretokenize("(hi", PreTokenizerStyle::Gpt2), vec!["(", "hi"]);
    }

    #[test]
    fn minicpm5_keeps_a_run_of_spaces_before_digits_whole_and_splits_the_rest_like_llama3() {
        let minicpm5 = PreTokenizerStyle::from_gguf_pre("minicpm5").unwrap();
        for (text, pieces) in [
            ("a  5", vec!["a", "  ", "5"]),
            ("a \t 1234", vec!["a", " \t ", "123", "4"]),
            ("x\n    42", vec!["x", "\n", "    ", "42"]),
            ("\u{3000}\u{3000}\u{0967}", vec!["\u{3000}\u{3000}", "\u{0967}"]),
        ] {
            assert_eq!(pretokenize(text, minicpm5), pieces);
            assert_ne!(pretokenize(text, PreTokenizerStyle::Llama3), pieces);
        }
        for text in ["a 5", "a  b", "a  ", "  (5)", "in 2024!\n\nx", "I'LL pay $1,000.50\r\n\r\n  now", "5\n\n5"] {
            assert_eq!(pretokenize(text, minicpm5), pretokenize(text, PreTokenizerStyle::Llama3), "{text:?}");
        }
    }

    #[test]
    fn rejects_a_pre_tokenizer_whose_regex_is_not_implemented() {
        assert_eq!(PreTokenizerStyle::from_gguf_pre("qwen2").unwrap(), PreTokenizerStyle::Qwen2);
        assert_eq!(
            PreTokenizerStyle::from_gguf_pre("deepseek-r1-qwen").unwrap(),
            PreTokenizerStyle::Qwen2
        );
        assert_eq!(PreTokenizerStyle::from_gguf_pre("llama-bpe").unwrap(), PreTokenizerStyle::Llama3);
        assert_eq!(PreTokenizerStyle::from_gguf_pre("gpt-2").unwrap(), PreTokenizerStyle::Gpt2);

        for name in ["deepseek-llm", "deepseek-coder", "falcon", "default"] {
            let err = PreTokenizerStyle::from_gguf_pre(name)
                .expect_err("{name} must not be guessed as llama3");
            assert!(err.to_string().contains(name), "{err}");
        }
    }
}
