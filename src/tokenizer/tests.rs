//! Tokenizer tests.

use crate::tokenizer::*;
use crate::tokenizer::pretokenize::{build_byte_unicode_tables, pretokenize};

fn build_toy_bpe_tokenizer() -> Tokenizer {
    let (b2u, _) = build_byte_unicode_tables();
    let mut tokens = Vec::new();
    let mut token_types = Vec::new();

    // Add all 256 byte-level base tokens.
    for b in 0..256usize {
        tokens.push(b2u[b].to_string());
        token_types.push(TokenType::Normal);
    }

    // Add merged tokens and special tokens.
    let space = b2u[b' ' as usize];
    let extra = [
        ("he", TokenType::Normal),
        ("ll", TokenType::Normal),
        ("hel", TokenType::Normal),
        ("hell", TokenType::Normal),
        ("hello", TokenType::Normal),
        (&format!("{space}w"), TokenType::Normal),
        (&format!("{space}wo"), TokenType::Normal),
        (&format!("{space}wor"), TokenType::Normal),
        (&format!("{space}worl"), TokenType::Normal),
        (&format!("{space}world"), TokenType::Normal),
        ("<|begin_of_text|>", TokenType::Control),
        ("<|eot_id|>", TokenType::Control),
    ];
    for (tok, ty) in extra {
        tokens.push(tok.to_string());
        token_types.push(ty);
    }

    let bos_id = (tokens.len() - 2) as u32;
    let eos_id = (tokens.len() - 1) as u32;

    let merges = vec![
        "h e".to_string(),
        "he l".to_string(),
        "hel l".to_string(),
        "hell o".to_string(),
        format!("{space} w"),
        format!("{space}w o"),
        format!("{space}wo r"),
        format!("{space}wor l"),
        format!("{space}worl d"),
    ];

    Tokenizer::from_parts(
        TokenizerKind::ByteLevelBpe,
        PreTokenizerStyle::Llama3,
        tokens,
        merges,
        vec![],
        token_types,
        Some(bos_id),
        Some(eos_id),
        None,
        true,
        false,
        Some("{{ messages }}".into()),
    )
    .unwrap()
}

#[test]
fn bpe_roundtrip_merges_and_bos_deduplication() {
    let tok = build_toy_bpe_tokenizer();
    let bos = tok.bos_token_id().unwrap();
    let eos = tok.eos_token_id().unwrap();
    let hello_id = tok.token_id("hello").unwrap();

    let ids = tok.encode("hello world! 12345\n", true);
    assert_eq!(ids[0], bos);
    assert_eq!(ids[1], hello_id);
    assert_eq!(tok.decode(&ids[1..]), "hello world! 12345\n");

    // Passing explicit BOS in text must not duplicate BOS.
    let with_special = tok.encode("<|begin_of_text|>hello<|eot_id|>", true);
    assert_eq!(with_special, vec![bos, hello_id, eos]);
    assert_eq!(
        tok.decode(&with_special),
        "<|begin_of_text|>hello<|eot_id|>"
    );
}

#[test]
fn bpe_handles_multibyte_utf8_and_contractions() {
    let tok = build_toy_bpe_tokenizer();
    let sample = "It's 🚀 café — 42!";
    let ids = tok.encode(sample, false);
    assert!(!ids.is_empty());
    assert_eq!(tok.decode(&ids), sample);

    let pieces = pretokenize("I'm don't 123456  hello\n\nworld", PreTokenizerStyle::Llama3);
    assert!(pieces.contains(&"'m"));
    assert!(pieces.contains(&"'t"));
    assert!(pieces.contains(&"123"));
    assert!(pieces.contains(&"456"));
}

#[test]
fn streamed_text_never_splits_a_character() {
    let tok = build_toy_bpe_tokenizer();
    let sample = "a🚀é — 42";
    let mut stream = TextStream::new();
    let pieces: Vec<String> =
        tok.encode(sample, false).into_iter().map(|id| stream.push(&tok, id)).collect();

    assert!(pieces.iter().all(|p| !p.contains('\u{FFFD}')), "{pieces:?}");
    assert_eq!(pieces.concat(), sample);
    assert_eq!(stream.finish(), "");
}

#[test]
fn a_character_cut_short_becomes_one_replacement_mark() {
    let tok = build_toy_bpe_tokenizer();
    let rocket = tok.encode("🚀", false);
    let mut stream = TextStream::new();
    assert_eq!(stream.push(&tok, rocket[0]), "");
    assert_eq!(stream.finish(), "\u{FFFD}");
    // The next byte cannot continue the character, so the bad byte is reported at once.
    assert_eq!(stream.push(&tok, rocket[0]), "");
    assert_eq!(stream.push(&tok, tok.token_id("hello").unwrap()), "\u{FFFD}hello");
}

#[test]
fn only_the_qwen_vocabularies_join_a_letter_with_a_loose_accent() {
    let (byte_to_unicode, _) = build_byte_unicode_tables();
    for (style, joins) in [
        (PreTokenizerStyle::Qwen2, true),
        (PreTokenizerStyle::MiniCpm5, false),
        (PreTokenizerStyle::Llama3, false),
        (PreTokenizerStyle::Gpt2, false),
    ] {
        let mut tokens: Vec<String> = byte_to_unicode.iter().map(char::to_string).collect();
        tokens.push("<|im_end|>".to_string());
        let mut types = vec![TokenType::Normal; 256];
        types.push(TokenType::Control);
        let tok = Tokenizer::from_parts(
            TokenizerKind::ByteLevelBpe, style, tokens, vec![], vec![], types, None, None, None, false, false, None,
        )
        .unwrap();
        let (split, whole) = ("cafe\u{301}", "caf\u{e9}");
        let expected = if joins { whole } else { split };
        assert_eq!(tok.decode(&tok.encode_plain(split, true)), expected, "{style:?}");
        let raw = tok.encode(&format!("{split}<|im_end|>\u{301}"), false);
        assert_eq!(raw.iter().filter(|&&id| id == 256).count(), 1);
        assert_eq!(tok.decode(&raw), format!("{expected}<|im_end|>\u{301}"), "{style:?}");
    }
}

#[test]
fn every_known_end_token_stops_generation() {
    let tok = Tokenizer::from_parts(
        TokenizerKind::ByteLevelBpe,
        PreTokenizerStyle::Qwen2,
        ["a", "<|endoftext|>", "<|im_start|>", "<|im_end|>"].map(String::from).to_vec(),
        vec![],
        vec![],
        vec![TokenType::Normal, TokenType::Control, TokenType::Control, TokenType::Control],
        None,
        Some(3),
        None,
        false,
        false,
        None,
    )
    .unwrap();
    assert_eq!([0, 1, 2, 3].map(|id| tok.is_stop_token(id)), [false, true, false, true]);
}

/// Builds a SentencePiece tokenizer from `(piece, score)` pairs plus the 256 byte tokens.
fn spm_tokenizer(pieces: &[(&str, f32)]) -> Tokenizer {
    let mut tokens = vec!["<unk>".to_string(), "<bos>".to_string(), "<eos>".to_string()];
    let mut scores = vec![-100.0f32, 0.0, 0.0];
    let mut types = vec![TokenType::Unknown, TokenType::Control, TokenType::Control];
    for &(piece, score) in pieces {
        tokens.push(piece.to_string());
        scores.push(score);
        types.push(TokenType::Normal);
    }
    for b in 0u8..=255u8 {
        tokens.push(format!("<0x{b:02X}>"));
        scores.push(-50.0);
        types.push(TokenType::Byte);
    }
    Tokenizer::from_parts(
        TokenizerKind::SentencePiece,
        PreTokenizerStyle::Llama3,
        tokens,
        vec![],
        scores,
        types,
        Some(1),
        Some(2),
        Some(0),
        true,
        true,
        None,
    )
    .unwrap()
}

#[test]
fn sentencepiece_merges_a_chain_of_bigrams_into_the_longest_piece() {
    let sp = SPM_SPACE;
    let pieces: Vec<(String, f32)> = vec![
        (sp.to_string(), -10.0),
        ("h".into(), -10.0),
        ("e".into(), -10.0),
        ("l".into(), -10.0),
        ("o".into(), -10.0),
        (format!("{sp}h"), -9.0),
        (format!("{sp}he"), -8.0),
        (format!("{sp}hel"), -7.0),
        (format!("{sp}hell"), -6.0),
        (format!("{sp}hello"), -5.0),
    ];
    let borrowed: Vec<(&str, f32)> = pieces.iter().map(|(p, s)| (p.as_str(), *s)).collect();
    let tok = spm_tokenizer(&borrowed);

    let hello = tok.token_id(&format!("{sp}hello")).unwrap();
    let ids = tok.encode("hello", true);
    assert_eq!(ids, vec![1, hello]);
    assert_eq!(tok.decode(&ids[1..]), "hello");
}

#[test]
fn sentencepiece_merges_by_score_not_by_leftmost_longest_match() {
    // "abc" with no whole-word piece. Leftmost-longest would take "ab" first; the reference
    // merges the better-scoring "bc" first and leaves "a" on its own.
    let tok = spm_tokenizer(&[
        ("\u{2581}", -10.0),
        ("a", -10.0),
        ("b", -10.0),
        ("c", -10.0),
        ("ab", -4.0),
        ("bc", -1.0),
    ]);
    let ids = tok.encode("abc", false);
    let expect = ["\u{2581}", "a", "bc"].map(|p| tok.token_id(p).unwrap());
    assert_eq!(ids, expect.to_vec(), "score order must beat leftmost-longest");
    assert_eq!(tok.decode(&ids), "abc");

    // Flip the scores and the other merge wins.
    let flipped = spm_tokenizer(&[
        ("\u{2581}", -10.0),
        ("a", -10.0),
        ("b", -10.0),
        ("c", -10.0),
        ("ab", -1.0),
        ("bc", -4.0),
    ]);
    let ids = flipped.encode("abc", false);
    let expect = ["\u{2581}", "ab", "c"].map(|p| flipped.token_id(p).unwrap());
    assert_eq!(ids, expect.to_vec());
}

#[test]
fn sentencepiece_takes_the_greedy_merge_order_not_the_best_total_score() {
    // "abcd". Merging by score takes "bc" first, which blocks "ab" and "cd".
    // A Viterbi search over the same scores would instead pick "ab" + "cd", at -14 against -41,
    // so this is where the reference bigram merge and a best-segmentation search disagree.
    let tok = spm_tokenizer(&[
        ("\u{2581}", -10.0),
        ("a", -10.0),
        ("b", -10.0),
        ("c", -10.0),
        ("d", -10.0),
        ("ab", -2.0),
        ("cd", -2.0),
        ("bc", -1.0),
    ]);
    let ids = tok.encode("abcd", false);
    let greedy = ["\u{2581}", "a", "bc", "d"].map(|p| tok.token_id(p).unwrap());
    let viterbi = ["\u{2581}", "ab", "cd"].map(|p| tok.token_id(p).unwrap());
    assert_eq!(ids, greedy.to_vec(), "must merge greedily by score");
    assert_ne!(ids, viterbi.to_vec(), "must not pick the best-scoring segmentation");
    assert_eq!(tok.decode(&ids), "abcd");
}

#[test]
fn sentencepiece_cannot_reach_a_piece_whose_intermediate_merges_are_missing() {
    // The vocabulary holds "▁hello" but none of "▁h", "▁he", "▁hel", "▁hell". The reference
    // merges two symbols at a time and only when the pair is itself a piece, so it never gets
    // there; a search over all spans would. Real vocabularies carry the intermediates.
    let sp = SPM_SPACE;
    let pieces = [
        (sp.to_string(), -5.0),
        ("h".into(), -6.0),
        ("e".into(), -6.0),
        ("l".into(), -6.0),
        ("o".into(), -6.0),
        (format!("{sp}hello"), -1.0),
    ];
    let borrowed: Vec<(&str, f32)> = pieces.iter().map(|(p, s)| (p.as_str(), *s)).collect();
    let tok = spm_tokenizer(&borrowed);

    let ids = tok.encode("hello", false);
    let whole = tok.token_id(&format!("{sp}hello")).unwrap();
    assert!(!ids.contains(&whole), "no chain of pair merges reaches the whole word");
    assert_eq!(ids.len(), 6, "one symbol per character: {ids:?}");
    assert_eq!(tok.decode(&ids), "hello");
}

#[test]
fn sentencepiece_breaks_a_score_tie_leftmost_first() {
    // "aaa": merging positions 0-1 and 1-2 both make "aa" at the same score.
    let tok = spm_tokenizer(&[("\u{2581}", -10.0), ("a", -10.0), ("aa", -1.0)]);
    let ids = tok.encode("aaa", false);
    let (space, aa, a) = (
        tok.token_id("\u{2581}").unwrap(),
        tok.token_id("aa").unwrap(),
        tok.token_id("a").unwrap(),
    );
    assert_eq!(ids, vec![space, aa, a], "the leftmost of two equal merges wins");
}

#[test]
fn sentencepiece_falls_back_to_byte_tokens_for_pieces_it_lacks() {
    let tok = spm_tokenizer(&[("\u{2581}", -10.0), ("h", -10.0), ("i", -10.0)]);
    let ids = tok.encode("hi!", false);
    assert_eq!(tok.decode(&ids), "hi!");
    // '!' is not a piece, so it comes out as <0x21>.
    assert!(ids.contains(&tok.token_id("<0x21>").unwrap()));

    // A multi-byte character decodes cleanly through four byte tokens.
    let emoji = tok.encode("\u{1F680}", false);
    assert_eq!(tok.decode(&emoji), "\u{1F680}");
}

#[test]
fn loads_bpe_tokenizer_directly_from_gguf_metadata() {
    let (b2u, _) = build_byte_unicode_tables();
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    raw.extend_from_slice(&7u64.to_le_bytes()); // 7 metadata KVs

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_str_kv = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_u32_kv = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    push_str_kv(&mut raw, "tokenizer.ggml.model", "gpt2");
    push_str_kv(&mut raw, "tokenizer.ggml.pre", "qwen2");

    // tokens: all 256 byte chars + "hi" + "<|im_start|>"
    let mut vocab: Vec<String> = (0..256usize).map(|b| b2u[b].to_string()).collect();
    vocab.push("hi".to_string());
    vocab.push("<|im_start|>".to_string());
    push_str(&mut raw, "tokenizer.ggml.tokens");
    raw.extend_from_slice(&9u32.to_le_bytes()); // Array
    raw.extend_from_slice(&8u32.to_le_bytes()); // String elements
    raw.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
    for t in &vocab {
        push_str(&mut raw, t);
    }

    // merges: ["h i"]
    push_str(&mut raw, "tokenizer.ggml.merges");
    raw.extend_from_slice(&9u32.to_le_bytes());
    raw.extend_from_slice(&8u32.to_le_bytes());
    raw.extend_from_slice(&1u64.to_le_bytes());
    push_str(&mut raw, "h i");

    // token_type
    push_str(&mut raw, "tokenizer.ggml.token_type");
    raw.extend_from_slice(&9u32.to_le_bytes());
    raw.extend_from_slice(&5u32.to_le_bytes()); // I32
    raw.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
    for i in 0..vocab.len() {
        let ty = if i == vocab.len() - 1 { 3i32 } else { 1i32 };
        raw.extend_from_slice(&ty.to_le_bytes());
    }

    push_u32_kv(&mut raw, "tokenizer.ggml.bos_token_id", 257);
    push_str_kv(&mut raw, "tokenizer.chat_template", "{% for m in messages %}{% endfor %}");

    // Pad to 32-byte alignment for valid data_offset.
    while raw.len() % 32 != 0 {
        raw.push(0);
    }

    let gguf = GgufFile::from_bytes(&raw).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.kind(), TokenizerKind::ByteLevelBpe);
    assert_eq!(tok.bos_token_id(), Some(257));
    assert!(tok.chat_template().is_some());

    let ids = tok.encode("hi", true);
    assert_eq!(ids, vec![257, 256]);
    assert_eq!(tok.decode(&ids), "<|im_start|>hi");
}
