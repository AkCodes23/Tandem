use std::sync::Arc;

use super::automaton::{Automaton, DEAD};
use super::*;
use crate::json::{JsonValue, parse_json};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{PreTokenizerStyle, TokenType, Tokenizer, TokenizerKind};

mod limits;
mod real_vocabulary;
mod validate;

const PIECES: [&str; 60] = [
    "{\"", "\": ", "\", \"", "\"}", "}}", "}]", "]}", "\"]", "\": \"", "\": {\"", "\": [", "\", ", ", ", ", \"",
    "true", "false", "null", "name", "na", "me", "count", "tags", "hello world", "a", "b", "abc", "ab", "xyz",
    "12", "123", "0", "-", "-1", "1.5", ".5", "e+", "1e", "00", "\\n", "\\u", "\\u00e9", "\\\"", "\\\\", "é",
    "日本", "語\"", "😀", " ", "  ", "                    ", "\n", "\t", "red", "gre", "en", "\"red\"", "[]", "{}",
    "a long piece of plain text over the cap", "\"x\": 1",
];
const STOP: u32 = 0;
const CALL: u32 = 1;

fn tokenizer() -> Tokenizer {
    let mut tokens = vec!["<|im_end|>".to_string()];
    let mut types = vec![TokenType::Control];
    for marker in ["<tool_call>", "</tool_call>", "<think>", "</think>"] {
        tokens.push(marker.to_string());
        types.push(TokenType::UserDefined);
    }
    for byte in 0..=255u8 {
        tokens.push(format!("<0x{byte:02X}>"));
        types.push(TokenType::Byte);
    }
    for piece in PIECES {
        tokens.push(piece.replace(' ', "\u{2581}"));
        types.push(TokenType::Normal);
    }
    Tokenizer::from_parts(
        TokenizerKind::SentencePiece,
        PreTokenizerStyle::Qwen2,
        tokens,
        Vec::new(),
        Vec::new(),
        types,
        None,
        Some(STOP),
        None,
        false,
        false,
        None,
    )
    .unwrap()
}

fn vocab() -> Arc<TokenVocab> {
    Arc::new(TokenVocab::new(&tokenizer()))
}

fn try_compile(schema: &str, leniency: Leniency) -> Result<(Grammar, Vec<String>), String> {
    let mut builder = GrammarBuilder::default();
    let mut relaxed = Vec::new();
    let schema = parse_json(schema).unwrap();
    let root = compile_schema(&mut builder, &schema, leniency, &mut relaxed).map_err(|err| err.to_string())?;
    Ok((builder.finish(root)?, relaxed))
}

fn compile(schema: &str) -> Arc<Grammar> {
    Arc::new(try_compile(schema, Leniency::Strict).unwrap().0)
}

fn automaton(schema: &str) -> Automaton {
    Automaton::new(compile(schema), vocab())
}

fn accepts(automaton: &mut Automaton, text: &str) -> bool {
    let start = automaton.start(false);
    let end = automaton.run(start, text.as_bytes());
    automaton.can_stop(end)
}

fn check(schema: &str, good: &[&str], bad: &[&str]) {
    let mut automaton = automaton(schema);
    for text in good {
        assert!(accepts(&mut automaton, text), "{schema} must accept {text}");
    }
    for text in bad {
        assert!(!accepts(&mut automaton, text), "{schema} must refuse {text}");
    }
}

#[test]
fn strings_follow_json_escapes_and_length_in_characters() {
    check(
        r#"{"type":"string"}"#,
        &[r#""""#, r#""a b""#, r#""\"\\\/\b\f\n\r\t""#, r#""\u00e9\uD7ff\uffff""#, "\"é日😀\"", "\"\u{7f}\""],
        &["", "a", "\"", "\"a", "\"\n\"", "\"\t\"", r#""\x""#, r#""\ud83d""#, r#""\u12""#, r#""\u12g4""#, r#""a"b"#],
    );
    check(
        r#"{"type":"string","minLength":2,"maxLength":3}"#,
        &[r#""ab""#, r#""abc""#, "\"日本語\"", r#""\n\u00e9""#],
        &[r#""a""#, r#""abcd""#, "\"日本語a\"", "\"日\""],
    );
}

#[test]
fn malformed_utf8_is_refused() {
    let mut automaton = automaton(r#"{"type":"string"}"#);
    let start = automaton.start(false);
    let open = automaton.step(start, b'"');
    let bad: [&[u8]; 8] = [
        &[0x80], &[0xC0, 0x80], &[0xE0, 0x80, 0x80], &[0xED, 0xA0, 0x80], &[0xF0, 0x80, 0x80, 0x80],
        &[0xF4, 0x90, 0x80, 0x80], &[0xF5], &[0xE6, b'"'],
    ];
    for bytes in bad {
        assert_eq!(automaton.run(open, bytes), DEAD, "{bytes:x?}");
    }
}

#[test]
fn numbers_follow_the_json_grammar() {
    check(
        r#"{"type":"number"}"#,
        &["0", "-0", "12", "-1.5", "0.25", "1e5", "1E-10", "3.14e+07", "1234567890123456789012345"],
        &["", "-", "01", ".5", "1.", "1e", "1e+", "+1", "--1", "1.2.3", "1e999"],
    );
    check(r#"{"type":"integer"}"#, &["0", "7", "-7", "1234567890123456789", "-98765432109876543210"], &["-0", "007", "1.0", "1e3", "-"]);
}

#[test]
fn integer_ranges_match_plain_comparison() {
    let ranges = [(0, 9), (1, 10), (5, 123), (-20, 7), (-300, -11), (100, 100), (0, 999), (98, 1002), (-1, 0)];
    for (low, high) in ranges {
        let mut automaton = automaton(&format!(r#"{{"type":"integer","minimum":{low},"maximum":{high}}}"#));
        for value in -1200..=1200 {
            let expected = (low..=high).contains(&value);
            assert_eq!(accepts(&mut automaton, &value.to_string()), expected, "{value} in {low}..={high}");
        }
    }
    check(r#"{"type":"integer","exclusiveMinimum":0}"#, &["1", "99999"], &["0", "-1"]);
    check(r#"{"type":"integer","minimum":-3}"#, &["-3", "0", "12345"], &["-4", "-30"]);
}

#[test]
fn objects_keep_declared_order_and_require_required_keys() {
    let schema = r#"{"type":"object","properties":{"b":{"type":"integer"},"a":{"type":"boolean"},"c":{"type":"null"}},
        "required":["a"],"additionalProperties":false}"#;
    check(
        schema,
        &[r#"{"b": 1, "a": true, "c": null}"#, r#"{"a": false}"#, r#"{"b": 1, "a": true}"#, r#"{"a": true, "c": null}"#],
        &["{}", r#"{"b": 1}"#, r#"{"a": true, "b": 1}"#, r#"{"a": true,}"#, r#"{"a": true, "d": 1}"#, r#"{"a": 1}"#],
    );
    check(r#"{"type":"object","properties":{}}"#, &["{}"], &[r#"{"a": 1}"#]);
    check(r#"{"type":"object"}"#, &["{}", r#"{"a": [1, {"b": null}]}"#], &["[]", "1"]);
}

#[test]
fn extra_keys_cannot_repeat_a_declared_name() {
    let schema = r#"{"type":"object","properties":{"name":{"type":"integer"},"namely":{"type":"integer"}},
        "additionalProperties":{"type":"string"}}"#;
    check(
        schema,
        &[r#"{"nam": "x"}"#, r#"{"name": 1, "names": "x"}"#, r#"{"namel": "y", "é": "z"}"#],
        &[r#"{"name": "x"}"#, r#"{"namely": "x"}"#, r#"{"other": 1}"#, r#"{"": "x"}"#, r#"{"\u006eame": "x"}"#],
    );
}

#[test]
fn arrays_enums_unions_and_references_work() {
    check(
        r#"{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}"#,
        &["[1]", "[1, 2, 3]"],
        &["[]", "[1, 2, 3, 4]", "[1,2]", "[1, ]"],
    );
    check(r#"{"type":"array","items":{"type":"null"}}"#, &["[]", "[null, null]"], &["[1]"]);
    check(
        r#"{"enum":["red","redder",3,null,{"a":[1,2]}]}"#,
        &[r#""red""#, r#""redder""#, "3", "null", r#"{"a": [1, 2]}"#],
        &[r#""redd""#, "4"],
    );
    check(r#"{"type":"string","enum":["x",1]}"#, &[r#""x""#], &["1"]);
    check(r#"{"const":"only"}"#, &[r#""only""#], &[r#""other""#]);
    check(r#"{"type":["string","null"],"maxLength":1}"#, &["null", r#""a""#], &[r#""ab""#]);
    let tree = r##"{"$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},
        "next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["v","next"],"additionalProperties":false}}}"##;
    check(
        tree,
        &[r#"{"v": 1, "next": null}"#, r#"{"v": 1, "next": {"v": 2, "next": null}}"#],
        &[r#"{"v": 1}"#, r#"{"v": 1, "next": {}}"#],
    );
}

#[test]
fn unsupported_and_impossible_schemas_are_refused_with_a_reason() {
    for (schema, expected) in [
        (r#"{"type":"string","pattern":"a+"}"#, "'pattern' at '#'"),
        (r#"{"type":"object","properties":{"x":{"type":"string","format":"uri"}}}"#, "'format' at '#/properties/x'"),
        (r#"{"type":"number","minimum":0}"#, "'minimum' on type 'number'"),
        (r#"{"oneOf":[{"type":"string"}]}"#, "'oneOf'"),
        (r#"{"allOf":[{"type":"string"},{"minLength":1}]}"#, "'allOf'"),
        (r#"{"type":"object","anyOf":[{"required":["a"]}]}"#, "'anyOf' next to"),
        (r#"{"type":"date"}"#, "unknown type 'date'"),
        (r#"{"type":"string","minLength":3,"maxLength":2}"#, "larger than"),
        (r#"{"type":"string","minLength":-1}"#, "'minLength' must be"),
        (r#"{"type":"integer","minimum":3,"maximum":2}"#, "no integer lies"),
        (r##"{"$ref":"#/$defs/missing"}"##, "was not found"),
        (r##"{"$ref":"#"}"##, "refers to itself"),
        (r##"{"anyOf":[{"$ref":"#/$defs/a"}],"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}}}"##, "refers to itself"),
        (r##"{"type":"object","properties":{"a":{"$ref":"#"}},"required":["a"]}"##, "no finite JSON"),
        (r#"{"enum":[]}"#, "non-empty"),
        (r#"{"type":"object","properties":{},"required":["a"],"additionalProperties":false}"#, "not declared"),
        ("false", "no finite JSON"),
        (r#"{"type":"integer","maximum":9223372036854775807}"#, "'maximum' beyond 9007199254740991"),
        (r#"{"type":"string","maxLength":100000}"#, "'maxLength' above 65536"),
        ("3", "must be an object"),
    ] {
        let reason = try_compile(schema, Leniency::Strict).expect_err(schema);
        assert!(reason.contains(expected), "{schema}: {reason}");
    }
}

#[test]
fn relaxed_schemas_report_what_was_dropped() {
    let schema = r#"{"type":"object","properties":{"u":{"type":"string","format":"uri"},"p":{"type":"number","minimum":0}},"required":["u"]}"#;
    let (grammar, relaxed) = try_compile(schema, Leniency::Relaxed).unwrap();
    assert_eq!(relaxed, ["'format' at '#/properties/u'", "'minimum' on type 'number' at '#/properties/p'"]);
    let mut automaton = Automaton::new(Arc::new(grammar), vocab());
    assert!(accepts(&mut automaton, r#"{"u": "x", "p": -1}"#));
}

#[test]
fn nesting_stops_at_the_limit_without_a_dead_end() {
    let mut automaton = Automaton::new(compile("true"), vocab());
    let start = automaton.start(false);
    let limit = node::MAX_NESTING as usize;
    let deepest = automaton.run(start, "[".repeat(limit).as_bytes());
    assert_ne!(deepest, DEAD);
    assert_eq!(automaton.step(deepest, b'['), DEAD);
    let end = automaton.run(deepest, format!("1{}", "]".repeat(limit)).as_bytes());
    assert!(automaton.is_finished(end));
}

const SCHEMAS: [&str; 10] = [
    r#"{"type":"object","properties":{"name":{"type":"string"},"count":{"type":"integer","minimum":1,"maximum":123},"tags":{"type":"array","items":{"type":"string","maxLength":5},"maxItems":3}},"required":["name","count"],"additionalProperties":false}"#,
    r#"{"type":"object","properties":{"name":{"type":"string","minLength":3,"maxLength":40}},"additionalProperties":{"type":"number"}}"#,
    r#"{"anyOf":[{"type":"string","maxLength":4},{"enum":["hello world abc","abcabcabc","red"]},{"type":"integer"}]}"#,
    r#"{"type":"array","items":{"anyOf":[{"type":"null"},{"type":"boolean"},{"type":"number"}]},"minItems":2,"maxItems":6}"#,
    r##"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"array","items":{"$ref":"#"},"maxItems":2}},"required":["a"],"additionalProperties":false}"##,
    r#"{"type":"string","enum":["red","green","é日","a\nb"]}"#,
    r#"{"type":"object"}"#,
    "true",
    r#"{"type":["string","null"],"minLength":17,"maxLength":18}"#,
    r#"{"type":"object","properties":{"a":{"type":"boolean"},"ab":{"type":"boolean"},"abc":{"const":{"x":[1,"y"]}}},"additionalProperties":false}"#,
];

fn next_random(seed: &mut u64) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as usize
}

fn closing_token(vocab: &TokenVocab, allowed: &[u32]) -> u32 {
    let starts = |token: u32| vocab.token_bytes(token).and_then(|bytes| bytes.first().copied());
    let is_in_string = allowed.iter().any(|&token| starts(token) == Some(b'q'));
    let order = if is_in_string { b"\"}]" } else { b"}]\"" };
    let rank = |token: u32| order.iter().position(|&close| starts(token) == Some(close)).unwrap_or(order.len());
    *allowed.iter().min_by_key(|&&token| rank(token)).unwrap()
}

fn random_document(constraint: &mut Constraint, seed: &mut u64, mut visit: impl FnMut(&Constraint, &[u32])) -> Vec<u8> {
    let mut out = Vec::new();
    let budget = next_random(seed) % 60;
    for step in 0..5000 {
        let mask = constraint.mask().unwrap();
        let vocab = constraint.vocab();
        let allowed: Vec<u32> = (0..vocab.len() as u32).filter(|&token| mask.allows(vocab, token)).collect();
        visit(constraint, &allowed);
        assert!(!allowed.is_empty(), "dead end after {:?}", String::from_utf8_lossy(&out));
        let token = match step < budget {
            true => allowed[next_random(seed) % allowed.len()],
            false if allowed.contains(&STOP) => STOP,
            false => closing_token(vocab, &allowed),
        };
        if token == STOP {
            assert!(constraint.accept(token).unwrap());
            return out;
        }
        out.extend_from_slice(vocab.token_bytes(token).unwrap());
        assert!(constraint.accept(token).unwrap());
    }
    panic!("no end after {:?}", String::from_utf8_lossy(&out));
}

#[test]
fn every_generated_document_parses_and_validates() {
    let vocab = vocab();
    let mut seed = 0x1234_5678_9ABC_DEF1;
    let mut lengths = 0;
    for schema in SCHEMAS {
        let grammar = compile(schema);
        let parsed = parse_json(schema).unwrap();
        for _ in 0..300 {
            let mut constraint = Constraint::new(Arc::clone(&grammar), Arc::clone(&vocab), false).unwrap();
            let text = String::from_utf8(random_document(&mut constraint, &mut seed, |_, _| {})).unwrap();
            let document = parse_json(&text).unwrap_or_else(|err| panic!("{schema}: {text}: {err}"));
            assert!(validate::is_valid(&document, &parsed, &parsed), "{schema}: {text}");
            lengths += text.len();
        }
    }
    assert!(lengths > 30_000, "{lengths}");
}

#[test]
fn masks_match_trying_every_token() {
    let vocab = vocab();
    let mut seed = 0xFEED_BEEF_1234_5671;
    let mut states = 0;
    for schema in SCHEMAS {
        let grammar = compile(schema);
        for _ in 0..12 {
            let mut constraint = Constraint::new(Arc::clone(&grammar), Arc::clone(&vocab), false).unwrap();
            random_document(&mut constraint, &mut seed, |constraint, allowed| {
                let tried: Vec<u32> = (0..constraint.vocab().len() as u32).filter(|&t| constraint.would_accept(t).unwrap()).collect();
                assert_eq!(allowed, tried, "{schema}");
                states += 1;
            });
        }
    }
    assert!(states > 1000, "{states}");
}

fn call_grammar() -> Arc<Grammar> {
    let mut builder = GrammarBuilder::default();
    let text = builder.add(Node::Text);
    let open = builder.marker("<tool_call>");
    let schema = parse_json(r#"{"type":"object","properties":{"a":{"type":"boolean"}},"required":["a"],"additionalProperties":false}"#).unwrap();
    let body = compile_schema(&mut builder, &schema, Leniency::Strict, &mut Vec::new()).unwrap();
    let close = builder.marker("</tool_call>");
    let call = builder.seq(vec![open, body, close]);
    let nothing = builder.seq(Vec::new());
    let tail = builder.choice(vec![nothing, call]);
    let root = builder.seq(vec![text, tail]);
    Arc::new(builder.finish(root).unwrap())
}

#[test]
fn free_text_allows_everything_until_the_marker_starts_a_call() {
    let tokenizer = tokenizer();
    let mut constraint = Constraint::new(call_grammar(), vocab(), false).unwrap();
    let mask = constraint.mask().unwrap();
    let size = constraint.vocab().len() as u32;
    let refused: Vec<u32> = (0..size).filter(|&token| !mask.allows(constraint.vocab(), token)).collect();
    let raw_marker_byte = 5 + u32::from(MARKER);
    assert_eq!(refused, [2, 3, 4, raw_marker_byte], "only the markers that open nothing here");
    for token in tokenizer.encode_plain("hello } \" <tool_call> {", false) {
        assert!(constraint.accept(token).unwrap());
    }
    assert!(constraint.accept(CALL).unwrap());
    assert!(!constraint.accept(STOP).unwrap());
    let forced = constraint.forced_tokens(&tokenizer, 64);
    assert_eq!(tokenizer.decode(&forced), "{\"a\": ");
    for token in forced.into_iter().chain(tokenizer.encode_plain("true", false)) {
        assert!(constraint.accept(token).unwrap());
    }
    let forced = constraint.forced_tokens(&tokenizer, 64);
    assert_eq!(tokenizer.decode(&forced), "}</tool_call><|im_end|>");
}

#[test]
fn thinking_comes_before_the_document() {
    let mut automaton = automaton(r#"{"type":"null"}"#);
    let start = automaton.start(true);
    let text = [&[MARKER][..], b"<think>hm \"{", &[MARKER], b"</think>\n\nnull"].concat();
    let end = automaton.run(start, &text);
    assert!(automaton.is_finished(end));
    assert_eq!(automaton.run(start, b"null"), DEAD);
}

#[test]
fn the_sampler_never_leaves_the_grammar_in_any_mode() {
    let vocab = vocab();
    let size = vocab.len();
    let mut seed = 0x0123_4567_89AB_CDEF;
    let modes = [(0.0, 0, 1.0), (0.8, 0, 1.0), (0.8, 40, 1.0), (0.8, 0, 0.95), (2.0, 40, 0.5)];
    for (at, schema) in SCHEMAS.iter().enumerate() {
        for (temperature, top_k, top_p) in modes {
            let constraint = Constraint::new(compile(schema), Arc::clone(&vocab), false).unwrap();
            let config = SamplerConfig { temperature, top_k, top_p, repeat_penalty: 1.0, seed: at as u64 };
            let mut sampler = Sampler::new(config, size).unwrap().constrained_by(Some(constraint));
            assert!(!sampler.picks_largest_logit());
            for _ in 0..200 {
                let logits: Vec<f32> = (0..size).map(|_| (next_random(&mut seed) % 1000) as f32 / 50.0).collect();
                let mask = sampler.constraint().unwrap().mask().unwrap();
                let token = sampler.sample(&logits, &[]).unwrap();
                assert!(mask.allows(&vocab, token));
                if temperature == 0.0 {
                    let best = (0..size as u32).filter(|&t| mask.allows(&vocab, t)).fold(f32::MIN, |m, t| m.max(logits[t as usize]));
                    assert_eq!(logits[token as usize], best);
                }
                if token == STOP {
                    break;
                }
            }
        }
    }
}

#[test]
fn a_full_automaton_is_replaced_without_losing_the_place() {
    let grammar = compile(r#"{"type":"array","items":{"type":"integer","minimum":3,"maximum":99999}}"#);
    let mut constraint = Constraint::new(grammar, vocab(), false).unwrap();
    let tokenizer = tokenizer();
    let mut text = String::from("[3");
    for value in 0..30_000 {
        text.push_str(&format!(", {}", value + 3));
    }
    text.push(']');
    for token in tokenizer.encode_plain(&text, false) {
        assert!(constraint.accept(token).unwrap());
    }
    assert!(constraint.is_finished());
}

#[test]
fn a_cached_grammar_keeps_its_states() {
    let tokenizer = tokenizer();
    let mut cache = GrammarCache::default();
    let schema = SCHEMAS[0];
    let mut first = cache.constrain(&compile(schema), &tokenizer, false).unwrap();
    let mask = first.mask().unwrap();
    assert!(first.accept(5 + u32::from(b'{')).unwrap());
    let second = cache.constrain(&compile(schema), &tokenizer, false).unwrap();
    assert!(Arc::ptr_eq(&mask, &second.mask().unwrap()));
}
