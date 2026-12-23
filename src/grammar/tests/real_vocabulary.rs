use std::time::{Duration, Instant};

use super::*;
use crate::gguf::GgufFile;
use crate::grammar::constraint::{MAX_CACHED_BYTES, MAX_CACHED_GRAMMARS, MOST_CREDIT};
use crate::server::parse_completion_request;

const MODEL: &str = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";
const LONGEST_STALL: Duration = Duration::from_secs(1);

struct Walk {
    lowest_credit: usize,
    heaviest: usize,
    forks: usize,
    slowest: Duration,
    total: Duration,
    tokens: usize,
}

fn real_tokenizer() -> Tokenizer {
    assert!(std::path::Path::new(MODEL).exists(), "{MODEL} is missing, so the limits were not checked");
    Tokenizer::from_gguf(&GgufFile::open(MODEL).unwrap()).unwrap()
}

fn grammar_of(fields: &str) -> Arc<Grammar> {
    let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{fields}}}"#);
    parse_completion_request(&body, 1000).unwrap().chat.grammar.unwrap()
}

fn schema_fields(schema: &str) -> String {
    format!(r#""response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{schema}}}}}"#)
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
    let mut tokens = Vec::new();
    for (at, piece) in text.split('|').enumerate() {
        match at % 2 {
            1 => tokens.push(tokenizer.token_id(piece).unwrap()),
            _ => tokens.extend(tokenizer.encode_plain(piece, false)),
        }
    }
    tokens
}

fn walk(constraint: &mut Constraint, tokens: &[u32]) -> crate::error::Result<Walk> {
    let mut seen =
        Walk { lowest_credit: MOST_CREDIT, heaviest: 0, forks: 0, slowest: Duration::ZERO, total: Duration::ZERO, tokens: tokens.len() };
    for &token in tokens {
        let before = Arc::clone(&constraint.automaton);
        let started = Instant::now();
        let mask = constraint.mask();
        seen.slowest = seen.slowest.max(started.elapsed());
        seen.lowest_credit = seen.lowest_credit.min(constraint.credit.get());
        assert!(mask?.allows(constraint.vocab(), token), "token {token}");
        assert!(constraint.accept(token)?);
        seen.total += started.elapsed();
        seen.heaviest = seen.heaviest.max(before.lock().unwrap().weight());
        seen.forks += usize::from(!Arc::ptr_eq(&before, &constraint.automaton));
    }
    Ok(seen)
}

fn long_document() -> String {
    let leaves = ["1", "-2.5e3", "\"text, with \\\"quotes\\\" é\"", "true", "null", "[]", "{}"];
    let nested = (0..12).map(|depth| {
        let leaf = leaves[depth % leaves.len()];
        let (open, close): (String, String) = (0..depth)
            .map(|at| if (at + depth) % 3 == 0 { ("[7, ", "]") } else { ("{\"key name\": ", "}") })
            .fold(Default::default(), |(open, close), (left, right)| (open + left, right.to_string() + &close));
        format!("\"part {depth}\": {open}{leaf}{close}")
    });
    format!("{{{}}}", nested.collect::<Vec<_>>().join(", "))
}

fn cases() -> Vec<(String, String, String)> {
    let book = r#"{"title": "A \"quoted\" title, naïve", "summary": "Two sentences. Here is one more.", "year": 1984, "rating": 4.5, "tags": ["classic", "long"]}"#;
    let books = r#"{"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"title":{"type":"string"},"summary":{"type":"string"},"year":{"type":"integer"},"rating":{"type":"number"},"tags":{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":4}},"required":["title","summary","year","rating","tags"]},"minItems":12,"maxItems":12}},"required":["items"]}"#;
    let any = r#"{"a": [1, 2.5, {"b": null, "c": [[], {}, [true, false]]}], "long key": "some text with words", "d": -12}"#;
    let tools: Vec<String> = (0..50)
        .map(|at| format!(r#"{{"type":"function","function":{{"name":"tool_{at}","parameters":{{"type":"object","properties":{{"path":{{"type":"string"}},"count":{{"type":"integer","minimum":1,"maximum":5000}},"mode":{{"enum":["read","write"]}}}},"required":["path"]}}}}}}"#))
        .collect();
    let calls = [3, 49].map(|at| format!("|<tool_call>|\n{{\"name\": \"tool_{at}\", \"arguments\": {{\"path\": \"src/main.rs\", \"count\": 120, \"mode\": \"read\"}}}}\n|</tool_call>|"));
    let names: Vec<String> = (0..400).map(|at| format!(r#""option_{at}":{{"type":["string","integer","null"]}}"#)).collect();
    let options = (0..400).step_by(7).map(|at| format!(r#""option_{at}": {at}"#)).collect::<Vec<_>>().join(", ");
    let ids: Vec<String> = (0..5000).map(|at| format!(r#""item-{at}""#)).collect();
    let ids = format!(r#"{{"type":"object","properties":{{"id":{{"enum":[{}]}}}},"required":["id"]}}"#, ids.join(","));
    vec![
        ("5000 values".into(), schema_fields(&ids), r#"{"id": "item-4321"}"#.into()),
        ("books".into(), schema_fields(books), format!(r#"{{"items": [{}]}}"#, vec![book; 12].join(", "))),
        ("json_object".into(), r#""response_format":{"type":"json_object"}"#.into(), any.into()),
        ("long json_object".into(), r#""response_format":{"type":"json_object"}"#.into(), long_document()),
        ("50 tools".into(), format!(r#""tools":[{}]"#, tools.join(",")), format!("Looking.\n{}", calls.join("\n"))),
        ("400 options".into(), schema_fields(&format!(r#"{{"type":"object","properties":{{{}}}}}"#, names.join(","))), format!("{{{options}}}")),
    ]
}

#[test]
fn ordinary_requests_stay_far_below_the_limits() {
    let tokenizer = real_tokenizer();
    let mut cache = GrammarCache::default();
    for (name, fields, text) in cases() {
        let grammar = grammar_of(&fields);
        let tokens = encode(&tokenizer, &text);
        for round in ["cold", "warm"] {
            let mut constraint = cache.constrain(&grammar, &tokenizer, false).unwrap();
            let Walk { lowest_credit, heaviest, forks, slowest, total, tokens } =
                walk(&mut constraint, &tokens).unwrap_or_else(|err| panic!("{name}: {err}"));
            println!("{name} {round}: tokens {tokens} lowest credit {lowest_credit} KB {} forks {forks} slowest {slowest:?} total {total:?}", heaviest / 1024);
            assert!(constraint.is_finished() || name == "50 tools", "{name}");
            assert!(lowest_credit > MOST_CREDIT / 2 && forks == 0, "{name}: {lowest_credit} {forks}");
        }
    }
}

#[test]
fn a_hostile_schema_cannot_stall_the_engine_for_long() {
    let tokenizer = real_tokenizer();
    let mut cache = GrammarCache::default();
    let doubled: Vec<String> = (1..=40)
        .map(|at| format!(r##""a{at}":{{"anyOf":[{{"$ref":"#/$defs/a{0}"}},{{"$ref":"#/$defs/a{0}"}}]}}"##, at - 1))
        .collect();
    let wide = |count: usize| format!(r#"{{"anyOf":[{}]}}"#, vec![r##"{"items":{"$ref":"#"}}"##; count].join(","));
    for (name, schema, text) in [
        ("doubling", format!(r##"{{"$ref":"#/$defs/a40","$defs":{{"a0":{{"type":"string"}},{}}}}}"##, doubled.join(",")), "\"hello\""),
        ("parallel 1000", wide(1000), "[[[]]]"),
        ("parallel 40", wide(40), "[[[[[[]]]]]]"),
        ("parallel 3", wide(3), "[[[[[[[[[[[[[[[[]]]]]]]]]]]]]]]]"),
        ("strings", format!(r#"{{"type":[{}],"maxLength":1000}}"#, vec![r#""string""#; 59_000].join(",")), "\"hello\""),
    ] {
        let grammar = grammar_of(&schema_fields(&schema));
        let tokens = encode(&tokenizer, text);
        let started = Instant::now();
        let ended = cache.constrain(&grammar, &tokenizer, false).and_then(|mut constraint| walk(&mut constraint, &tokens));
        let elapsed = started.elapsed();
        println!("{name}: {elapsed:?} {:?}", ended.as_ref().map(|walk| (walk.slowest, walk.lowest_credit)).map_err(ToString::to_string));
        assert!(elapsed < LONGEST_STALL, "{name}: {elapsed:?}");
    }
}

#[test]
fn the_cache_keeps_a_bounded_amount_after_requests_end() {
    let tokenizer = real_tokenizer();
    let mut cache = GrammarCache::default();
    let mut heaviest = 0;
    for at in 0..20 {
        let schema = format!(r#"{{"type":"object","properties":{{"field_{at}":{{}}}},"required":["field_{at}"]}}"#);
        let text = format!(r#"{{"field_{at}": {}}}"#, long_document());
        let mut constraint = cache.constrain(&grammar_of(&schema_fields(&schema)), &tokenizer, false).unwrap();
        walk(&mut constraint, &encode(&tokenizer, &text)).unwrap();
        let before_the_last = &cache.automata[..cache.automata.len() - 1];
        let kept: usize = before_the_last.iter().map(|(_, automaton)| automaton.lock().unwrap().weight()).sum();
        assert!(kept <= MAX_CACHED_BYTES && cache.automata.len() <= MAX_CACHED_GRAMMARS, "{kept} {}", cache.automata.len());
        heaviest = heaviest.max(kept);
    }
    println!("cache kept {} grammars, at most {} KB before the newest", cache.automata.len(), heaviest / 1024);
    assert!(cache.automata.len() < 20);
}
