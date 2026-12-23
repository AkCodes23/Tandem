use std::time::{Duration, Instant};

use super::*;
use crate::grammar::constraint::{MAX_CACHED_BYTES, MAX_CACHED_GRAMMARS};
use crate::server::parse_completion_request;

const SHORT: Duration = Duration::from_secs(3);
const ENGINE_STACK_BYTES: usize = 2 * 1024 * 1024;

fn within<T>(limit: Duration, work: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let done = work();
    assert!(started.elapsed() < limit, "took {:?}", started.elapsed());
    done
}

fn type_text(constraint: &mut Constraint, text: &str) -> crate::error::Result<bool> {
    for token in tokenizer().encode_plain(text, false) {
        constraint.mask()?;
        if !constraint.accept(token)? {
            return Ok(false);
        }
    }
    constraint.mask()?;
    Ok(true)
}

fn definitions(count: usize, link: impl Fn(usize) -> String) -> String {
    let links: Vec<String> = (1..=count).map(|at| format!(r#""a{at}":{}"#, link(at - 1))).collect();
    format!(r#""$defs":{{"a0":{{"type":"string"}},{}}}"#, links.join(","))
}

#[test]
fn doubling_references_are_entered_once() {
    let doubled = |to| format!(r##"{{"anyOf":[{{"$ref":"#/$defs/a{to}"}},{{"$ref":"#/$defs/a{to}"}}]}}"##);
    let schema = format!(r##"{{"$ref":"#/$defs/a40",{}}}"##, definitions(40, doubled));
    within(SHORT, || check(&schema, &[r#""x""#], &["1"]));
}

#[test]
fn a_long_reference_chain_fits_the_engine_stack() {
    let count = 15_000;
    let schema = format!(
        r##"{{"anyOf":[{}],{}}}"##,
        (0..=count).map(|at| format!(r##"{{"$ref":"#/$defs/a{at}"}}"##)).collect::<Vec<_>>().join(","),
        definitions(count, |to| format!(r##"{{"$ref":"#/$defs/a{to}"}}"##)),
    );
    let run = move || within(SHORT, || check(&schema, &[r#""x""#], &["1"]));
    std::thread::Builder::new().stack_size(ENGINE_STACK_BYTES).spawn(run).unwrap().join().unwrap();
}

#[test]
fn parallel_readings_fail_the_request_and_not_the_server() {
    let options = vec![r##"{"items":{"$ref":"#"}}"##; 1000].join(",");
    let grammar = compile(&format!(r#"{{"anyOf":[{options}]}}"#));
    let failed = within(SHORT, || {
        Constraint::new(grammar, vocab(), false).and_then(|mut constraint| type_text(&mut constraint, "[[[["))
    });
    assert!(failed.unwrap_err().to_string().contains("output grammar"));
}

#[test]
fn a_failed_request_leaves_the_shared_automaton_usable() {
    let options = vec![r##"{"items":{"$ref":"#"}}"##; 1000].join(",");
    let grammar = compile(&format!(r#"{{"anyOf":[{{"type":"null"}},{options}]}}"#));
    let mut cache = GrammarCache::default();
    let mut first = cache.constrain(&grammar, &tokenizer(), false).unwrap();
    assert!(type_text(&mut first, "[[[[").is_err());
    let mut second = cache.constrain(&grammar, &tokenizer(), false).unwrap();
    for token in tokenizer().encode_plain("null", false) {
        assert!(second.accept(token).unwrap());
    }
    assert!(second.is_finished());
}

#[test]
fn repeated_types_are_compiled_once() {
    let names: Vec<String> = (0..45_000).map(|at| format!(r#""n{at}""#)).collect();
    let schema = format!(r#"{{"type":[{}],"required":[{}]}}"#, vec![r#""object""#; 45_000].join(","), names.join(","));
    let refused = within(SHORT, || try_compile(&schema, Leniency::Relaxed)).unwrap_err();
    assert!(refused.contains("too large"), "{refused}");

    let strings = format!(r#"{{"type":[{}],"maxLength":1000}}"#, vec![r#""string""#; 59_000].join(","));
    let grammar = within(SHORT, || compile(&strings));
    let mut constraint = Constraint::new(grammar, vocab(), false).unwrap();
    assert!(within(SHORT, || type_text(&mut constraint, "\"hello world")).unwrap());
}

#[test]
fn notes_about_dropped_keywords_stay_short() {
    let keys: Vec<String> = (0..90_000).map(|at| format!(r#""k{at}":1"#)).collect();
    let inner = format!(r#"{{{}}}"#, keys.join(","));
    let schema = |name: &str| format!(r#"{{"type":"object","properties":{{"{name}":{inner}}}}}"#);
    let (_, relaxed) = within(SHORT, || try_compile(&schema(&"n".repeat(1000)), Leniency::Relaxed)).unwrap();
    assert!(relaxed.len() <= 32 && relaxed.iter().all(|note| note.len() < 400), "{relaxed:?}");
    let refused = within(SHORT, || try_compile(&schema(&"n".repeat(1_000_000)), Leniency::Relaxed)).unwrap_err();
    assert!(refused.contains("longer than 1024 bytes") && refused.len() < 400, "{refused}");
}

#[test]
fn a_wide_schema_is_compiled_in_linear_time() {
    let options = vec!["true"; 90_000].join(",");
    let schema = format!(r#"{{"anyOf":[{options}]}}"#);
    within(SHORT, || try_compile(&schema, Leniency::Strict)).unwrap();
    let nested = format!("{}{schema}{}", r#"{"items":"#.repeat(20), "}".repeat(20));
    within(SHORT, || try_compile(&nested, Leniency::Strict)).unwrap();
}

#[test]
fn an_optional_child_is_not_offered_where_it_cannot_fit() {
    let schema = r##"{"type":"object","properties":{"child":{"$ref":"#"},"v":{"type":"integer"}},"additionalProperties":false}"##;
    let mut automaton = automaton(schema);
    let limit = node::MAX_NESTING as usize;
    let start = automaton.start(false);
    let deepest = automaton.run(start, (r#"{"child": "#.repeat(limit - 1) + "{").as_bytes());
    assert_ne!(deepest, DEAD);
    assert_eq!(automaton.run(deepest, b"\"c"), DEAD);
    let end = automaton.run(deepest, format!("\"v\": 1{}", "}".repeat(limit)).as_bytes());
    assert!(automaton.is_finished(end));
}

#[test]
fn long_integers_keep_every_digit() {
    let ids = ["1234567890123456789", "18446744073709551615", "-9223372036854775808"];
    check(r#"{"type":"integer"}"#, &ids, &["1234567890123456789.5"]);
    check(r#"{"type":"number"}"#, &ids, &[]);
    check(r#"{"type":"integer","minimum":250}"#, &[ids[0], "250", "1000"], &["249", "25", "-300"]);
    check(r#"{"type":"integer","maximum":-250}"#, &[ids[2], "-250"], &["-249", "0", "300"]);
    for bound in ["9223372036854775807", "1e300"] {
        let schema = format!(r#"{{"type":"integer","minimum":1,"maximum":{bound}}}"#);
        let (grammar, relaxed) = try_compile(&schema, Leniency::Relaxed).unwrap();
        assert_eq!(relaxed, ["'maximum' beyond 9007199254740991 at '#'"]);
        let mut automaton = Automaton::new(Arc::new(grammar), vocab());
        assert!(accepts(&mut automaton, ids[1]) && !accepts(&mut automaton, "0"));
    }
}

#[test]
fn a_length_beyond_the_limit_is_dropped_with_a_note() {
    let (_, relaxed) = try_compile(r#"{"type":"string","maxLength":100000}"#, Leniency::Relaxed).unwrap();
    assert_eq!(relaxed, ["'maxLength' above 65536 at '#'"]);
}

#[test]
fn the_raw_marker_byte_is_not_a_marker_token() {
    let vocab = vocab();
    let raw = 5 + u32::from(MARKER);
    assert!(vocab.markers().iter().all(|(name, id)| !name.is_empty() && *id != raw));
    let constraint = Constraint::new(call_grammar(), Arc::clone(&vocab), false).unwrap();
    assert!(!constraint.mask().unwrap().allows(&vocab, raw));
    assert!(!constraint.would_accept(raw).unwrap());
}

const LARGEST_SAFE: i64 = 9_007_199_254_740_991;

#[test]
fn bounds_up_to_the_largest_safe_integer_are_exact() {
    let ends = ["9007199254740991", "-9007199254740991", "9007199254740990", "0", "7"];
    let outside = ["9007199254740992", "-9007199254740992", "90071992547409910", "9007199254740991.5"];
    let range = |low: &str, high: &str| format!(r#"{{"type":"integer",{low},{high}}}"#);
    check(&range(&format!(r#""minimum":-{LARGEST_SAFE}"#), &format!(r#""maximum":{LARGEST_SAFE}"#)), &ends, &outside);
    let open = range(&format!(r#""exclusiveMinimum":-{LARGEST_SAFE}"#), &format!(r#""exclusiveMaximum":{LARGEST_SAFE}"#));
    check(&open, &["9007199254740990", "-9007199254740990"], &ends[..2]);
    check(&range(&format!(r#""minimum":{LARGEST_SAFE}"#), r#""title":"t""#), &[ends[0], outside[0]], &[ends[2], "9"]);
    check(&range(&format!(r#""maximum":-{LARGEST_SAFE}"#), r#""title":"t""#), &[ends[1], outside[1]], &["-9007199254740990"]);
    for bound in ["9007199254740992", "-9007199254740992"] {
        let refused = try_compile(&range(&format!(r#""maximum":{bound}"#), r#""title":"t""#), Leniency::Strict).unwrap_err();
        assert!(refused.contains("'maximum' beyond 9007199254740991"), "{refused}");
    }
}

#[test]
fn an_array_index_has_one_spelling() {
    let schema = |index: &str| format!(r##"{{"$ref":"#/$defs/a/{index}","$defs":{{"a":[{{"type":"null"}},{{"type":"boolean"}}]}}}}"##);
    check(&schema("0"), &["null"], &["true"]);
    check(&schema("1"), &["true"], &["null"]);
    for index in ["00", "01", "+1", "-0", "", "2", "18446744073709551616"] {
        let refused = try_compile(&schema(index), Leniency::Strict).map(|_| ()).unwrap_err();
        assert!(refused.contains("was not found"), "{index}: {refused}");
    }
}

#[test]
fn many_spellings_of_one_reference_do_not_multiply_the_work() {
    const LEVELS: u32 = 10;
    let spelled = |at: usize| (0..LEVELS).map(|level| format!("/{}", "0".repeat(at / 3usize.pow(level) % 3 + 1))).collect::<String>();
    let links: Vec<String> = (0..24_000).map(|at| format!(r##"{{"$ref":"#/$defs/a{}"}}"##, spelled(at))).collect();
    let types = format!(r#"{{"type":[{}]}}"#, vec![r#""string""#; 50_000].join(","));
    let nested = format!("{}{types}{}", "[".repeat(LEVELS as usize), "]".repeat(LEVELS as usize));
    let schema = format!(r#"{{"$defs":{{"a":{nested}}},"anyOf":[{}]}}"#, links.join(","));
    within(SHORT, || try_compile(&schema, Leniency::Strict)).map(|_| ()).unwrap_err();
}

#[test]
fn repeated_names_are_charged_before_they_are_dropped() {
    let repeated = |keyword: &str, name: &str| format!(r#"{{"{keyword}":[{}]}}"#, vec![name; 50_000].join(","));
    for schema in [repeated("type", r#""null""#), repeated("required", r#""a""#)] {
        let mut builder = GrammarBuilder::default();
        builder.spend(15_970_000);
        let parsed = parse_json(&schema).unwrap();
        let compiled = compile_schema(&mut builder, &parsed, Leniency::Strict, &mut Vec::new());
        assert!(compiled.is_err_and(|err| err.to_string().contains("too large")), "{}", &schema[..20]);
    }
}

#[test]
fn a_long_enum_is_followed_to_the_end() {
    let values: Vec<String> = (0..5000).map(|at| format!(r#""item-{at}""#)).collect();
    let schema = format!(r#"{{"type":"object","properties":{{"id":{{"enum":[{}]}}}},"required":["id"]}}"#, values.join(","));
    let mut constraint = Constraint::new(compile(&schema), vocab(), false).unwrap();
    assert!(type_text(&mut constraint, r#"{"id": "item-4999"}"#).unwrap());
    assert!(constraint.is_finished());
    check(&schema, &[r#"{"id": "item-1"}"#, r#"{"id": "item-10"}"#], &[r#"{"id": "item-5000"}"#, r#"{"id": "item-"}"#]);
}

#[test]
fn enum_values_may_be_prefixes_of_each_other() {
    check(r#"{"enum":[1,12,123,125,-1,"a","ab",null]}"#, &["1", "12", "123", "125", "-1", "\"a\"", "\"ab\"", "null"], &["13", "124", "1234", "-12", "\"b\"", "\"", "nul", ""]);
    check(r#"{"type":"object","properties":{"n":{"enum":[1,12]}},"required":["n"]}"#, &[r#"{"n": 1}"#, r#"{"n": 12}"#], &[r#"{"n": 2}"#, r#"{"n": 122}"#]);
    check(r#"{"enum":[{"a":1},{"a":12},[]]}"#, &[r#"{"a": 1}"#, r#"{"a": 12}"#, "[]"], &[r#"{"a": }"#]);
}

fn counting_schema(name: &str) -> String {
    format!(r#"{{"title":"{name}","type":"array","items":{{"type":"integer","minimum":3,"maximum":999999}},"minItems":{}}}"#, name.len())
}

fn grow(constraint: &Constraint, values: usize) {
    let mut automaton = constraint.automaton.lock().unwrap();
    automaton.allow(usize::MAX);
    let text: String = (0..values).map(|value| format!("{} {}", if value == 0 { "[3," } else { "," }, value + 3)).collect();
    let start = automaton.start(false);
    automaton.run(start, text.as_bytes());
}

fn holds(cache: &GrammarCache, schema: &str) -> bool {
    let grammar = compile(schema);
    cache.automata.iter().any(|(known, _)| *known == grammar)
}

#[test]
fn a_full_automaton_leaves_the_cache_before_a_good_one() {
    let tokenizer = tokenizer();
    let mut cache = GrammarCache::default();
    let schemas: Vec<String> = (0..=MAX_CACHED_GRAMMARS).map(|at| counting_schema(&"n".repeat(at + 1))).collect();
    for (at, schema) in schemas.iter().enumerate() {
        let constraint = cache.constrain(&compile(schema), &tokenizer, false).unwrap();
        if at == 1 {
            grow(&constraint, 30_000);
            assert!(constraint.automaton.lock().unwrap().is_full());
        }
    }
    assert!(holds(&cache, &schemas[0]) && !holds(&cache, &schemas[1]));
}

#[test]
fn a_grammar_that_cannot_start_is_not_cached() {
    let options: Vec<String> = (0..3000).map(|at| format!(r#"{{"type":"array","minItems":{at}}}"#)).collect();
    let mut cache = GrammarCache::default();
    let grammar = compile(&format!(r#"{{"anyOf":[{}]}}"#, options.join(",")));
    assert!(cache.constrain(&grammar, &tokenizer(), false).is_err());
    assert!(cache.automata.is_empty());
}

#[test]
fn one_request_cannot_use_up_the_memory_of_another() {
    let grammar = compile(&counting_schema("n"));
    let mut cache = GrammarCache::default();
    let first = cache.constrain(&grammar, &tokenizer(), false).unwrap();
    let mut second = cache.constrain(&grammar, &tokenizer(), false).unwrap();
    grow(&first, 60_000);
    assert!(first.automaton.lock().unwrap().left().is_err());
    assert!(type_text(&mut second, "[4, 70001]").unwrap());
    assert!(second.is_finished());
}

#[test]
fn the_cache_shrinks_when_its_requests_have_ended() {
    let tokenizer = tokenizer();
    let mut cache = GrammarCache::default();
    for name in ["n", "nn", "nnn", "nnnn"] {
        let constraint = cache.constrain(&compile(&counting_schema(name)), &tokenizer, false).unwrap();
        grow(&constraint, 16_000);
        assert!(!constraint.automaton.lock().unwrap().is_full());
    }
    let weight = |cache: &GrammarCache| cache.automata.iter().map(|(_, automaton)| automaton.lock().unwrap().weight()).sum::<usize>();
    assert!(weight(&cache) > MAX_CACHED_BYTES, "{}", weight(&cache));
    cache.begin_step();
    assert!(weight(&cache) <= MAX_CACHED_BYTES && !cache.automata.is_empty(), "{}", weight(&cache));
}

#[test]
fn a_compiled_grammar_counts_as_memory() {
    let grammar = compile(&format!(r#"{{"const":"{}"}}"#, "x".repeat(2_000_000)));
    assert!(Automaton::new(grammar, vocab()).weight() > 2_000_000);
}

#[test]
fn heights_are_found_in_linear_time() {
    const LINKS: u32 = 50_000;
    let mut builder = GrammarBuilder::default();
    let ids: Vec<u32> = (0..=LINKS).map(|_| builder.add(Node::Pending)).collect();
    for pair in ids.windows(2) {
        builder.fill(pair[0], Node::Choice(vec![pair[1]]));
    }
    builder.fill(ids[LINKS as usize], Node::Number);
    within(SHORT, || builder.finish(ids[0])).unwrap();
}

#[test]
fn a_joined_schema_still_gives_an_object_to_a_tool() {
    let body = r#"{"messages":[{"role":"user","content":"x"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{"allOf":[{"type":"object"},{"required":["a"]}]}}}]}"#;
    let grammar = parse_completion_request(body, 1000).unwrap().chat.grammar.unwrap();
    let mut automaton = Automaton::new(grammar, vocab());
    let start = automaton.start(false);
    let head = automaton.run(start, &[&[MARKER][..], b"<tool_call>\n{\"name\": \"f\", \"arguments\": "].concat());
    assert_ne!(head, DEAD);
    assert_eq!(automaton.run(head, b"123"), DEAD);
    assert_eq!(automaton.run(head, b"\"a\""), DEAD);
    assert_ne!(automaton.run(head, b"{\"a\": 123}}\n"), DEAD);
}
