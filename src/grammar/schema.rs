use std::collections::{HashMap, HashSet};
use std::fmt;

use super::frames::NO_LIMIT;
use super::node::{Field, GrammarBuilder, Node, NodeId, TOO_LARGE, UNBOUNDED};
use crate::json::{JsonObject, JsonValue};

const MAX_COMPILE_DEPTH: usize = 128;
const MAX_OPTIONAL_PROPERTIES: usize = 512;
const MAX_LENGTH: u32 = 65_536;
const MAX_NAME_BYTES: usize = 1024;
const MAX_NOTES: usize = 32;
const MAX_SHOWN_CHARACTERS: usize = 80;
const MAX_SHOWN_STEPS: usize = 12;
const MAX_TRACKED_INTEGER: f64 = 9_007_199_254_740_991.0;

const ANNOTATIONS: [&str; 13] = [
    "title", "description", "default", "examples", "example", "deprecated", "readOnly", "writeOnly",
    "$schema", "$id", "$comment", "$defs", "definitions",
];
const TYPE_KEYWORDS: [&str; 14] = [
    "type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
    "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "allOf",
];
const TYPE_NAMES: [&str; 7] = ["object", "array", "string", "number", "integer", "boolean", "null"];
const FORMS: [&str; 5] = ["$ref", "const", "enum", "anyOf", "oneOf"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leniency {
    Strict,
    Relaxed,
}

#[derive(Clone, Copy)]
enum Part<'a> {
    Root(&'a str),
    Name(&'a str),
    Index(usize),
}

#[derive(Clone, Copy)]
struct Path<'a> {
    parent: Option<&'a Path<'a>>,
    part: Part<'a>,
}

impl<'a> Path<'a> {
    fn root(name: &'a str) -> Self {
        Self { parent: None, part: Part::Root(name) }
    }

    fn name(&'a self, name: &'a str) -> Self {
        Self { parent: Some(self), part: Part::Name(name) }
    }

    fn index(&'a self, at: usize) -> Self {
        Self { parent: Some(self), part: Part::Index(at) }
    }
}

impl fmt::Display for Path<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let steps: Vec<&Path> = std::iter::successors(Some(self), |path| path.parent).collect();
        let (shown, hidden) = steps.split_at(steps.len().min(MAX_SHOWN_STEPS));
        for path in shown.iter().chain(hidden.last()).rev() {
            match path.part {
                Part::Root(name) => write!(f, "{}", clip(name))?,
                Part::Name(name) => write!(f, "/{}", clip(name))?,
                Part::Index(at) => write!(f, "/{at}")?,
            }
        }
        Ok(())
    }
}

fn clip(text: &str) -> String {
    match text.char_indices().nth(MAX_SHOWN_CHARACTERS) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_string(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaError {
    path: String,
    reason: String,
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at '{}'", self.reason, self.path)
    }
}

type Compiled<T> = std::result::Result<T, SchemaError>;

pub fn compile_schema(
    builder: &mut GrammarBuilder,
    schema: &JsonValue,
    leniency: Leniency,
    relaxed: &mut Vec<String>,
) -> Compiled<NodeId> {
    let mut compiler =
        Compiler { builder, root: schema, leniency, relaxed, refs: HashMap::new(), any: None, depth: 0 };
    compiler.compile(schema, &Path::root("#"))
}

pub fn any_object(builder: &mut GrammarBuilder) -> NodeId {
    AnyValue::build(builder).object
}

#[derive(Clone, Copy)]
struct AnyValue {
    value: NodeId,
    object: NodeId,
}

impl AnyValue {
    fn build(builder: &mut GrammarBuilder) -> Self {
        let value = builder.add(Node::Pending);
        let text = builder.add(Node::Str { min: 0, max: UNBOUNDED });
        let number = builder.add(Node::Number);
        let array = builder.add(Node::Array { item: value, min: 0, max: UNBOUNDED });
        let extra = Some(extra_field(builder, Vec::new(), value));
        let object = builder.add(Node::Object { fields: Vec::new(), extra });
        let words = ["true", "false", "null"].map(|word| builder.bytes(word));
        let options = [text, number, array, object].into_iter().chain(words).collect();
        builder.fill(value, Node::Choice(options));
        Self { value, object }
    }
}

fn extra_field(builder: &mut GrammarBuilder, avoid: Vec<String>, value: NodeId) -> Field {
    let key = builder.add(Node::Key { avoid });
    let first = builder.seq(vec![key, value]);
    let space = builder.bytes(" ");
    let later = builder.seq(vec![space, key, value]);
    Field { required: false, first, later }
}

struct Compiler<'a> {
    builder: &'a mut GrammarBuilder,
    root: &'a JsonValue,
    leniency: Leniency,
    relaxed: &'a mut Vec<String>,
    refs: HashMap<String, NodeId>,
    any: Option<AnyValue>,
    depth: usize,
}

fn fail<T>(path: &Path, reason: impl Into<String>) -> Compiled<T> {
    Err(SchemaError { path: path.to_string(), reason: reason.into() })
}

pub fn is_only_annotations(schema: &JsonObject) -> bool {
    schema.iter().all(|(keyword, _)| ANNOTATIONS.contains(&keyword))
}

fn has_any(schema: &JsonObject, keywords: &[&str]) -> bool {
    keywords.iter().any(|keyword| schema.contains_key(keyword))
}

impl Compiler<'_> {
    fn any(&mut self) -> AnyValue {
        match self.any {
            Some(any) => any,
            None => *self.any.insert(AnyValue::build(self.builder)),
        }
    }

    fn unsupported(&mut self, path: &Path, what: &str) -> Compiled<()> {
        if self.leniency == Leniency::Strict {
            return fail(path, format!("unsupported schema keyword {what}"));
        }
        if self.relaxed.len() < MAX_NOTES {
            self.relaxed.push(format!("{what} at '{path}'"));
        }
        Ok(())
    }

    fn charge(&mut self, work: usize, path: &Path) -> Compiled<()> {
        self.builder.spend(work);
        if self.builder.is_full() { fail(path, TOO_LARGE) } else { Ok(()) }
    }

    fn compile(&mut self, schema: &JsonValue, path: &Path) -> Compiled<NodeId> {
        self.charge(1, path)?;
        if self.depth >= MAX_COMPILE_DEPTH {
            return fail(path, "the schema is nested too deeply");
        }
        self.depth += 1;
        let node = match schema {
            JsonValue::Bool(true) => Ok(self.any().value),
            JsonValue::Bool(false) => Ok(self.builder.choice(Vec::new())),
            JsonValue::Object(schema) => self.compile_object_form(schema, path),
            _ => fail(path, "a schema must be an object or a boolean"),
        };
        self.depth -= 1;
        node
    }

    fn compile_object_form(&mut self, schema: &JsonObject, path: &Path) -> Compiled<NodeId> {
        self.check_keywords(schema, path)?;
        if let Some(target) = schema.get("$ref") {
            self.check_alone(schema, "$ref", path)?;
            return self.reference(target, path);
        }
        if let Some(constant) = schema.get("const") {
            self.check_alone(schema, "const", path)?;
            return self.literals(std::slice::from_ref(constant), schema, path);
        }
        if let Some(values) = schema.get("enum") {
            self.check_alone(schema, "enum", path)?;
            let Some(values) = values.as_array().filter(|values| !values.is_empty()) else {
                return fail(path, "'enum' must be a non-empty array");
            };
            return self.literals(values, schema, path);
        }
        for keyword in ["anyOf", "oneOf"] {
            let Some(options) = schema.get(keyword) else { continue };
            if !has_any(schema, &TYPE_KEYWORDS) {
                return self.any_of(options, keyword, path);
            }
            self.unsupported(path, &format!("'{keyword}' next to other constraints"))?;
        }
        if let Some(parts) = schema.get("allOf") {
            return self.all_of(parts, schema, path);
        }
        self.compile_types(schema, path)
    }

    fn check_keywords(&mut self, schema: &JsonObject, path: &Path) -> Compiled<()> {
        self.charge(schema.len(), path)?;
        for (keyword, value) in schema.iter() {
            if ["type", "required"].contains(&keyword) {
                self.charge(value.as_array().map_or(0, <[JsonValue]>::len), path)?;
            }
            let known = [&ANNOTATIONS[..], &TYPE_KEYWORDS, &FORMS].iter().any(|set| set.contains(&keyword));
            if !known {
                self.unsupported(path, &format!("'{}'", clip(keyword)))?;
            }
        }
        Ok(())
    }

    fn check_alone(&mut self, schema: &JsonObject, form: &str, path: &Path) -> Compiled<()> {
        let siblings = schema.iter().map(|(keyword, _)| keyword).filter(|&keyword| {
            let filters_values = keyword == "type" && form != "$ref";
            let known = TYPE_KEYWORDS.contains(&keyword) || FORMS.contains(&keyword);
            keyword != form && known && !filters_values
        });
        for sibling in siblings.map(str::to_string).collect::<Vec<_>>() {
            self.unsupported(path, &format!("'{sibling}' next to '{form}'"))?;
        }
        Ok(())
    }

    fn reference(&mut self, target: &JsonValue, path: &Path) -> Compiled<NodeId> {
        let Some(target) = target.as_str() else {
            return fail(path, "'$ref' must be a string");
        };
        self.charge(target.len(), path)?;
        if let Some(&node) = self.refs.get(target) {
            return Ok(node);
        }
        let Some(schema) = resolve_pointer(self.root, target) else {
            return fail(path, format!("'$ref' target '{}' was not found in this schema", clip(target)));
        };
        let node = self.builder.add(Node::Pending);
        self.refs.insert(target.to_string(), node);
        let compiled = self.compile(schema, &Path::root(target))?;
        self.builder.fill(node, Node::Choice(vec![compiled]));
        Ok(node)
    }

    fn literals(&mut self, values: &[JsonValue], schema: &JsonObject, path: &Path) -> Compiled<NodeId> {
        let types = match schema.get("type") {
            Some(types) => type_names(types, path)?,
            None => TYPE_NAMES.to_vec(),
        };
        self.charge(values.len(), path)?;
        let allowed = values.iter().filter(|value| types.iter().any(|name| is_of_type(value, name)));
        let mut texts: Vec<String> = allowed.map(JsonValue::dump).collect();
        self.charge(texts.iter().map(String::len).sum(), path)?;
        texts.sort_unstable();
        texts.dedup();
        if texts.is_empty() {
            return fail(path, "no listed value has the required type");
        }
        match texts.as_slice() {
            [only] => Ok(self.builder.bytes(only)),
            _ => Ok(self.builder.add(Node::Literals(texts))),
        }
    }

    fn any_of(&mut self, options: &JsonValue, keyword: &str, path: &Path) -> Compiled<NodeId> {
        let Some(options) = options.as_array().filter(|options| !options.is_empty()) else {
            return fail(path, format!("'{keyword}' must be a non-empty array"));
        };
        let nodes: Compiled<Vec<NodeId>> = options
            .iter()
            .enumerate()
            .map(|(at, option)| self.compile(option, &path.name(keyword).index(at)))
            .collect();
        Ok(self.builder.choice(nodes?))
    }

    fn all_of(&mut self, parts: &JsonValue, schema: &JsonObject, path: &Path) -> Compiled<NodeId> {
        let has_siblings = TYPE_KEYWORDS.iter().any(|&k| k != "allOf" && schema.contains_key(k));
        match parts.as_array() {
            Some([only]) if !has_siblings => self.compile(only, &path.name("allOf").index(0)),
            Some(_) => {
                self.unsupported(path, "'allOf' that joins several schemas")?;
                match has_siblings {
                    true => self.compile_types(schema, path),
                    false => Ok(self.any().value),
                }
            }
            None => fail(path, "'allOf' must be an array"),
        }
    }

    fn compile_types(&mut self, schema: &JsonObject, path: &Path) -> Compiled<NodeId> {
        let names = match schema.get("type") {
            Some(types) => type_names(types, path)?,
            None => match implied_type(schema) {
                Some(name) => vec![name],
                None => return Ok(self.any().value),
            },
        };
        let nodes: Compiled<Vec<NodeId>> =
            names.into_iter().map(|name| self.compile_type(name, schema, path)).collect();
        match nodes?.as_slice() {
            [only] => Ok(*only),
            several => Ok(self.builder.choice(several.to_vec())),
        }
    }

    fn compile_type(&mut self, name: &str, schema: &JsonObject, path: &Path) -> Compiled<NodeId> {
        match name {
            "object" => self.object(schema, path),
            "array" => self.array(schema, path),
            "string" => {
                let (min, max) = self.length_range(schema, "minLength", "maxLength", path)?;
                Ok(self.builder.add(Node::Str { min, max }))
            }
            "integer" => {
                let (min, max) = self.integer_range(schema, path)?;
                Ok(self.builder.add(Node::Integer { min, max }))
            }
            "number" => {
                for keyword in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
                    if schema.contains_key(keyword) {
                        self.unsupported(path, &format!("'{keyword}' on type 'number'"))?;
                    }
                }
                Ok(self.builder.add(Node::Number))
            }
            "boolean" => {
                let words = ["true", "false"].map(|word| self.builder.bytes(word));
                Ok(self.builder.choice(words.to_vec()))
            }
            _ => Ok(self.builder.bytes("null")),
        }
    }

    fn array(&mut self, schema: &JsonObject, path: &Path) -> Compiled<NodeId> {
        let (min, max) = self.length_range(schema, "minItems", "maxItems", path)?;
        let item = match schema.get("items") {
            Some(items) => self.compile(items, &path.name("items"))?,
            None => self.any().value,
        };
        Ok(self.builder.add(Node::Array { item, min, max }))
    }

    fn object(&mut self, schema: &JsonObject, path: &Path) -> Compiled<NodeId> {
        let required_list = required_names(schema, path)?;
        let required: HashSet<&str> = required_list.iter().copied().collect();
        let empty = JsonObject::default();
        let properties = match schema.get("properties") {
            Some(JsonValue::Object(properties)) => properties,
            Some(_) => return fail(path, "'properties' must be an object"),
            None => &empty,
        };
        let extra = match schema.get("additionalProperties") {
            Some(JsonValue::Bool(false)) => None,
            Some(extra) => Some(self.compile(extra, &path.name("additionalProperties"))?),
            None if schema.contains_key("properties") => None,
            None => Some(self.any().value),
        };
        self.charge(required_list.iter().map(|name| name.len() + 1).sum(), path)?;
        let mut fields = Vec::with_capacity(properties.len());
        for (name, property) in properties.iter() {
            check_property_name(name, path)?;
            let value = self.compile(property, &path.name("properties").name(name))?;
            fields.push(self.field(name, value, required.contains(name)));
        }
        if fields.iter().filter(|field| !field.required).count() > MAX_OPTIONAL_PROPERTIES {
            return fail(path, format!("more than {MAX_OPTIONAL_PROPERTIES} optional properties"));
        }
        let closed = schema.get("additionalProperties") == Some(&JsonValue::Bool(false));
        for name in required_list.iter().filter(|name| !properties.contains_key(name)) {
            check_property_name(name, path)?;
            if closed {
                return fail(path, format!("required property '{name}' is not declared"));
            }
            let value = extra.unwrap_or_else(|| self.any().value);
            fields.push(self.field(name, value, true));
        }
        let mut names: Vec<String> = properties.iter().map(|(name, _)| name.to_string()).collect();
        names.extend(required.iter().map(|name| name.to_string()));
        names.sort_unstable();
        names.dedup();
        let extra = extra.map(|value| extra_field(self.builder, names, value));
        Ok(self.builder.add(Node::Object { fields, extra }))
    }

    fn length_range(&mut self, schema: &JsonObject, low: &str, high: &str, path: &Path) -> Compiled<(u32, u32)> {
        let mut read = |keyword: &str| -> Compiled<Option<u32>> {
            let Some(value) = schema.get(keyword) else {
                return Ok(None);
            };
            match value.as_f64() {
                Some(n) if n >= 0.0 && n.fract() == 0.0 && n <= f64::from(MAX_LENGTH) => Ok(Some(n as u32)),
                Some(n) if n >= 0.0 && n.fract() == 0.0 => {
                    self.unsupported(path, &format!("'{keyword}' above {MAX_LENGTH}"))?;
                    Ok(None)
                }
                _ => fail(path, format!("'{keyword}' must be a non-negative integer")),
            }
        };
        let min = read(low)?.unwrap_or(0);
        let max = read(high)?.unwrap_or(UNBOUNDED);
        match min <= max {
            true => Ok((min, max)),
            false => fail(path, format!("'{low}' is larger than '{high}'")),
        }
    }

    fn integer_range(&mut self, schema: &JsonObject, path: &Path) -> Compiled<(i64, i64)> {
        let mut read = |keyword: &str| -> Compiled<Option<f64>> {
            match schema.get(keyword).map(JsonValue::as_f64) {
                None => Ok(None),
                Some(Some(n)) if n.abs() <= MAX_TRACKED_INTEGER => Ok(Some(n)),
                Some(Some(_)) => {
                    self.unsupported(path, &format!("'{keyword}' beyond {MAX_TRACKED_INTEGER}"))?;
                    Ok(None)
                }
                Some(None) => fail(path, format!("'{keyword}' must be a number")),
            }
        };
        let above = read("exclusiveMinimum")?.map(|n| n.floor() + 1.0);
        let below = read("exclusiveMaximum")?.map(|n| n.ceil() - 1.0);
        let low = read("minimum")?.map(f64::ceil).into_iter().chain(above).reduce(f64::max);
        let high = read("maximum")?.map(f64::floor).into_iter().chain(below).reduce(f64::min);
        match (low, high) {
            (Some(low), Some(high)) if low > high => fail(path, "no integer lies in the given range"),
            _ => Ok((low.map_or(-NO_LIMIT, |n| n as i64), high.map_or(NO_LIMIT, |n| n as i64))),
        }
    }

    fn field(&mut self, name: &str, value: NodeId, required: bool) -> Field {
        let key = format!("{}: ", JsonValue::String(name.to_string()).dump());
        let first_key = self.builder.bytes(&key);
        let later_key = self.builder.bytes(&format!(" {key}"));
        Field {
            required,
            first: self.builder.seq(vec![first_key, value]),
            later: self.builder.seq(vec![later_key, value]),
        }
    }
}

fn check_property_name(name: &str, path: &Path) -> Compiled<()> {
    match name.len() <= MAX_NAME_BYTES {
        true => Ok(()),
        false => fail(path, format!("the property name '{}' is longer than {MAX_NAME_BYTES} bytes", clip(name))),
    }
}

fn resolve_pointer<'a>(root: &'a JsonValue, target: &str) -> Option<&'a JsonValue> {
    let pointer = target.strip_prefix('#')?;
    if pointer.is_empty() {
        return Some(root);
    }
    pointer.strip_prefix('/')?.split('/').try_fold(root, |value, part| {
        let key = part.replace("~1", "/").replace("~0", "~");
        match value {
            JsonValue::Object(object) => object.get(&key),
            JsonValue::Array(items) => items.get(key.parse::<usize>().ok().filter(|at| at.to_string() == key)?),
            _ => None,
        }
    })
}

fn implied_type(schema: &JsonObject) -> Option<&'static str> {
    let hints: [(&[&str], &str); 3] = [
        (&["properties", "required", "additionalProperties"], "object"),
        (&["items", "minItems", "maxItems"], "array"),
        (&["minLength", "maxLength"], "string"),
    ];
    let numeric: (&[&str], &str) = (&["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"], "number");
    hints.into_iter().chain([numeric]).find(|(keywords, _)| has_any(schema, keywords)).map(|(_, name)| name)
}

fn type_names<'a>(types: &'a JsonValue, path: &Path) -> Compiled<Vec<&'a str>> {
    let names: Option<Vec<&str>> = match types {
        JsonValue::String(name) => Some(vec![name.as_str()]),
        JsonValue::Array(names) if !names.is_empty() => names.iter().map(JsonValue::as_str).collect(),
        _ => None,
    };
    let Some(names) = names else {
        return fail(path, "'type' must be a string or a non-empty array of strings");
    };
    match names.iter().find(|name| !TYPE_NAMES.contains(name)) {
        Some(unknown) => fail(path, format!("unknown type '{}'", clip(unknown))),
        None => {
            let mut seen = HashSet::new();
            Ok(names.into_iter().filter(|name| seen.insert(*name)).collect())
        }
    }
}

fn is_of_type(value: &JsonValue, name: &str) -> bool {
    match value {
        JsonValue::Null => name == "null",
        JsonValue::Bool(_) => name == "boolean",
        JsonValue::Number(number) => name == "number" || (name == "integer" && number.value().fract() == 0.0),
        JsonValue::String(_) => name == "string",
        JsonValue::Array(_) => name == "array",
        JsonValue::Object(_) => name == "object",
    }
}

fn required_names<'a>(schema: &'a JsonObject, path: &Path) -> Compiled<Vec<&'a str>> {
    let Some(required) = schema.get("required") else {
        return Ok(Vec::new());
    };
    let names: Option<Vec<&str>> =
        required.as_array().and_then(|names| names.iter().map(JsonValue::as_str).collect());
    match names {
        Some(names) => {
            let mut seen = HashSet::new();
            Ok(names.into_iter().filter(|name| seen.insert(*name)).collect())
        }
        None => fail(path, "'required' must be an array of strings"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    #[test]
    fn valid_one_of_compiles_without_relaxation_in_strict_and_relaxed_modes() {
        let schema = parse_json(r#"{"oneOf":[{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]},{"type":"object","properties":{"b":{"type":"integer"}},"required":["b"]}]}"#).unwrap();
        for leniency in [Leniency::Strict, Leniency::Relaxed] {
            let mut builder = GrammarBuilder::default();
            let mut relaxed = Vec::new();
            assert!(compile_schema(&mut builder, &schema, leniency, &mut relaxed).is_ok(), "{leniency:?}");
            assert!(relaxed.is_empty(), "{leniency:?}: {relaxed:?}");
        }
    }

    #[test]
    fn one_of_next_to_ref_or_type_is_refused_in_strict_and_noted_in_relaxed() {
        for raw in [
            r#"{"oneOf":[{"type":"string"}],"type":"string"}"#,
            r##"{"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s","oneOf":[{"type":"string"}]}"##,
            r#"{"const":1,"oneOf":[{"type":"integer"}]}"#,
        ] {
            let schema = parse_json(raw).unwrap();
            let mut builder = GrammarBuilder::default();
            let mut relaxed = Vec::new();
            assert!(compile_schema(&mut builder, &schema, Leniency::Strict, &mut relaxed).is_err(), "{raw}");
            let mut builder = GrammarBuilder::default();
            assert!(compile_schema(&mut builder, &schema, Leniency::Relaxed, &mut relaxed).is_ok(), "{raw}");
            assert!(!relaxed.is_empty(), "{raw}");
        }
    }
}
