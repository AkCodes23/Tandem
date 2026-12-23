use super::JsonValue;

fn resolve<'a>(root: &'a JsonValue, target: &str) -> &'a JsonValue {
    let parts = target.trim_start_matches('#').split('/').filter(|part| !part.is_empty());
    parts.fold(root, |value, part| value.as_object().unwrap().get(part).unwrap())
}

fn has_type(value: &JsonValue, name: &str) -> bool {
    match value {
        JsonValue::Null => name == "null",
        JsonValue::Bool(_) => name == "boolean",
        JsonValue::Number(n) => name == "number" || (name == "integer" && n.value().fract() == 0.0),
        JsonValue::String(_) => name == "string",
        JsonValue::Array(_) => name == "array",
        JsonValue::Object(_) => name == "object",
    }
}

pub fn is_valid(value: &JsonValue, schema: &JsonValue, root: &JsonValue) -> bool {
    let Some(rules) = schema.as_object() else {
        return schema.as_bool() == Some(true);
    };
    let limit = |name: &str, default: f64| rules.get(name).and_then(JsonValue::as_f64).unwrap_or(default);
    let within = |count: usize, low: &str, high: &str| {
        (limit(low, 0.0)..=limit(high, f64::MAX)).contains(&(count as f64))
    };
    let reference = rules.get("$ref").and_then(JsonValue::as_str);
    if reference.is_some_and(|target| !is_valid(value, resolve(root, target), root)) {
        return false;
    }
    let any_of = rules.get("anyOf").and_then(JsonValue::as_array);
    if any_of.is_some_and(|options| !options.iter().any(|option| is_valid(value, option, root))) {
        return false;
    }
    if rules.get("const").is_some_and(|constant| constant != value) {
        return false;
    }
    if rules.get("enum").and_then(JsonValue::as_array).is_some_and(|values| !values.contains(value)) {
        return false;
    }
    let type_matches = match rules.get("type") {
        Some(JsonValue::String(name)) => has_type(value, name),
        Some(JsonValue::Array(names)) => names.iter().any(|name| has_type(value, name.as_str().unwrap())),
        _ => true,
    };
    type_matches
        && match value {
            JsonValue::String(text) => within(text.chars().count(), "minLength", "maxLength"),
            JsonValue::Number(n) => (limit("minimum", f64::MIN)..=limit("maximum", f64::MAX)).contains(&n.value()),
            JsonValue::Array(items) => {
                within(items.len(), "minItems", "maxItems")
                    && rules.get("items").is_none_or(|item| items.iter().all(|value| is_valid(value, item, root)))
            }
            JsonValue::Object(object) => {
                let open = JsonValue::Bool(true);
                let properties = rules.get("properties").and_then(JsonValue::as_object);
                let extra = rules.get("additionalProperties").unwrap_or(&open);
                let required = rules.get("required").and_then(JsonValue::as_array).unwrap_or(&[]);
                required.iter().all(|name| object.contains_key(name.as_str().unwrap()))
                    && object.iter().all(|(key, value)| {
                        is_valid(value, properties.and_then(|p| p.get(key)).unwrap_or(extra), root)
                    })
            }
            _ => true,
        }
}
