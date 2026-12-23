use std::sync::Arc;

use crate::grammar::{Grammar, GrammarBuilder, Leniency, Node, NodeId, any_object, compile_schema, is_only_annotations};
use crate::json::{JsonObject, JsonValue, parse_json};

use super::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN};

const MAX_TOOLS: usize = 256;
const MAX_TOOL_NAME_BYTES: usize = 128;

type Parsed<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub parameters: Option<JsonValue>,
    pub strict: bool,
    pub definition: JsonValue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

pub fn parse_tools(request: &JsonObject) -> Parsed<Vec<Tool>> {
    let items = match request.get("tools") {
        None | Some(JsonValue::Null) => return Ok(Vec::new()),
        Some(JsonValue::Array(items)) => items,
        Some(_) => return Err("'tools' must be an array".to_string()),
    };
    if items.len() > MAX_TOOLS {
        return Err(format!("'tools' may hold at most {MAX_TOOLS} entries"));
    }
    let mut tools: Vec<Tool> = Vec::with_capacity(items.len());
    for (at, item) in items.iter().enumerate() {
        let tool = parse_tool(item).map_err(|reason| format!("tools[{at}]: {reason}"))?;
        if tools.iter().any(|known| known.name == tool.name) {
            return Err(format!("tools[{at}]: the name '{}' is used twice", tool.name));
        }
        tools.push(tool);
    }
    Ok(tools)
}

fn parse_tool(item: &JsonValue) -> Parsed<Tool> {
    let tool = item.as_object().ok_or("a tool must be an object")?;
    if tool.get("type").and_then(JsonValue::as_str) != Some("function") {
        return Err("only tools of type 'function' are supported".to_string());
    }
    let function = tool.get("function").and_then(JsonValue::as_object).ok_or("'function' must be an object")?;
    let name = function.get("name").and_then(JsonValue::as_str).ok_or("'function.name' must be a string")?;
    check_name(name)?;
    let parameters = match function.get("parameters") {
        None | Some(JsonValue::Null) => None,
        Some(parameters @ JsonValue::Object(_)) => Some(parameters.clone()),
        Some(_) => return Err("'function.parameters' must be a JSON schema object".to_string()),
    };
    if function.get("description").is_some_and(|text| text.as_str().is_none() && !text.is_null()) {
        return Err("'function.description' must be a string".to_string());
    }
    let strict = match function.get("strict") {
        None | Some(JsonValue::Null) => false,
        Some(JsonValue::Bool(strict)) => *strict,
        Some(_) => return Err("'function.strict' must be a boolean".to_string()),
    };
    Ok(Tool { name: name.to_string(), parameters, strict, definition: item.clone() })
}

pub fn check_name(name: &str) -> Parsed<()> {
    let is_allowed = |byte: u8| byte.is_ascii_alphanumeric() || b"_-.:/".contains(&byte);
    match (1..=MAX_TOOL_NAME_BYTES).contains(&name.len()) && name.bytes().all(is_allowed) {
        true => Ok(()),
        false => Err(format!(
            "a function name must be 1 to {MAX_TOOL_NAME_BYTES} letters, digits or any of '_-.:/'"
        )),
    }
}

pub fn parse_tool_choice(request: &JsonObject, tools: &[Tool]) -> Parsed<ToolChoice> {
    let choice = match request.get("tool_choice") {
        None | Some(JsonValue::Null) if tools.is_empty() => ToolChoice::None,
        None | Some(JsonValue::Null) => ToolChoice::Auto,
        Some(JsonValue::String(choice)) => match choice.as_str() {
            "auto" if tools.is_empty() => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            other => return Err(format!("unknown 'tool_choice' value '{other}'")),
        },
        Some(JsonValue::Object(choice)) => ToolChoice::Named(chosen_name(choice)?),
        Some(_) => return Err("'tool_choice' must be a string or an object".to_string()),
    };
    match &choice {
        ToolChoice::Required if tools.is_empty() => Err("'tool_choice' needs a non-empty 'tools'".to_string()),
        ToolChoice::Named(name) if !tools.iter().any(|tool| tool.name == *name) => {
            Err(format!("'tool_choice' names '{name}', which is not in 'tools'"))
        }
        _ => Ok(choice),
    }
}

fn chosen_name(choice: &JsonObject) -> Parsed<String> {
    let is_function = choice.get("type").and_then(JsonValue::as_str) == Some("function");
    let function = choice.get("function").and_then(JsonValue::as_object);
    let name = function.and_then(|function| function.get("name")).and_then(JsonValue::as_str);
    match name.filter(|_| is_function) {
        Some(name) => Ok(name.to_string()),
        None => Err("'tool_choice' must look like {\"type\": \"function\", \"function\": {\"name\": ...}}".to_string()),
    }
}

pub fn parse_response_format(request: &JsonObject) -> Parsed<Option<JsonValue>> {
    let format = match request.get("response_format") {
        None | Some(JsonValue::Null) => return Ok(None),
        Some(JsonValue::Object(format)) => format,
        Some(_) => return Err("'response_format' must be an object".to_string()),
    };
    let any = || parse_json(r#"{"type": "object"}"#).map(Some);
    match format.get("type").and_then(JsonValue::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => format.get("schema").map_or_else(any, |schema| Ok(Some(schema.clone()))),
        Some("json_schema") => {
            let wrapper = format.get("json_schema").and_then(JsonValue::as_object);
            let wrapper = wrapper.ok_or("'response_format.json_schema' must be an object")?;
            if wrapper.get("strict").is_some_and(|strict| strict.as_bool().is_none() && !strict.is_null()) {
                return Err("'response_format.json_schema.strict' must be a boolean".to_string());
            }
            let schema = wrapper.get("schema").ok_or("'response_format.json_schema.schema' is missing")?;
            Ok(Some(schema.clone()))
        }
        _ => Err("'response_format.type' must be 'text', 'json_object' or 'json_schema'".to_string()),
    }
}

pub fn compile_output(
    tools: &[Tool],
    choice: &ToolChoice,
    parallel: bool,
    format: Option<&JsonValue>,
    relaxed: &mut Vec<String>,
) -> Parsed<Option<Arc<Grammar>>> {
    let mut builder = GrammarBuilder::default();
    let document = match format {
        Some(schema) => Some(
            compile_schema(&mut builder, schema, Leniency::Strict, relaxed)
                .map_err(|err| format!("response_format: {err}"))?,
        ),
        None => None,
    };
    let root = match (choice, document) {
        (ToolChoice::None, None) => return Ok(None),
        (ToolChoice::None, Some(document)) => document,
        (ToolChoice::Auto, document) => {
            let calls = calls(&mut builder, tools, parallel, relaxed)?;
            match document {
                Some(document) => builder.choice(vec![calls, document]),
                None => {
                    let nothing = builder.seq(Vec::new());
                    let maybe_calls = builder.choice(vec![nothing, calls]);
                    let text = builder.add(Node::Text);
                    builder.seq(vec![text, maybe_calls])
                }
            }
        }
        (ToolChoice::Required, _) => calls(&mut builder, tools, parallel, relaxed)?,
        (ToolChoice::Named(name), _) => {
            let named: Vec<Tool> = tools.iter().filter(|tool| tool.name == *name).cloned().collect();
            calls(&mut builder, &named, false, relaxed)?
        }
    };
    builder.finish(root).map(|grammar| Some(Arc::new(grammar)))
}

fn calls(builder: &mut GrammarBuilder, tools: &[Tool], parallel: bool, relaxed: &mut Vec<String>) -> Parsed<NodeId> {
    let mut options = Vec::with_capacity(tools.len());
    for tool in tools {
        let mut dropped = Vec::new();
        let arguments = arguments(builder, tool, &mut dropped)?;
        relaxed.extend(dropped.into_iter().map(|what| format!("{}: {what}", tool.name)));
        let open = builder.marker(TOOL_CALL_OPEN);
        let head = builder.bytes(&format!("\n{{\"name\": \"{}\", \"arguments\": ", tool.name));
        let end = builder.bytes("}\n");
        let close = builder.marker(TOOL_CALL_CLOSE);
        options.push(builder.seq(vec![open, head, arguments, end, close]));
    }
    let call = builder.choice(options);
    if !parallel {
        return Ok(call);
    }
    let more = builder.add(Node::Pending);
    let nothing = builder.seq(Vec::new());
    let gap = builder.bytes("\n");
    let next = builder.seq(vec![gap, call, more]);
    builder.fill(more, Node::Choice(vec![nothing, next]));
    Ok(builder.seq(vec![call, more]))
}

fn arguments(builder: &mut GrammarBuilder, tool: &Tool, relaxed: &mut Vec<String>) -> Parsed<NodeId> {
    let Some(parameters @ JsonValue::Object(schema)) = &tool.parameters else {
        return Ok(builder.bytes("{}"));
    };
    if is_only_annotations(schema) {
        return Ok(any_object(builder));
    }
    let refused = |reason: String| format!("tool '{}': {reason}", tool.name);
    if schema.get("type").is_some_and(|name| name.as_str() != Some("object")) {
        return Err(refused("'parameters' must describe an object".to_string()));
    }
    let leniency = if tool.strict { Leniency::Strict } else { Leniency::Relaxed };
    let node = compile_schema(builder, parameters, leniency, relaxed).map_err(|err| refused(err.to_string()))?;
    match (builder.is_always_object(node), leniency) {
        (true, _) => Ok(node),
        (false, Leniency::Strict) => Err(refused("'parameters' must describe only objects".to_string())),
        (false, Leniency::Relaxed) => {
            relaxed.push("a root that is not always an object at '#'".to_string());
            Ok(any_object(builder))
        }
    }
}
