//! Compact tool metadata carried in Prepared Chat reply plans.
//!
//! Decode-side tool parsers only need each tool's name and, for XML parsers
//! that coerce typed arguments, the declared types of non-string parameters (a
//! missing type defaults to `string`). Keeping full descriptions and schemas in
//! every plan pushes metadata over transport limits for requests with hundreds
//! of tools.

use serde_json::{Map, Value, json};

use crate::py::py_strip;

/// Reduce an OpenAI-shaped tool list to the minimal wire-compatible shape read
/// by the configured `sglang-processor` tool parser.
pub fn compact_tool_definitions_for_parser(parser: &str, tools: &[Value]) -> Vec<Value> {
    match parser {
        // `KimiK3Detector` does not consult the request's tool list.
        "kimi_k3" => Vec::new(),
        // `DsmlDetector` only checks declared function names.
        "deepseekv4" | "deepseekv41" => tools
            .iter()
            .map(|tool| {
                let function = tool.get("function").unwrap_or(tool);
                let name = function.get("name").cloned().unwrap_or(Value::Null);
                let mut function_out = Map::new();
                function_out.insert("name".into(), name);
                let mut out = Map::new();
                out.insert(
                    "type".into(),
                    tool.get("type").cloned().unwrap_or_else(|| json!("function")),
                );
                out.insert("function".into(), Value::Object(function_out));
                Value::Object(out)
            })
            .collect(),
        _ => compact_tool_definitions(tools),
    }
}

/// Reduce an OpenAI-shaped tool list to tool names and non-string parameter
/// types, preserving the original JSON field shape.
pub fn compact_tool_definitions(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            let name = function.get("name").cloned().unwrap_or(Value::Null);
            let mut function_out = Map::new();
            function_out.insert("name".into(), name);
            if let Some(parameters) = function
                .get("parameters")
                .and_then(compact_tool_parameters)
            {
                function_out.insert("parameters".into(), parameters);
            }
            let mut out = Map::new();
            out.insert(
                "type".into(),
                tool.get("type").cloned().unwrap_or_else(|| json!("function")),
            );
            out.insert("function".into(), Value::Object(function_out));
            Value::Object(out)
        })
        .collect()
}

/// Reduce one tool parameter schema to the non-string property types that
/// output parsing uses for argument coercion. Returns `None` when every
/// declared property defaults to string.
pub fn compact_tool_parameters(parameters: &Value) -> Option<Value> {
    let mut properties = Map::new();
    for (name, schema) in extract_property_schemas(parameters) {
        if let Some(kind) = infer_type(&schema) {
            let normalized = py_strip(&kind).to_ascii_lowercase();
            if !normalized.is_empty() && !is_string_like(&normalized) {
                properties.insert(name, json!({"type": normalized}));
            }
        }
    }
    (!properties.is_empty()).then(|| json!({"type": "object", "properties": properties}))
}

/// Strip prose/documentation keywords recursively while retaining structural
/// JSON Schema fields needed by nested XML parsers (e.g., MiniMax).
pub fn strip_schema_prose(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "description"
                        | "title"
                        | "examples"
                        | "default"
                        | "$comment"
                        | "$schema"
                        | "$id"
                        | "readOnly"
                        | "writeOnly"
                        | "deprecated"
                ) {
                    continue;
                }
                let cleaned = match k.as_str() {
                    "properties" | "$defs" | "definitions" => match v {
                        Value::Object(entries) => Value::Object(
                            entries
                                .iter()
                                .map(|(name, sub)| (name.clone(), strip_schema_prose(sub)))
                                .collect(),
                        ),
                        other => other.clone(),
                    },
                    "anyOf" | "oneOf" | "allOf" | "prefixItems" => match v {
                        Value::Array(items) => {
                            Value::Array(items.iter().map(strip_schema_prose).collect())
                        }
                        other => other.clone(),
                    },
                    "items" | "additionalProperties" => strip_schema_prose(v),
                    _ => v.clone(),
                };
                out.insert(k.clone(), cleaned);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(strip_schema_prose).collect()),
        other => other.clone(),
    }
}

fn extract_property_schemas(parameters: &Value) -> Map<String, Value> {
    let Some(params) = parameters.as_object() else {
        return Map::new();
    };
    let properties = schema_properties(params);
    if !properties.is_empty() || params.contains_key("properties") {
        return properties;
    }
    // Mirror `qwen3_coder::arguments_config`: flat parameter maps without a
    // `properties` wrapper treat top-level object entries as parameter schemas.
    params
        .iter()
        .filter(|(_, value)| value.is_object())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// `get_schema_properties`: top-level `properties`, descending into
/// `anyOf`/`oneOf`/`allOf` branches when the top level declares none.
fn schema_properties(schema: &Map<String, Value>) -> Map<String, Value> {
    if let Some(Value::Object(properties)) = schema.get("properties") {
        return properties.clone();
    }
    let mut merged = Map::new();
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(branches)) = schema.get(keyword) {
            for branch in branches.iter().filter_map(Value::as_object) {
                for (name, schema) in schema_properties(branch) {
                    merged.entry(name).or_insert(schema);
                }
            }
        }
    }
    merged
}

fn is_string_like(kind: &str) -> bool {
    matches!(
        kind,
        "string" | "str" | "text" | "varchar" | "char" | "enum"
    )
}

/// `infer_type_from_json_schema`, matching `qwen3_coder`'s type inference.
fn infer_type(schema: &Value) -> Option<String> {
    let schema = schema.as_object()?;
    match schema.get("type") {
        Some(Value::String(kind)) => return Some(kind.clone()),
        Some(Value::Array(kinds)) if !kinds.is_empty() => {
            return Some(
                kinds
                    .iter()
                    .find(|k| *k != "null")
                    .map_or_else(|| "string".into(), |k| match k {
                        Value::String(kind) => kind.clone(),
                        other => other.to_string(),
                    }),
            );
        }
        _ => {}
    }
    if schema.contains_key("anyOf") || schema.contains_key("oneOf") {
        let branches = match schema.get("anyOf") {
            Some(any_of) if truthy(any_of) => Some(any_of),
            _ => schema.get("oneOf"),
        };
        let types: Vec<String> = branches
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(infer_type)
            .collect();
        if let Some(first) = types.first() {
            let mut distinct = types.clone();
            distinct.sort();
            distinct.dedup();
            let has = |kind: &str| types.iter().any(|t| t == kind);
            return Some(match distinct.len() {
                1 => first.clone(),
                2 if has("null") => distinct
                    .into_iter()
                    .find(|t| t != "null")
                    .expect("two types"),
                _ if has("string") => "string".into(),
                _ => first.clone(),
            });
        }
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        let mut kinds: Vec<&str> = values
            .iter()
            .map(|value| match value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(n) if n.is_f64() => "number",
                Value::Number(_) => "integer",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            })
            .collect();
        kinds.sort_unstable();
        kinds.dedup();
        return Some(match kinds[..] {
            [kind] => kind.into(),
            _ => "string".into(),
        });
    }
    if let Some(Value::Array(branches)) = schema.get("allOf") {
        let inferred = branches
            .iter()
            .filter_map(infer_type)
            .find(|t| t != "string");
        return Some(inferred.unwrap_or_else(|| "string".into()));
    }
    if schema.contains_key("properties") {
        return Some("object".into());
    }
    schema.contains_key("items").then(|| "array".into())
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_call::tool_detector;

    #[test]
    fn keeps_only_names_and_non_string_parameter_types() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "x".repeat(4096),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "x".repeat(4096)},
                            "limit": {"type": "integer", "description": "x".repeat(4096)},
                            "strict": {"type": "boolean"},
                            "options": {"type": "object", "properties": {"a": {"type": "string"}}},
                            "tags": {"anyOf": [{"type": "array"}, {"type": "null"}]}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "only string parameters",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "msg": {"type": "string"}
                        }
                    }
                }
            }),
        ];
        let compacted = compact_tool_definitions(&tools);
        assert_eq!(
            compacted,
            vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "limit": {"type": "integer"},
                                "strict": {"type": "boolean"},
                                "options": {"type": "object"},
                                "tags": {"type": "array"}
                            }
                        }
                    }
                }),
                json!({
                    "type": "function",
                    "function": {
                        "name": "ping"
                    }
                })
            ]
        );
        assert!(serde_json::to_vec(&compacted).unwrap().len() < 512);
    }

    #[test]
    fn deepseekv41_and_qwen3_coder_decode_parity_with_compacted_tools() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "long prose ".repeat(200),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "q".repeat(500)},
                        "limit": {"type": "integer", "description": "l".repeat(500)},
                        "ratio": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        "enabled": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}}
                    }
                }
            }
        })];

        let ds_compact = compact_tool_definitions_for_parser("deepseekv41", &tools);
        assert_eq!(
            ds_compact,
            vec![json!({"type": "function", "function": {"name": "lookup"}})]
        );
        let ds_text = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">abc</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">10</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        assert_eq!(
            tool_detector("deepseekv41", &ds_compact)
                .unwrap()
                .parse_non_stream(ds_text),
            tool_detector("deepseekv41", &tools)
                .unwrap()
                .parse_non_stream(ds_text)
        );

        assert!(compact_tool_definitions_for_parser("kimi_k3", &tools).is_empty());

        let qwen_compact = compact_tool_definitions_for_parser("qwen3_coder", &tools);
        let qwen_text = "<tool_call><function=lookup><parameter=query>42</parameter><parameter=limit>7</parameter><parameter=ratio>1.5</parameter><parameter=enabled>true</parameter><parameter=tags>[\"a\",\"b\"]</parameter></function></tool_call>";
        assert_eq!(
            tool_detector("qwen3_coder", &qwen_compact)
                .unwrap()
                .parse_non_stream(qwen_text),
            tool_detector("qwen3_coder", &tools)
                .unwrap()
                .parse_non_stream(qwen_text)
        );
    }
}
