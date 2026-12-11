//! Python FunctionCallParser's DeepSeek-V4.1 native constraint, using the
//! XGrammar `deepseek_v4_1` format. Reasoning is handled by the engine's
//! ReasonerGrammarBackend; this constraint describes only the final response.

use dynamo_parsers::{ToolChoice, ToolDefinition};
use serde_json::{Value, json};

use super::ToolConstraint;

pub(super) fn constraint(
    choice: &ToolChoice,
    tools: &[ToolDefinition],
    parallel: Option<bool>,
) -> Option<ToolConstraint> {
    // Python leaves ordinary auto requests unconstrained unless a tool is strict.
    if *choice == ToolChoice::None
        || (*choice == ToolChoice::Auto && !tools.iter().any(|t| t.strict == Some(true)))
    {
        return None;
    }
    let single = parallel == Some(false);
    let invoke = |tool: &ToolDefinition| {
        // Python's Function defaults strict to false before calling XGrammar;
        // _get_function_parameters constrains arguments only for strict tools.
        let schema = if tool.strict != Some(true) {
            Value::Bool(true)
        } else {
            tool.parameters
                .as_ref()
                .filter(|schema| !schema.as_object().is_some_and(|object| object.is_empty()))
                .cloned()
                .unwrap_or(Value::Bool(true))
        };
        json!({
            "type": "tag", "begin": format!("<｜DSML｜ invoke name=\"{}\">\n", tool.name),
            "content": {"type": "json_schema", "json_schema": schema,
                "style": "deepseek_v4_1_xml", "any_order": false,
                "max_whitespace_cnt": null, "excludes": []},
            "end": "</｜DSML｜ invoke>\n",
        })
    };
    let calls = || {
        json!({
            "type": "tags_with_separator", "tags": tools.iter().map(invoke).collect::<Vec<_>>(),
            "separator": "", "at_least_one": true, "stop_after_first": single,
        })
    };
    let format = match choice {
        ToolChoice::Auto => json!({
            "type": "triggered_tags", "triggers": ["<｜DSML｜ calls>"],
            "tags": [{"type": "tag", "begin": "<｜DSML｜ calls>\n",
                "content": calls(), "end": "</｜DSML｜ calls>"}],
            "at_least_one": false, "stop_after_first": single,
            "excludes": ["<think>", "</think>"],
        }),
        ToolChoice::Required | ToolChoice::Named(_) => {
            let content = match choice {
                // tool_constraint has already validated the selected name.
                ToolChoice::Named(name) => invoke(tools.iter().find(|t| t.name == *name)?),
                _ => calls(),
            };
            json!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "\n\n<｜DSML｜ calls>\n"},
                content, {"type": "const_string", "value": "</｜DSML｜ calls>"},
            ]})
        }
        ToolChoice::None => return None,
    };
    Some(ToolConstraint::StructuralTag(
        json!({"type": "structural_tag", "format": format}).to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::tool_constraint;

    /// Expected grammars come from Python/XGrammar, not the Rust builder.
    #[test]
    fn constraints_match_python_v41_fixtures() {
        let cases: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/tool_constraint_parity/deepseekv41.json"
        ))
        .unwrap();
        for case in cases["cases"].as_array().unwrap() {
            let choice = match case["choice"].as_str() {
                Some("auto") => ToolChoice::Auto,
                Some("none") => ToolChoice::None,
                Some("required") => ToolChoice::Required,
                _ => ToolChoice::Named(case["choice"]["function"]["name"].as_str().unwrap().into()),
            };
            let tools: Vec<_> = case["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|tool| ToolDefinition {
                    name: tool["name"].as_str().unwrap().into(),
                    parameters: (!tool["parameters"].is_null()).then(|| tool["parameters"].clone()),
                    strict: tool["strict"].as_bool(),
                })
                .collect();
            let actual = tool_constraint(
                Some("deepseekv41"),
                &choice,
                &tools,
                case["parallel"].as_bool(),
            )
            .unwrap();
            let actual = match actual {
                Some(ToolConstraint::StructuralTag(s)) => {
                    serde_json::from_str::<Value>(&s).unwrap()
                }
                None => Value::Null,
                other => panic!("unexpected constraint {other:?}"),
            };
            assert_eq!(actual, case["expected"], "{}", case["name"]);
        }
        assert!(tool_constraint(Some("deepseekv41"), &ToolChoice::Required, &[], None).is_err());
        assert!(
            tool_constraint(
                Some("deepseekv41"),
                &ToolChoice::Named("missing".into()),
                &[],
                None
            )
            .is_err()
        );
    }
}
