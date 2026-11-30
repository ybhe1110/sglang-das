"""Generate V4.1 tool constraints from Python and its installed XGrammar.

Run in the target SGLang Python environment:
    python tests/scripts/generate_tool_constraint_parity.py > fixture.json
"""

import importlib.metadata
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "python"))
os.environ["SGLANG_TOOL_STRICT_LEVEL"] = "0"

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.function_call_parser import FunctionCallParser


def case(name, definitions, choice, parallel):
    tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {k: v for k, v in d.items() if v is not None},
            }
        )
        for d in definitions
    ]
    parsed_choice = (
        ToolChoice.model_validate(choice) if isinstance(choice, dict) else choice
    )
    parser = FunctionCallParser(tools, "deepseekv41")
    try:
        constraint = parser.get_structure_constraint(
            parsed_choice,
            parallel_tool_calls=parallel is not False,
            thinking_mode=False,
        )
    except NotImplementedError:
        constraint = None
    return {
        "name": name,
        "choice": choice,
        "tools": definitions,
        "parallel": parallel,
        "expected": constraint[1].model_dump() if constraint else None,
    }


named = {"type": "function", "function": {"name": "get_weather"}}
cases = []
for strict in [None, False, True]:
    for parallel in [None, False, True]:
        for choice in ["auto", "required", named]:
            definitions = [
                {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                    "strict": strict,
                }
                for name in ["get_weather", "get_time"]
            ]
            cases.append(
                case(f"{choice}-{strict}-{parallel}", definitions, choice, parallel)
            )
for parameters in [None, {}]:
    definitions = [{"name": "get_weather", "parameters": parameters, "strict": None}]
    cases.append(case(f"parameters-{parameters}", definitions, named, True))
print(
    json.dumps(
        {
            "reference": "Python FunctionCallParser(deepseekv41).get_structure_constraint; "
            "reasoning=False; SGLANG_TOOL_STRICT_LEVEL=0",
            "xgrammar_version": importlib.metadata.version("xgrammar"),
            "cases": cases,
        },
        ensure_ascii=False,
        indent=2,
    )
)
