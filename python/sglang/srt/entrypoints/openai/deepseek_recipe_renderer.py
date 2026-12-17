"""DeepSeek-V4.1 text prompts, adapted from SGLang v0.5.23 (#45315).

Keep the checkpoint tokenizer and the existing output parsers. The serving
handler owns tool constraints and decides whether thinking is enabled.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from sglang.srt.entrypoints.openai.chat_encoding import dsv41_tool_payload

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest


def supports_recipe(request: ChatCompletionRequest) -> bool:
    # The checkpoint encoder still owns media, message-scoped tools, tasks
    # and continuation prefixes. Recipe 0.2.0 can drop message-scoped tools.
    return (
        not request.continue_final_message
        and request.task is None
        and all(
            not getattr(message, "tools", None)
            and (
                not isinstance(message.content, list)
                or all(part.type == "text" for part in message.content)
            )
            for message in request.messages
        )
    )


class DeepSeekV41Renderer:
    def __init__(self, tokenizer):
        try:
            import deepseek_recipe as recipe
        except ImportError as exc:
            raise ImportError(
                "DeepSeek-V4.1 text chat requires deepseek-recipe. "
                "Install the version in requirements_hcu.txt."
            ) from exc

        self.recipe = recipe
        self.backend = getattr(tokenizer, "backend_tokenizer", None)
        if self.backend is None:
            raise ValueError("DeepSeek-V4.1 Recipe requires a fast tokenizer.json")
        special = recipe.SpecialTokens(image="<｜deepseek_image｜>")
        self.options = recipe.ConversionOptions().with_special_tokens(special)
        self.encoding = (
            recipe.DeepseekV41Encoding()
            .with_special_tokens(special)
            .with_tokenizer(recipe.Tokenizer.from_str(self.backend.to_str()))
        )

    def encode(
        self,
        request: ChatCompletionRequest,
        *,
        thinking: bool,
        default_effort: str | int,
    ) -> list[int]:
        body = request.model_dump(
            include={"messages", "response_format"},
            mode="json",
            exclude_unset=True,
            by_alias=True,
        )
        body["model"] = "DeepSeek-V4.1-Flash"
        body["thinking"] = {"type": "enabled" if thinking else "disabled"}
        effort = request.reasoning_effort
        if effort in (None, "none"):
            effort = default_effort
        if isinstance(effort, float):
            effort = max(1, round(effort * 100))
        budget = effort if isinstance(effort, int) else None
        body["reasoning_effort"] = "high" if budget is not None else effort
        if (body.get("response_format") or {}).get("type") in (None, "structural_tag"):
            body.pop("response_format", None)

        messages = body["messages"]
        for message in messages:
            if message.get("content") is None:
                message["content"] = ""
            if message["role"] == "developer":
                message["role"] = "system"
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if "arguments" in function and not isinstance(
                    function["arguments"], str
                ):
                    function["arguments"] = json.dumps(
                        function["arguments"], ensure_ascii=False, separators=(",", ":")
                    )
        # Match _handle_last_assistant_message without mutating the request.
        if (
            messages
            and messages[-1]["role"] == "assistant"
            and isinstance(messages[-1]["content"], str)
        ):
            messages[-1] = {"role": "user", "content": messages[-1]["content"]}

        choice = request.tool_choice
        if request.tools and choice != "none":
            body["tools"] = [
                dsv41_tool_payload(tool)
                for tool in request.tools
                if isinstance(choice, str) or tool.function.name == choice.function.name
            ]
            # SGLang's grammar enforces required and named choices.
            body["tool_choice"] = "auto"

        try:
            converted = self.recipe.ChatCompletionRequest(body).convert(self.options)
        except self.recipe.ConversionError as exc:
            raise ValueError(str(exc)) from exc
        ids = self.encoding.encode(converted.conversation)
        if thinking and budget is not None:
            ids = self._replace_budget(ids, budget)
        return ids

    def _replace_budget(self, ids: list[int], budget: int) -> list[int]:
        # Recipe's high tier emits 75 in the first system header. Replace
        # only the first match, preserving identical strings in user content.
        def line(value):
            return self.backend.encode(
                f"Reasoning Effort: {value}", add_special_tokens=False
            ).ids

        high = line(75)
        for start in range(len(ids) - len(high) + 1):
            end = start + len(high)
            if ids[start:end] == high:
                return ids[:start] + line(budget) + ids[end:]
        raise ValueError("deepseek-recipe rendered no reasoning effort line")
