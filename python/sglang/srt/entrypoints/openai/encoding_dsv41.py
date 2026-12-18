# Adapted from the DeepSeek-V4.1 release reference implementation.
"""Encode DeepSeek-V4.1 chat messages.

Mid-conversation system messages trigger the assistant generation header.
"""

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple, Union

# ============================================================
# Special Tokens
# ============================================================

bos_token: str = "<｜begin▁of▁sentence｜>"
eos_token: str = "<｜end▁of▁sentence｜>"
thinking_start_token: str = "<think>"
thinking_end_token: str = "</think>"
dsml_token: str = "｜DSML｜"

USER_SP_TOKEN = "<｜User｜>"
ASSISTANT_SP_TOKEN = "<｜Assistant｜>"
SYSTEM_SP_TOKEN = "<｜System｜>"
LATEST_REMINDER_SP_TOKEN = "<｜latest_reminder｜>"

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

# Task special tokens for internal classification tasks
DS_TASK_SP_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
VALID_TASKS = set(DS_TASK_SP_TOKENS.keys())

# ============================================================
# Templates
# ============================================================

response_format_template: str = "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"

tool_calls_block_name: str = " calls"
tool_call_tag_name: str = " invoke"
tool_parameter_tag_name: str = " parameter"

tool_output_template: str = "<tool_result>{content}</tool_result>"

REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)

REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "low": 50,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}
DEFAULT_REASONING_EFFORT = "high"

TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""

# ============================================================
# Utility Functions
# ============================================================


def to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=True)


def tools_from_openai_format(tools):
    return [tool["function"] for tool in tools]


def tool_calls_from_openai_format(tool_calls):
    return [
        {
            "name": tool_call["function"]["name"],
            "arguments": tool_call["function"]["arguments"],
        }
        for tool_call in tool_calls
    ]


class FastPromptEncoder:
    """Standalone encoder. Never patch the shared HF tokenizer or its decoder."""

    def __init__(self, tokenizer, mode: str):
        try:
            from fastokens import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "DeepSeek V4.1 prompt encoding requires sglang[fastokens]"
            ) from exc
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError(
                "V4.1 fastokens requires a fast tokenizer with tokenizer.json"
            )
        if mode not in ("fastokens", "fastokens-segmented"):
            raise ValueError(f"Unsupported DeepSeek V4.1 prompt encoder {mode!r}")
        self.mode = mode
        self.segmented = mode == "fastokens-segmented"
        if self.segmented and not hasattr(Tokenizer, "encode_segments"):
            raise RuntimeError("V4.1 segmented encoding requires fastokens>=0.3.5")
        # The V4.1 template supplies its own BOS/EOS. Ignore transient HF
        # padding/truncation state inherited from earlier calls on this worker.
        config = json.loads(backend.to_str())
        config["padding"] = config["truncation"] = None
        self.encoder = Tokenizer.from_json_str(json.dumps(config, ensure_ascii=False))

    def encode(self, prompt, segments):
        if self.segmented:
            if segments is None:
                raise ValueError("Missing V4.1 prompt segments")
            return self.encoder.encode_segments(segments).ids
        return self.encoder.encode(prompt, add_special_tokens=False).ids


def _append_tool_calls(prompt: "_Prompt", calls):
    # Keep DSML delimiters trusted and arguments (including JSON keys) plain.
    def tag(prefix, name):
        prompt.text(prefix)
        prompt.control(dsml_token)
        prompt.text(name)

    tag("\n\n<", tool_calls_block_name + ">\n")
    for i, call in enumerate(calls):
        tag("\n<" if i else "<", tool_call_tag_name)
        prompt.text(f' name="{call.get("name")}">\n')
        _append_arguments(prompt, call)
        tag("\n</", tool_call_tag_name + ">")
    tag("\n</", tool_calls_block_name + ">")


def encode_arguments_to_dsml(tool_call: Dict[str, Any]) -> str:
    prompt = _Prompt()
    _append_arguments(prompt, tool_call)
    return prompt.finish()


def _append_arguments(prompt: "_Prompt", tool_call: Dict[str, Any]):
    raw = tool_call["arguments"]
    arguments = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(arguments, dict):
        raise ValueError(
            "Assistant tool call function.arguments must be a JSON object."
        )
    for i, (key, value) in enumerate(arguments.items()):
        prompt.text("\n<" if i else "<")
        prompt.control(dsml_token)
        is_str = "true" if isinstance(value, str) else "false"
        prompt.text(f'{tool_parameter_tag_name} name="{key}" string="{is_str}">')
        prompt.text(value if isinstance(value, str) else to_json(value))
        prompt.text("</")
        prompt.control(dsml_token)
        prompt.text(tool_parameter_tag_name + ">")


def _tool_instructions(template: str) -> str:
    return template.format(
        dsml_token=dsml_token,
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=thinking_start_token,
        thinking_end_token=thinking_end_token,
    )


_TOOLS_BEFORE, _TOOLS_AFTER = (
    _tool_instructions(part) for part in TOOLS_TEMPLATE.split("{tool_schemas}")
)


def render_tools(tools: List[Dict[str, Union[str, Dict[str, Any]]]]) -> str:
    return _TOOLS_BEFORE + "\n".join(to_json(tool) for tool in tools) + _TOOLS_AFTER


def render_reasoning_effort(
    index: int,
    thinking_mode: str,
    effort: Union[str, int, None],
) -> str:
    """Render the numeric reasoning effort prefix (thinking mode, index 0 only)."""
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    if not (
        (type(effort) is int and 1 <= effort <= 100)
        or effort in REASONING_EFFORT_MAPPINGS
    ):
        raise ValueError(
            f"Invalid reasoning effort for deepseek_v41: {effort!r}, should be "
            f"int within [1,100] or {list(REASONING_EFFORT_MAPPINGS)}"
        )
    if type(effort) is str:
        effort = REASONING_EFFORT_MAPPINGS[effort]
    if index == 0 and thinking_mode == "thinking":
        return REASONING_EFFORT_TEMPLATE.format(budget=effort)
    return ""


def find_last_user_index(messages: List[Dict[str, Any]]) -> int:
    """Mid-conversation system messages also count as user messages here;
    they trigger the assistant generation header.
    User messages containing only tool results do not start a new turn.
    """
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role in ["user", "developer"] or (role == "system" and idx > 0):
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                block.get("type") in ("text", "image", "image_url")
                for block in content_blocks
            ):
                continue
            last_user_index = idx
            break
    return last_user_index


def attach_task_to_last_user_message(messages: List[Dict[str, Any]], task: str) -> None:
    """Set `task` on the most recent user/developer message; raise if none exists."""
    idx = find_last_user_index(messages)
    if idx == -1:
        raise ValueError(
            "`task` requires at least one message with role='user' or 'developer'."
        )
    messages[idx]["task"] = task


# ============================================================
# Message Rendering
# ============================================================


# Only the renderer can grant control-token semantics. Keep adjacent plain
# fragments together so formatting boundaries do not change BPE merges.
_ASSISTANT_MARKERS = re.compile(
    r"<｜/?(?:ref|box|point|polygon)｜>|" + re.escape(IMAGE_PLACEHOLDER)
)
_TOOL_MARKERS = re.compile(r"｜DSML｜|</?think>")


class _Prompt:
    def __init__(self, segments=None):
        self.segments = segments
        self.parts = []
        self.plain_start = 0

    def text(self, value: str):
        self.parts.append(value)

    def _flush(self):
        if self.segments is not None and len(self.parts) > self.plain_start:
            text = "".join(self.parts[self.plain_start :])
            if text:
                self.segments.append((text, False))

    def control(self, token: str):
        if self.segments is not None:
            self._flush()
            self.segments.append((token, True))
        self.parts.append(token)
        self.plain_start = len(self.parts)

    def marked(self, text: str, markers):
        if self.segments is None:
            self.text(text)
            return
        start = 0
        for match in markers.finditer(text):
            self.text(text[start : match.start()])
            self.control(match.group())
            start = match.end()
        self.text(text[start:])

    def content(self, text: str):
        # Image placeholders are inserted only after validating input blocks.
        if self.segments is None or IMAGE_PLACEHOLDER not in text:
            self.text(text)
            return
        head, *rest = text.split(IMAGE_PLACEHOLDER)
        self.text(head)
        for part in rest:
            self.control(IMAGE_PLACEHOLDER)
            self.text(part)

    def tools(self, tools):
        self.text("\n\n")
        self.marked(_TOOLS_BEFORE, _TOOL_MARKERS)
        self.text("\n".join(to_json(tool) for tool in tools))
        self.marked(_TOOLS_AFTER, _TOOL_MARKERS)

    def finish(self):
        self._flush()
        return "".join(self.parts)


def render_message(
    index: int,
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: Union[str, int, None] = None,
) -> str:
    prompt = _Prompt()
    _append_message(
        prompt, index, messages, thinking_mode, drop_thinking, reasoning_effort
    )
    return prompt.finish()


def _append_message(
    prompt: _Prompt,
    index: int,
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool,
    reasoning_effort: Union[str, int, None],
) -> None:
    assert 0 <= index < len(messages)
    assert thinking_mode in [
        "chat",
        "thinking",
    ], f"Invalid thinking_mode `{thinking_mode}`"

    msg = messages[index]
    last_user_idx = find_last_user_index(messages)

    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content")
    wo_eos = msg.get("wo_eos", False)

    if tools:
        tools = tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    reasoning_effort_prompt = render_reasoning_effort(
        index, thinking_mode, reasoning_effort
    )
    # Index 0 also emits the system token for the effort prompt, even before a user.
    if index == 0 and (reasoning_effort_prompt or role == "system"):
        prompt.control(SYSTEM_SP_TOKEN)
    prompt.text(reasoning_effort_prompt)

    if role in ("system", "developer"):
        if role == "developer":
            assert content, f"Invalid message for role `{role}`: {msg}"
            prompt.control(USER_SP_TOKEN)
        elif index > 0:
            prompt.control(SYSTEM_SP_TOKEN)
        prompt.content(content or "")
        if tools:
            prompt.tools(tools)
        if response_format:
            prompt.text(
                "\n\n"
                + response_format_template.format(schema=to_json(response_format))
            )

    elif role == "user":
        prompt.control(USER_SP_TOKEN)

        # Handle content blocks (tool results mixed with text)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text", ""))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = "\n\n".join(text_parts)
                    parts.append(tool_output_template.format(content=tool_content))
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt.content("\n\n".join(parts))
        else:
            prompt.content(content or "")

    elif role == "latest_reminder":
        prompt.control(LATEST_REMINDER_SP_TOKEN)
        prompt.content(str(content))

    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
        )

    elif role == "assistant":
        prev_has_task = index > 0 and messages[index - 1].get("task") is not None
        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                prompt.marked(reasoning_content or "", _ASSISTANT_MARKERS)
                prompt.control(thinking_end_token)
        prompt.marked(content or "", _ASSISTANT_MARKERS)
        if tool_calls:
            _append_tool_calls(prompt, tool_calls)
        if not wo_eos:
            prompt.control(eos_token)
    else:
        raise NotImplementedError(f"Unknown role: {role}")

    # Append transition tokens based on what follows
    if index + 1 < len(messages) and messages[index + 1].get("role") not in [
        "assistant",
        "latest_reminder",
    ]:
        return

    task = messages[index].get("task")
    if task is not None:
        # Task special token for internal classification tasks
        assert task in VALID_TASKS, (
            f"Invalid task: '{task}'. Valid tasks are: {list(VALID_TASKS)}"
        )
        task_sp_token = DS_TASK_SP_TOKENS[task]

        if task != "action":
            # Non-action tasks: append task sp token directly after the message
            prompt.control(task_sp_token)
        else:
            # Action task: append Assistant + thinking token + action sp token
            prompt.control(ASSISTANT_SP_TOKEN)
            prompt.control(
                thinking_end_token
                if thinking_mode != "thinking"
                else thinking_start_token
            )
            prompt.control(task_sp_token)

    elif messages[index].get("role") in ["user", "developer"] or (
        messages[index].get("role") == "system" and index > 0
    ):
        # Normal generation: append Assistant + thinking token
        prompt.control(ASSISTANT_SP_TOKEN)
        if not drop_thinking and thinking_mode == "thinking":
            prompt.control(thinking_start_token)
        elif drop_thinking and thinking_mode == "thinking" and index >= last_user_idx:
            prompt.control(thinking_start_token)
        else:
            prompt.control(thinking_end_token)


# ============================================================
# Preprocessing
# ============================================================


def merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tool results are encoded within user messages;
    DeepSeek-V4.1 has no standalone tool role.
    """
    merged: List[Dict[str, Any]] = []

    for msg in messages:
        msg = copy.deepcopy(msg)
        role = msg.get("role")

        if role == "tool":
            # Convert tool message to a user message with tool_result block
            content = msg.get("content", "")
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content,
            }
            # Merge into previous message if it's already a user (merged tool)
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
            ):
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append(
                    {
                        "role": "user",
                        "content_blocks": [tool_block],
                    }
                )
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                content = msg.get("content", "")
                content_blocks = (
                    content
                    if isinstance(content, list)
                    else [{"type": "text", "text": content}]
                )
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                # Keeps structured content and every message-level field.
                new_msg = msg
                new_msg["content_blocks"] = content_blocks
                merged.append(new_msg)
        else:
            merged.append(msg)

    return merged


def sort_tool_results_by_call_order(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    last_tool_call_order: Dict[str, int] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx

        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [
                b for b in msg["content_blocks"] if b.get("type") == "tool_result"
            ]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks

    return messages


# ============================================================
# Vision Message Preprocessing
# ============================================================


def _is_image_block(block: Dict[str, Any]) -> bool:
    return isinstance(block, dict) and block.get("type") == "image_url"


def _extract_image(block: Dict[str, Any]) -> Dict[str, Any]:
    image_url = block.get("image_url")
    url = image_url if isinstance(image_url, str) else (image_url or {}).get("url", "")
    if not url:
        raise ValueError("Image block does not contain a valid source")
    return {"url": url}


def _process_image_blocks(
    blocks: List[Any], image_placeholder: str = IMAGE_PLACEHOLDER
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    new_blocks: List[Any] = []
    images: List[Dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if _is_image_block(block):
            new_blocks.append({"type": "text", "text": image_placeholder})
            images.append(_extract_image(block))
        elif block.get("type") == "tool_result" and isinstance(
            block.get("content"), list
        ):
            block = copy.copy(block)
            block["content"], nested_images = _process_image_blocks(
                block["content"], image_placeholder
            )
            new_blocks.append(block)
            images.extend(nested_images)
        elif block.get("type") == "text":
            text = block.get("text") or ""
            if IMAGE_PLACEHOLDER in text:
                raise ValueError(
                    f"Text block contains image placeholder '{IMAGE_PLACEHOLDER}': "
                    f"'{text[:100]}'. Images should be separate content blocks."
                )
            new_blocks.append(block)
        else:
            new_blocks.append(block)
    return new_blocks, images


def _validate_no_image_sp_tokens(msg: Dict[str, Any]) -> None:
    content = msg.get("content")
    if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
        raise ValueError(
            f"Message content contains image special token '{IMAGE_PLACEHOLDER}'. "
            "Images should be provided as image content blocks."
        )
    reasoning_content = msg.get("reasoning_content")
    if isinstance(reasoning_content, str) and IMAGE_PLACEHOLDER in reasoning_content:
        raise ValueError(
            f"reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'"
        )


def process_image_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    processed: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []
    for msg in messages:
        msg = copy.deepcopy(msg)
        _validate_no_image_sp_tokens(msg)

        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")

        if msg.get("content_blocks"):
            msg["content_blocks"], message_images = _process_image_blocks(
                msg["content_blocks"]
            )
            images.extend(message_images)
            if not isinstance(msg.get("content"), str):
                texts = [
                    block.get("text", "")
                    for block in msg["content_blocks"]
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                msg["content"] = "\n\n".join(texts)

        processed.append(msg)
    return processed, images


# ============================================================
# Main Encoding Function
# ============================================================


def _drop_thinking_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    last_user_idx = find_last_user_index(messages)
    result = []
    keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results"}

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            msg = copy.copy(msg)
            msg.pop("reasoning_content", None)
            result.append(msg)
        # developer and other roles before last_user_idx are dropped

    return result


def _encode_messages_text(
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    context: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: Union[str, int, None] = None,
    segments: Optional[List[Tuple[str, bool]]] = None,
) -> str:
    """Encode preprocessed (text-only) messages into the V4.1 prompt format."""
    context = context if context else []
    full_messages = context + messages

    prompt = _Prompt(segments)
    if add_default_bos_token and not context:
        prompt.control(bos_token)

    # Resolve drop_thinking: if any message has tools defined, don't drop thinking
    effective_drop_thinking = drop_thinking
    if any(m.get("tools") for m in full_messages):
        effective_drop_thinking = False

    if thinking_mode == "thinking" and effective_drop_thinking:
        full_messages = _drop_thinking_messages(full_messages)
        num_to_render = len(full_messages) - len(_drop_thinking_messages(context))
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(messages)
        context_len = len(context)

    for idx in range(num_to_render):
        _append_message(
            prompt,
            idx + context_len,
            full_messages,
            thinking_mode=thinking_mode,
            drop_thinking=effective_drop_thinking,
            reasoning_effort=reasoning_effort,
        )

    return prompt.finish()


def encode_messages(
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    context: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: Union[str, int, None] = None,
    return_multi_modal_data: bool = False,
    *,
    segments: Optional[List[Tuple[str, bool]]] = None,
) -> Any:
    """Encode a list of messages into the DeepSeek-V4.1 prompt format.

    Returns the prompt string, or ``(prompt, {"images": [...]})`` when
    ``return_multi_modal_data`` is set; the image records are in prompt order.
    When provided, segments receives (text, allow_special) in template order.
    """
    if segments:
        raise ValueError("Expected an empty V4.1 segment buffer")
    # Validate before merging can discard message-level textual fields.
    for msg in (context or []) + messages:
        _validate_no_image_sp_tokens(msg)

    # Collect images only after tool results are in their final prompt order.
    context = merge_tool_messages(context or [])
    messages = merge_tool_messages(messages)
    messages = sort_tool_results_by_call_order(context + messages)[len(context) :]
    processed_context, _ = process_image_messages(context) if context else ([], [])
    processed_messages, images = process_image_messages(messages)
    prompt = _encode_messages_text(
        processed_messages,
        thinking_mode=thinking_mode,
        context=processed_context if processed_context else None,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
        reasoning_effort=reasoning_effort,
        segments=segments,
    )
    if segments is not None and segments.count((IMAGE_PLACEHOLDER, True)) != len(
        images
    ):
        raise ValueError(
            "DeepSeek V4.1 image placeholders do not match the image inputs"
        )
    if return_multi_modal_data:
        return prompt, {"images": images}
    return prompt
