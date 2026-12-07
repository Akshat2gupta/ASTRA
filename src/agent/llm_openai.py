"""OpenAI provider (Chat Completions + function calling).

The agent loop keeps its history in Anthropic's message shape (content blocks
of type text / tool_use / tool_result). This adapter translates that history
into OpenAI chat messages on every call, and translates replies back into the
same block shape, so the loop, tools and checks work unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .llm import Usage

DEFAULT_MODEL = "gpt-5"

_STOP = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens",
         "content_filter": "refusal", "function_call": "tool_use"}
# OpenAI's reasoning_effort accepts minimal | low | medium | high.
_EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: Any
    type: str = "tool_use"


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class Response:
    content: list
    stop_reason: str
    usage: TokenUsage = field(default_factory=TokenUsage)


def _get(block: Any, key: str, default=None):
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


def to_openai_messages(system: str, messages: list) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text = "".join(_get(b, "text", "") for b in content if _get(b, "type") == "text")
            calls = [
                {"id": _get(b, "id"), "type": "function",
                 "function": {"name": _get(b, "name"), "arguments": json.dumps(_get(b, "input"))}}
                for b in content if _get(b, "type") == "tool_use"
            ]
            entry: dict = {"role": "assistant", "content": text or None}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        # A user turn: tool results become "tool" messages; any text stays a user message.
        texts = []
        for b in content:
            if _get(b, "type") == "tool_result":
                out.append({"role": "tool", "tool_call_id": _get(b, "tool_use_id"), "content": str(_get(b, "content"))})
            elif _get(b, "type") == "text":
                texts.append(_get(b, "text"))
        if texts:
            out.append({"role": "user", "content": "\n\n".join(texts)})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def from_openai(completion) -> Response:
    choice = completion.choices[0]
    msg = choice.message
    blocks: list = []
    if msg.content:
        blocks.append(TextBlock(msg.content))
    for call in msg.tool_calls or []:
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            # Surfaces to the model as a validation error it can correct.
            args = {"_invalid_json": (call.function.arguments or "")[:200]}
        blocks.append(ToolUseBlock(call.id, call.function.name, args))
    stop = "refusal" if getattr(msg, "refusal", None) else _STOP.get(choice.finish_reason, "end_turn")
    if stop == "end_turn" and any(b.type == "tool_use" for b in blocks):
        stop = "tool_use"
    u = completion.usage
    usage = TokenUsage()
    if u is not None:
        details = getattr(u, "prompt_tokens_details", None)
        usage = TokenUsage(input_tokens=u.prompt_tokens or 0, output_tokens=u.completion_tokens or 0,
                           cache_read_input_tokens=(getattr(details, "cached_tokens", 0) or 0) if details else 0)
    return Response(blocks, stop, usage)


class OpenAILLM:
    input_includes_cache = True  # prompt_tokens already counts cached tokens (unlike Anthropic's input_tokens)

    def __init__(self, settings: Settings, client=None):
        import openai  # optional dependency

        self.settings = settings
        self.client = client or openai.OpenAI()
        self.usage = Usage()

    def _reasoning(self) -> dict:
        m = self.settings.model
        # reasoning_effort is only accepted by reasoning models (gpt-5 family, o-series).
        if m.startswith(("gpt-5", "o1", "o3", "o4")):
            return {"reasoning_effort": _EFFORT.get(self.settings.effort, "medium")}
        return {}

    def step(self, system: str, tools: list[dict], messages: list) -> Response:
        completion = self.client.chat.completions.create(
            model=self.settings.model,
            messages=to_openai_messages(system, messages),
            tools=to_openai_tools(tools),
            max_completion_tokens=self.settings.max_tokens_per_turn,
            **self._reasoning(),
        )
        response = from_openai(completion)
        self.usage.add(response.usage)
        return response

    def structured(self, system: str, prompt: str, schema: dict) -> dict:
        completion = self.client.chat.completions.create(
            model=self.settings.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "result", "schema": schema, "strict": True}},
            max_completion_tokens=32_000,
            **self._reasoning(),
        )
        self.usage.add(from_openai(completion).usage)
        msg = completion.choices[0].message
        if getattr(msg, "refusal", None):
            raise RuntimeError(f"the model declined the request: {msg.refusal}")
        return json.loads(msg.content)
