"""Thin wrapper over the Claude Messages API that tracks token usage."""

from __future__ import annotations

import json
from dataclasses import dataclass

import anthropic

from .config import Settings

FALLBACK_BETA = "server-side-fallback-2026-06-01"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, u) -> None:
        self.input_tokens += u.input_tokens or 0
        self.output_tokens += u.output_tokens or 0
        self.cache_read_input_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
        self.cache_creation_input_tokens += getattr(u, "cache_creation_input_tokens", 0) or 0


class ClaudeLLM:
    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None):
        self.settings = settings
        self.client = client or anthropic.Anthropic()
        self.usage = Usage()

    def step(self, system: str, tools: list[dict], messages: list):
        s = self.settings
        # Streaming avoids HTTP timeouts on long turns; we only need the final message.
        with self.client.beta.messages.stream(
            model=s.model,
            max_tokens=s.max_tokens_per_turn,
            system=system,
            tools=tools,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": s.effort},
            # Caches the growing conversation prefix, so each turn pays only for new content.
            cache_control={"type": "ephemeral"},
            betas=[FALLBACK_BETA],
            fallbacks=[{"model": s.fallback_model}],
        ) as stream:
            response = stream.get_final_message()
        self.usage.add(response.usage)
        return response

    def structured(self, system: str, prompt: str, schema: dict) -> dict:
        """One tool-free call whose reply is JSON matching `schema`."""
        s = self.settings
        with self.client.beta.messages.stream(
            model=s.model,
            max_tokens=32_000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive"},
            output_config={"effort": s.effort, "format": {"type": "json_schema", "schema": schema}},
            betas=[FALLBACK_BETA],
            fallbacks=[{"model": s.fallback_model}],
        ) as stream:
            response = stream.get_final_message()
        self.usage.add(response.usage)
        if response.stop_reason == "refusal":
            raise RuntimeError("the model declined the request")
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text)
