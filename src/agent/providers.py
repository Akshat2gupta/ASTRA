"""Pick the model provider: Anthropic (Claude) or OpenAI."""

from __future__ import annotations

import os
from dataclasses import replace

from .config import CLAUDE_DEFAULT_MODEL, Settings

PROVIDERS = ("anthropic", "openai")


def resolve_provider(requested: str | None) -> str:
    """An explicit choice wins. Otherwise use whichever API key is set (Claude if both are)."""
    if requested:
        if requested not in PROVIDERS:
            raise ValueError(f"unknown provider {requested!r}; choose one of {', '.join(PROVIDERS)}")
        return requested
    if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "anthropic"


def make_llm(settings: Settings):
    if settings.provider == "openai":
        from .llm_openai import DEFAULT_MODEL, OpenAILLM

        if settings.model == CLAUDE_DEFAULT_MODEL:
            settings.model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
        return OpenAILLM(settings)
    from .llm import ClaudeLLM

    return ClaudeLLM(settings)


def make_review_llm(settings: Settings, llm):
    """The reviewer's client: a separate one when a review model or effort is configured, else `llm`."""
    if not settings.review_model and not settings.review_effort:
        return llm
    return make_llm(replace(settings, model=settings.review_model or settings.model,
                            effort=settings.review_effort or settings.effort))
