"""Run-wide settings and budgets."""

from dataclasses import dataclass


@dataclass
class Budget:
    max_steps: int = 60
    max_output_tokens_total: int = 400_000
    command_timeout_s: int = 120
    wall_clock_s: int = 45 * 60
    # Prompt size. Old tool outputs are elided above compact_at; above max_context the run stops
    # (input plus max_tokens_per_turn must fit the model's context window).
    compact_at_tokens: int = 100_000
    max_context_tokens: int = 136_000


CLAUDE_DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class Settings:
    provider: str = "anthropic"  # anthropic | openai
    model: str = CLAUDE_DEFAULT_MODEL  # replaced by the provider's default when provider is openai
    fallback_model: str = "claude-opus-4-8"
    effort: str = "high"
    max_tokens_per_turn: int = 64_000
    tool_output_chars: int = 10_000
    docker_image: str = "python:3.12"  # full image: includes git, build tools
    # The reviewer can be a different model (same provider) or effort, for a more independent second opinion.
    review_model: str | None = None
    review_effort: str | None = None
    budget: Budget = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.budget is None:
            self.budget = Budget()
