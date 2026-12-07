"""Tool interface shared by every agent tool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..sandbox import Sandbox


class ToolError(Exception):
    """A failure the model should see and recover from (returned with is_error)."""


@dataclass
class ToolContext:
    sandbox: Sandbox
    command_timeout_s: int
    output_chars: int
    submitted: dict | None = None  # set by the submit tool
    state: dict = field(default_factory=dict)


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    run: Callable[[ToolContext, dict[str, Any]], str]
    requires_success: bool = False  # refused until define_success has recorded the acceptance criteria

    def spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def validate(self, args: Any) -> None:
        if not isinstance(args, dict):
            raise ToolError("tool input must be a JSON object")
        props = self.input_schema.get("properties", {})
        for key in self.input_schema.get("required", []):
            if key not in args:
                raise ToolError(f"missing required argument: {key}")
        for key, value in args.items():
            if key not in props:
                raise ToolError(f"unknown argument: {key}")
            expected = props[key].get("type")
            if expected == "string" and not isinstance(value, str):
                raise ToolError(f"argument {key} must be a string")
            if expected == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
                raise ToolError(f"argument {key} must be an integer")
            if expected == "array" and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
                raise ToolError(f"argument {key} must be an array of strings")


def schema(properties: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
