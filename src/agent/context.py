"""Keeping tool output small enough for the model's context.

Two levels. Every tool output is truncated to a fixed size as it is produced.
And when the conversation itself grows past a threshold, `compact` replaces old
tool outputs with short stubs, keeping the most recent turns and every error
result (verification feedback, failed commands) in full. Compaction rewrites
history, which invalidates the prompt cache once, so it happens only when
needed; the trajectory log on disk always keeps the full outputs.
"""

from __future__ import annotations

import json

KEEP_RECENT_TURNS = 6  # tool-result messages that are never elided
ELIDE_MIN_CHARS = 400


def truncate(text: str, limit: int) -> str:
    """Keep the head and tail of long output; errors usually live at the end."""
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n[... {omitted} chars truncated ...]\n\n{text[-tail:]}"


def _get(block, key, default=None):
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


def estimate_tokens(*parts) -> int:
    """Rough size of a request (about 4 characters per token), for when the API doesn't report it."""
    return sum(len(json.dumps(p, default=lambda o: getattr(o, "__dict__", str(o)))) for p in parts) // 4


def compact(messages: list, keep_recent: int = KEEP_RECENT_TURNS) -> tuple[int, int]:
    """Elide old, successful tool outputs in place. Returns (outputs elided, characters removed)."""
    calls = {}  # tool_use_id -> short description of the call
    for m in messages:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            for b in m["content"]:
                if _get(b, "type") == "tool_use":
                    args = _get(b, "input") or {}
                    arg = args.get("command") or args.get("path") or args.get("pattern") or ""
                    calls[_get(b, "id")] = f"{_get(b, 'name')} {str(arg)[:80]}".strip()
    result_msgs = [m for m in messages if m["role"] == "user" and isinstance(m["content"], list)]
    elided = removed = 0
    for m in result_msgs[:-keep_recent] if keep_recent else result_msgs:
        for b in m["content"]:
            content = b.get("content") if b.get("type") == "tool_result" else None
            if not isinstance(content, str) or b.get("is_error") or len(content) < ELIDE_MIN_CHARS \
                    or content.startswith("[elided"):
                continue
            stub = (f"[elided to keep the context bounded: {len(content)} chars of output from "
                    f"`{calls.get(b.get('tool_use_id'), 'a tool')}`. Re-run it or re-read the file if you need it.]")
            b["content"] = stub
            elided += 1
            removed += len(content) - len(stub)
    return elided, removed


def state_note(state: dict, changed_files: list[str] | None) -> str:
    """What the agent must not lose when old outputs are elided."""
    success = state.get("success") or {}
    lines = ["<context_note>",
             "Older tool outputs were elided to keep the context bounded. What still holds:"]
    for key, title in (("acceptance_criteria", "Acceptance criteria"), ("assumptions", "Assumptions")):
        lines += [f"{title}:", *[f"- {c}" for c in success.get(key, [])]] if success.get(key) else []
    if changed_files is not None:
        lines.append("Files changed so far: " + (", ".join(changed_files) or "(none)"))
    if state.get("last_feedback"):
        lines += ["Last feedback on your submission:", truncate(state["last_feedback"], 1500)]
    lines += ["Re-read files before editing them: earlier views may be stale or elided.", "</context_note>"]
    return "\n".join(lines)
