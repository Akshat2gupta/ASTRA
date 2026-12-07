"""The core agent loop: ask the model, run the tools it calls, repeat until submit.

History is append-only: earlier turns are never edited, which keeps the prompt
cache valid and keeps thinking blocks valid when they are replayed. The one
exception is compaction (see context.py): when the prompt grows past
`compact_at_tokens`, old tool outputs are replaced by stubs, once, and a note
restates what must not be lost. Assistant turns are never edited.

Every way the loop ends is explicit. A run that was interrupted, crashed, or ran
out of context ends with that status (logged to the trajectory) and never as
"submitted".
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .config import Settings
from .context import compact, estimate_tokens, state_note
from .prompts import NUDGE, SYSTEM_PROMPT, task_message
from .sandbox import Sandbox
from .tools import DEFAULT_TOOLS, Tool, ToolContext, ToolError
from .trajectory import Trajectory

# How providers word "the prompt is too long" when they reject a request.
_CONTEXT_ERRORS = ("prompt is too long", "context_length_exceeded", "maximum context length", "context window")


@dataclass
class AgentResult:
    # submitted | needs_clarification | step_limit | token_limit | time_limit | context_limit
    # | refusal | no_progress | error   (interrupted runs raise KeyboardInterrupt after logging)
    status: str
    steps: int
    submission: dict | None
    output_tokens: int
    clarification: str | None = None  # the question, when status is needs_clarification
    error: str | None = None  # what went wrong, when status is error or context_limit


def _execute(tool: Tool | None, name: str, args, ctx: ToolContext) -> tuple[str, bool]:
    if tool is None:
        return f"Unknown tool: {name}", True
    if tool.requires_success and "success" not in ctx.state:
        return ("Error: call define_success first. Establish the acceptance criteria from the issue before "
                "changing files or submitting."), True
    try:
        tool.validate(args)
        return tool.run(ctx, args), False
    except (ToolError, ValueError, OSError) as e:
        return f"Error: {e}", True


def _prompt_tokens(llm, response, *request) -> int:
    """Size of the request just sent, as the API reported it, or estimated."""
    u = response.usage
    reported = getattr(u, "input_tokens", 0) or 0
    if not getattr(llm, "input_includes_cache", False):  # Anthropic reports cached tokens separately
        reported += (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
    return reported or estimate_tokens(*request)


def run_agent(
    task: str,
    sandbox: Sandbox,
    llm,
    settings: Settings,
    trajectory: Trajectory | None = None,
    tools: list[Tool] | None = None,
    on_event: Callable[[str, dict], None] | None = None,
    check: Callable[[dict], str | None] | None = None,
    max_check_failures: int = 2,
    environment: str | None = None,
    changed_files: Callable[[], list[str]] | None = None,
) -> AgentResult:
    """Run until submit (and `check` accepts it) or a budget runs out.

    `check(submission)` returns None to accept or feedback text to reject. A
    rejection is sent back as the submit call's error result, so history stays
    append-only. After `max_check_failures` rejections, the next submission is
    accepted as is and the caller decides what to do with it. `changed_files`
    lists the files changed so far, for the note written when context is compacted.
    """
    tools = tools or DEFAULT_TOOLS
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    budget = settings.budget
    traj = trajectory or Trajectory(None)
    emit = on_event or (lambda kind, data: None)
    ctx = ToolContext(sandbox, budget.command_timeout_s, settings.tool_output_chars)

    messages: list = [{"role": "user", "content": task_message(task, environment)}]
    traj.log("start", task=task, model=settings.model, environment=environment)
    started = time.monotonic()
    output_tokens = 0
    prompt_tokens = 0
    nudges = 0
    step = 0
    check_failures = 0

    def finish(status: str, error: str | None = None) -> AgentResult:
        traj.log("finish", status=status, steps=step, submission=ctx.submitted,
                 clarification=ctx.state.get("clarification"), error=error, prompt_tokens=prompt_tokens)
        submission = ctx.submitted if status == "submitted" else None
        return AgentResult(status, step, submission, output_tokens, ctx.state.get("clarification"), error)

    try:
        while True:
            if step >= budget.max_steps:
                return finish("step_limit")
            if output_tokens >= budget.max_output_tokens_total:
                return finish("token_limit")
            if time.monotonic() - started > budget.wall_clock_s:
                return finish("time_limit")
            if prompt_tokens > budget.compact_at_tokens:
                elided, removed = compact(messages)
                prompt_tokens -= removed // 4
                traj.log("compact", step=step, elided=elided, chars_removed=removed, prompt_tokens=prompt_tokens)
                if elided:
                    note = state_note(ctx.state, changed_files() if changed_files else None)
                    last = messages[-1]
                    if isinstance(last["content"], list):
                        last["content"].append({"type": "text", "text": note})
                    else:
                        last["content"] += "\n\n" + note
                if prompt_tokens > budget.max_context_tokens:
                    return finish("context_limit", f"the conversation needs about {prompt_tokens} prompt tokens "
                                                   f"even after compaction (limit {budget.max_context_tokens})")

            step += 1
            try:
                response = llm.step(SYSTEM_PROMPT, specs, messages)
            except Exception as e:  # API errors: the run ends explicitly, and is not a success
                if any(s in str(e).lower() for s in _CONTEXT_ERRORS):
                    return finish("context_limit", repr(e))
                return finish("error", repr(e))
            prompt_tokens = _prompt_tokens(llm, response, SYSTEM_PROMPT, specs, messages)
            output_tokens += response.usage.output_tokens or 0
            traj.log("response", step=step, stop_reason=response.stop_reason,
                     content=response.content, usage=response.usage, prompt_tokens=prompt_tokens)
            messages.append({"role": "assistant", "content": response.content})

            for block in response.content:
                if block.type == "text" and block.text.strip():
                    emit("text", {"step": step, "text": block.text})

            if response.stop_reason == "refusal":
                return finish("refusal")
            if response.stop_reason == "model_context_window_exceeded":
                return finish("context_limit", "the model's context window is full")

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                if response.stop_reason == "max_tokens":
                    messages.append({"role": "user", "content": "Your reply was cut off. Continue."})
                    continue
                nudges += 1
                if nudges > 2:
                    return finish("no_progress")
                messages.append({"role": "user", "content": NUDGE})
                continue

            # All results go back in one user message so the model keeps making parallel calls.
            results = []
            for block in tool_uses:
                if response.stop_reason == "max_tokens" and block is tool_uses[-1]:
                    out, is_error = "Error: your reply hit max_tokens and this call was cut off. Retry with smaller input.", True
                else:
                    out, is_error = _execute(by_name.get(block.name), block.name, block.input, ctx)
                emit("tool", {"step": step, "name": block.name, "input": block.input,
                              "output": out, "is_error": is_error})
                traj.log("tool", step=step, name=block.name, input=block.input,
                         output=out, is_error=is_error)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": out, "is_error": is_error})

            if ctx.submitted is not None and check is not None and check_failures < max_check_failures:
                emit("check", {"step": step})
                feedback = check(ctx.submitted)
                traj.log("check", step=step, accepted=feedback is None, feedback=feedback)
                if feedback is not None:
                    check_failures += 1
                    ctx.state["last_feedback"] = feedback
                    emit("check_failed", {"step": step, "feedback": feedback})
                    submit_result = next(r for r, b in zip(results, tool_uses) if b.name == "submit")
                    submit_result["content"], submit_result["is_error"] = feedback, True
                    ctx.submitted = None
            messages.append({"role": "user", "content": results})

            if "clarification" in ctx.state:
                return finish("needs_clarification")
            if ctx.submitted is not None:
                return finish("submitted")
    except KeyboardInterrupt:
        finish("interrupted")
        raise
