"""Bounded context, and runs that end without finishing: never reported as a success."""

import json
from types import SimpleNamespace as NS

import pytest

from agent.config import Settings
from agent.context import compact, state_note
from agent.issue_flow import RunRecord, publish
from agent.github import GitHubClient, GitHubError
from agent.loop import _prompt_tokens, run_agent
from agent.orchestrator import Outcome
from agent.tools import DEFAULT_TOOLS
from agent.tools.base import Tool, schema
from agent.trajectory import Trajectory
from test_loop import FakeLLM, define, tool

BIG = "line of output\n" * 200  # 3000 chars

dump = Tool(name="dump", description="d", input_schema=schema({"n": {"type": "integer"}}, ["n"]),
            run=lambda ctx, args: f"output {args['n']}\n" + BIG)
TOOLS = [dump, *DEFAULT_TOOLS]


class SizedLLM(FakeLLM):
    """Reports a prompt size for each turn, like the real API does."""

    def __init__(self, turns, sizes):
        super().__init__(turns)
        self.sizes = list(sizes)

    def step(self, system, tools, messages):
        response = super().step(system, tools, messages)
        response.usage = NS(output_tokens=10, input_tokens=self.sizes.pop(0))
        return response


def history_with_results(n):
    messages = [{"role": "user", "content": "task"}]
    for i in range(n):
        messages.append({"role": "assistant", "content": [tool(f"t{i}", "bash", command=f"cmd {i}")]})
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}",
                                                       "content": f"#{i}\n" + BIG, "is_error": i == 1}]})
    return messages


def test_compact_elides_old_successful_outputs_only():
    messages = history_with_results(10)
    elided, removed = compact(messages, keep_recent=3)
    contents = [m["content"][0]["content"] for m in messages[2::2]]
    assert elided == 6 and removed > 6 * 2500  # results 0, 2..6; #1 is an error, #7..9 are recent
    assert contents[0].startswith("[elided") and "`bash cmd 0`" in contents[0]
    assert contents[1].startswith("#1")  # errors (failed commands, verification feedback) stay
    assert all(c.startswith(f"#{i}") for i, c in list(enumerate(contents))[7:])
    assert messages[0]["content"] == "task"
    assert compact(messages, keep_recent=3) == (0, 0)  # idempotent


def test_state_note_keeps_criteria_files_and_feedback():
    note = state_note({"success": {"acceptance_criteria": ["average([2,4]) == 3"], "assumptions": ["ints"]},
                       "last_feedback": "tests/test_calc.py::test_pair failed"}, ["calc.py"])
    for text in ["average([2,4]) == 3", "ints", "Files changed so far: calc.py", "test_pair failed", "Re-read"]:
        assert text in note


def test_loop_compacts_when_the_prompt_grows(sandbox, tmp_path):
    settings = Settings()
    settings.budget.compact_at_tokens, settings.budget.max_context_tokens = 5_000, 1_000_000
    turns = [([define()], "tool_use")] + [([tool(f"u{i}", "dump", n=i)], "tool_use") for i in range(10)]
    turns.append(([tool("s", "submit", summary="s", verification="v", tests=["t.py"])], "tool_use"))
    llm = SizedLLM(turns, [1_000] * 8 + [9_000] * 4)
    traj = Trajectory(tmp_path / "t.jsonl")
    result = run_agent("x", sandbox, llm, settings, trajectory=traj, tools=TOOLS, changed_files=lambda: ["calc.py"])
    assert result.status == "submitted"

    after = llm.calls[9]  # the request after the first compaction
    outputs = [b["content"] for m in after if m["role"] == "user" and isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"]
    assert outputs[1].startswith("[elided") and outputs[-1].startswith("output 7")
    note = after[-1]["content"][-1]
    assert note["type"] == "text" and "g() returns 2" in note["text"] and "calc.py" in note["text"]
    # The trajectory on disk still has every output in full.
    logged = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(BIG in e["output"] for e in logged if e["event"] == "tool" and e["name"] == "dump")
    assert any(e["event"] == "compact" and e["elided"] > 0 for e in logged)


def test_context_limit_stops_the_run(sandbox):
    settings = Settings()
    settings.budget.compact_at_tokens, settings.budget.max_context_tokens = 100, 200
    llm = SizedLLM([([define()], "tool_use"), ([tool("u", "dump", n=1)], "tool_use")], [50, 50_000])
    result = run_agent("x", sandbox, llm, settings, tools=TOOLS)
    assert result.status == "context_limit" and result.submission is None and "limit 200" in result.error


class RaisingLLM(FakeLLM):
    def __init__(self, turns, exc):
        super().__init__(turns)
        self.exc = exc

    def step(self, system, tools, messages):
        if not self.turns:
            raise self.exc
        return super().step(system, tools, messages)


@pytest.mark.parametrize("exc, status", [
    (RuntimeError("Error code: 400 - prompt is too long: 210000 tokens > 200000 maximum"), "context_limit"),
    (RuntimeError("This model's maximum context length is 128000 tokens"), "context_limit"),
    (RuntimeError("Error code: 529 - overloaded"), "error"),
])
def test_api_errors_end_the_run_explicitly(sandbox, exc, status):
    result = run_agent("x", sandbox, RaisingLLM([([define()], "tool_use")], exc), Settings())
    assert result.status == status and result.submission is None and str(exc) in result.error


def test_context_window_stop_reason(sandbox):
    result = run_agent("x", sandbox, FakeLLM([([], "model_context_window_exceeded")]), Settings())
    assert result.status == "context_limit"


def test_interrupt_is_logged_and_reraised(sandbox, tmp_path):
    llm = RaisingLLM([([define()], "tool_use")], KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_agent("x", sandbox, llm, Settings(), trajectory=Trajectory(tmp_path / "t.jsonl"))
    last = json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["event"] == "finish" and last["status"] == "interrupted"


@pytest.mark.parametrize("status", ["error", "context_limit", "interrupted"])
def test_unfinished_runs_never_pass_checks(status):
    from agent.review import Review
    from agent.verify import Verification
    from agent.loop import AgentResult
    out = Outcome(AgentResult(status, 5, None, 0), None, Verification("t", status="pass"), Review("pass"),
                  ("verify", "review"))
    assert out.checks_status == "error" and out.checks_passed is False


@pytest.mark.parametrize("status", ["pending", "interrupted"])
def test_interrupted_or_unfinished_runs_cannot_be_published_even_with_force(tmp_path, status):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    RunRecord("u", "acme/calc", 7, "t", "main", status=status, checks_status="pass").save(run_dir)
    with pytest.raises(GitHubError, match="re-run the issue"):
        publish(run_dir, GitHubClient(token="tok"), force=True)


def test_prompt_size_accounting_per_provider():
    usage = NS(input_tokens=1_000, cache_read_input_tokens=50_000, cache_creation_input_tokens=2_000)
    assert _prompt_tokens(NS(), NS(usage=usage)) == 53_000  # Anthropic: cached tokens are reported separately
    openai_usage = NS(input_tokens=53_000, cache_read_input_tokens=50_000)
    assert _prompt_tokens(NS(input_includes_cache=True), NS(usage=openai_usage)) == 53_000
    assert _prompt_tokens(NS(), NS(usage=NS()), {"role": "user", "content": "x" * 4000}) > 900  # estimated
