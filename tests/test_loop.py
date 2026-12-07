"""Drive the loop with a scripted fake model instead of the real API."""

from types import SimpleNamespace as NS

from agent.config import Settings
from agent.loop import run_agent


def text(t):
    return NS(type="text", text=t)


def tool(id, name, **input):
    return NS(type="tool_use", id=id, name=name, input=input)


def define(id="d0"):
    return tool(id, "define_success", acceptance_criteria=["g() returns 2 (task)"], assumptions=[])


def result_for(message, tool_use_id):
    return next(r for r in message["content"] if r["tool_use_id"] == tool_use_id)


class FakeLLM:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def step(self, system, tools, messages):
        self.calls.append(list(messages))
        content, stop = self.turns.pop(0)
        return NS(content=content, stop_reason=stop, usage=NS(output_tokens=10))


def test_edit_then_submit(sandbox, repo):
    llm = FakeLLM([
        ([text("Fixing g."), define(), tool("t1", "str_replace", path="pkg/mod.py",
                                  old_str="def g():\n    return 1", new_str="def g():\n    return 2")], "tool_use"),
        ([tool("t2", "submit", summary="g returned 1", verification="none", tests=["tests/test_x.py"])], "tool_use"),
    ])
    result = run_agent("make g return 2", sandbox, llm, Settings())
    assert result.status == "submitted"
    assert result.submission["summary"] == "g returned 1"
    assert "return 2" in (repo / "pkg/mod.py").read_text(encoding="utf-8")
    # The tool result for t1 was sent back as one user message.
    last_user = llm.calls[1][-1]
    assert last_user["role"] == "user" and result_for(last_user, "t1")["content"] == "Edited pkg/mod.py."


def test_tool_errors_are_returned_not_raised(sandbox):
    llm = FakeLLM([
        ([tool("t1", "view_file", path="missing.py"), tool("t2", "nonexistent")], "tool_use"),
        ([define(), tool("t3", "submit", summary="s", verification="v", tests=["tests/test_x.py"])], "tool_use"),
    ])
    result = run_agent("x", sandbox, llm, Settings())
    results = llm.calls[1][-1]["content"]
    assert [r["is_error"] for r in results] == [True, True]
    assert result.status == "submitted"


def test_nudges_then_gives_up(sandbox):
    llm = FakeLLM([([text("done?")], "end_turn")] * 3)
    result = run_agent("x", sandbox, llm, Settings())
    assert result.status == "no_progress"


def test_step_limit(sandbox):
    settings = Settings()
    settings.budget.max_steps = 2
    llm = FakeLLM([([tool(f"t{i}", "bash", command="true")], "tool_use") for i in range(5)])
    assert run_agent("x", sandbox, llm, settings).status == "step_limit"


def test_refusal_stops(sandbox):
    llm = FakeLLM([([], "refusal")])
    assert run_agent("x", sandbox, llm, Settings()).status == "refusal"
