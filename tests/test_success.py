"""Acceptance criteria come first; ambiguity is recorded or escalated, never papered over."""

from agent import workspace
from agent.config import Settings
from agent.issue_flow import RunRecord, pr_body
from agent.loop import run_agent
from agent.orchestrator import Options, solve
from agent.review import review
from test_loop import FakeLLM, define, result_for, tool


def edit(id="e1"):
    return tool(id, "str_replace", path="pkg/mod.py", old_str="def g():\n    return 1",
                new_str="def g():\n    return 2")


def submit_call(id="s1"):
    return tool(id, "submit", summary="s", verification="v", tests=["pkg/test_mod.py"])


def test_edits_and_submit_are_refused_until_success_is_defined(sandbox, repo):
    llm = FakeLLM([
        ([edit("e1"), submit_call("s1")], "tool_use"),
        ([define("d1"), edit("e2"), submit_call("s2")], "tool_use"),
    ])
    result = run_agent("make g return 2", sandbox, llm, Settings())
    first = llm.calls[1][-1]
    assert result_for(first, "e1")["is_error"] and "define_success first" in result_for(first, "e1")["content"]
    assert result_for(first, "s1")["is_error"]
    assert result.status == "submitted" and result.steps == 2
    assert "return 2" in (repo / "pkg/mod.py").read_text(encoding="utf-8")
    assert result.submission["success"] == {"acceptance_criteria": ["g() returns 2 (task)"], "assumptions": [],
                                            "open_questions": []}


def test_empty_criteria_are_rejected(sandbox):
    llm = FakeLLM([
        ([tool("d1", "define_success", acceptance_criteria=["  "], assumptions=[]), edit()], "tool_use"),
        ([tool("d2", "define_success", acceptance_criteria=["g() returns 2"], assumptions=["a"],
               open_questions=["should g() accept args?"]), submit_call()], "tool_use"),
    ])
    result = run_agent("x", sandbox, llm, Settings())
    assert "at least one acceptance criterion" in result_for(llm.calls[1][-1], "d1")["content"]
    assert result_for(llm.calls[1][-1], "e1")["is_error"]
    assert result.submission["success"] == {"acceptance_criteria": ["g() returns 2"], "assumptions": ["a"],
                                            "open_questions": ["should g() accept args?"]}


def test_clarification_ends_the_run_without_a_pass(sandbox, repo, tmp_path):
    repo = workspace.prepare_local(repo, tmp_path / "run")
    sandbox.workdir = repo.resolve()
    question = "Should average([]) return 0 or raise? The issue says both."
    llm = FakeLLM([([tool("q1", "ask_for_clarification", question=question)], "tool_use")])
    out = solve("task", repo, tmp_path / "run", Settings(), sandbox, llm,
                Options(install=False, verify=False, review=True), reviewer=lambda *a: None)
    assert out.result.status == "needs_clarification" and out.result.clarification == question
    assert out.checks_status == "error"
    assert "needs_clarification" in out.problems[0]


def test_reviewer_sees_the_criteria_and_assumptions():
    prompts = []

    class LLM:
        def structured(self, system, prompt, schema):
            prompts.append((system, prompt))
            return {"verdict": "approve", "problems": []}
    sub = {"summary": "s", "success": {"acceptance_criteria": ["average([2, 4]) returns 3 (issue body)"],
                                       "assumptions": ["empty input still raises"]}}
    assert review(LLM(), "task", "diff", sub, "").approved
    system, prompt = prompts[0]
    assert "- average([2, 4]) returns 3 (issue body)" in prompt and "- empty input still raises" in prompt
    assert "invented" in system and "acceptance criteria" in system


def test_pr_body_lists_criteria_assumptions_and_questions():
    rec = RunRecord("u", "acme/calc", 7, "t", "main", checks_status="pass", submission={
        "summary": "s", "verification": "v",
        "success": {"acceptance_criteria": ["average([2, 4]) returns 3"], "assumptions": ["ints only"],
                    "open_questions": ["support Decimal?"]}})
    body = pr_body(rec, "calc.py | 2 +-", "me")
    for line in ["## Acceptance criteria", "- average([2, 4]) returns 3", "## Assumptions", "- ints only",
                 "## Open questions for maintainers", "- support Decimal?"]:
        assert line in body
    assert body.index("## Acceptance criteria") < body.index("## Verification")
