"""The loop's check hook and the orchestrator's verify -> review pipeline."""

from agent.config import Settings
from agent.loop import run_agent
from agent.orchestrator import Options, solve
from agent.review import Review
from test_loop import FakeLLM, define, result_for, tool


def submit(i, tests=("tests/test_x.py",)):
    return ([define(f"d{i}"), tool(f"s{i}", "submit", summary=f"try {i}", verification="v", tests=list(tests))],
            "tool_use")


def test_rejected_submission_is_fed_back_and_agent_continues(sandbox):
    llm = FakeLLM([submit(1), submit(2)])
    verdicts = iter(["it is broken", None])
    result = run_agent("x", sandbox, llm, Settings(), check=lambda s: next(verdicts))
    assert result.status == "submitted" and result.submission["summary"] == "try 2"
    fed_back = result_for(llm.calls[1][-1], "s1")
    assert fed_back["is_error"] and fed_back["content"] == "it is broken"


def test_after_max_failures_the_submission_is_accepted(sandbox):
    llm = FakeLLM([submit(1), submit(2), submit(3)])
    calls = []
    result = run_agent("x", sandbox, llm, Settings(), check=lambda s: calls.append(s) or "no", max_check_failures=2)
    assert result.status == "submitted" and result.submission["summary"] == "try 3"
    assert len(calls) == 2


def make_reviewer(*verdicts):
    it = iter(verdicts)

    def reviewer(llm, task, diff, submission, evidence):
        problems = next(it)
        return Review("fail" if problems else "pass", problems)
    return reviewer


def edit_then_submit(i):
    return ([define(f"de{i}"), tool(f"e{i}", "create_file", path=f"fix{i}.py", content="x = 1\n")], "tool_use")


def test_orchestrator_review_rejection_then_approval(sandbox, repo, tmp_path):
    from agent import workspace
    repo = workspace.prepare_local(repo, tmp_path / "run")
    sandbox.workdir = repo.resolve()
    llm = FakeLLM([edit_then_submit(1), submit(1), submit(2)])
    out = solve("task", repo, tmp_path / "run", Settings(), sandbox, llm,
                Options(install=False, verify=False, review=True),
                reviewer=make_reviewer(["remove the debug print"], []))
    assert out.result.submission["summary"] == "try 2"
    assert out.review.approved and out.checks_passed is True
    assert (tmp_path / "run" / "review.json").exists()


def test_orchestrator_records_failed_checks_when_retries_run_out(sandbox, repo, tmp_path):
    from agent import workspace
    repo = workspace.prepare_local(repo, tmp_path / "run")
    sandbox.workdir = repo.resolve()
    llm = FakeLLM([edit_then_submit(1), submit(1), submit(2)])
    out = solve("task", repo, tmp_path / "run", Settings(), sandbox, llm,
                Options(install=False, verify=False, review=True, max_check_failures=1),
                reviewer=make_reviewer(["wrong fix"], ["still wrong"]))
    assert out.result.status == "submitted"
    assert out.checks_passed is False and out.review.problems == ["still wrong"]


def test_orchestrator_verify_failure_uses_real_commands(tmp_path):
    from test_verify import FIXED, NEW_TEST, TEST, calc_project
    repo, sandbox = calc_project(tmp_path)
    fix = ([define(), tool("e1", "str_replace", path="calc.py", old_str="len(xs) - 1", new_str="len(xs)"),
            tool("e2", "str_replace", path="tests/test_calc.py", old_str=NEW_TEST.split("\n\ndef test_pair")[0],
                 new_str=NEW_TEST.rstrip("\n"))], "tool_use")
    llm = FakeLLM([fix, submit(1, ["tests/test_calc.py::test_missing"]), submit(2, ["tests/test_calc.py::test_pair"])])
    out = solve("task", repo, tmp_path / "run", Settings(), sandbox, llm,
                Options(install=False, test_cmd=TEST, verify=True, review=False))
    fed_back = result_for(llm.calls[2][-1], "s1")["content"]
    assert "None of your selected tests ran and passed" in fed_back or "do not pass" in fed_back
    assert (repo / "calc.py").read_text(encoding="utf-8") == FIXED
    assert out.verification.ok and out.checks_passed is True, out.problems
    assert "<environment>" in llm.calls[0][0]["content"]
