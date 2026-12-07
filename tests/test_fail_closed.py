"""A missing, crashed, timed-out or malformed check must never count as a pass."""

import time

import pytest

from agent import workspace
from agent.config import Settings
from agent.loop import AgentResult
from agent.orchestrator import Options, Outcome, solve
from agent.review import Review, parse_review, review
from agent.sandbox import ExecResult
from agent.runners import PytestRunner
from agent.verify import Project, Setup, TestRun, Verification, verify
from test_checks import edit_then_submit, submit
from test_loop import FakeLLM

SUBMITTED = AgentResult("submitted", 3, {"summary": "s"}, 0)


@pytest.mark.parametrize("out, status", [
    ({"verdict": "approve", "problems": []}, "pass"),
    ({"verdict": "request_changes", "problems": ["calc.py: wrong"]}, "fail"),
    ({"verdict": "request_changes", "problems": []}, "error"),  # used to be read as approval
    ({"verdict": "request_changes", "problems": ["  "]}, "error"),
    ({"verdict": "lgtm", "problems": []}, "error"),
    ({"problems": []}, "error"),
    ({"verdict": "approve", "problems": "none"}, "error"),
    ({"verdict": "approve", "problems": [1]}, "error"),
    ([], "error"),
    (None, "error"),
])
def test_parse_review_fails_closed(out, status):
    assert parse_review(out).status == status


def test_review_with_invalid_json_raises_and_is_caught_by_orchestrator():
    class BadLLM:
        def structured(self, *a):
            raise ValueError("Expecting value: line 1 column 1")
    with pytest.raises(ValueError):
        review(BadLLM(), "t", "diff", {}, "")


@pytest.fixture
def run(sandbox, repo, tmp_path):
    repo = workspace.prepare_local(repo, tmp_path / "run")
    sandbox.workdir = repo.resolve()

    def go(reviewer, **opts):
        llm = FakeLLM([edit_then_submit(1), submit(1), submit(2), submit(3)])
        options = Options(install=False, verify=False, review=True, **opts)
        return solve("task", repo, tmp_path / "run", Settings(), sandbox, llm, options, reviewer=reviewer)
    return go


def crashing_reviewer(*a):
    raise RuntimeError("API overloaded")


def slow_reviewer(*a):
    time.sleep(5)
    return Review("pass")


def missing_reviewer(*a):
    return None


@pytest.mark.parametrize("reviewer, message", [
    (crashing_reviewer, "API overloaded"),
    (slow_reviewer, "timed out"),
    (missing_reviewer, "not a Review"),
])
def test_broken_reviewer_makes_the_outcome_error(run, reviewer, message):
    out = run(reviewer, review_timeout_s=1)
    assert out.result.status == "submitted"
    assert out.review.status == "error" and message in out.review.error
    assert out.checks_status == "error"
    assert out.checks_passed is False
    assert any(message in p for p in out.problems)


def test_outcome_with_missing_results_is_error():
    assert Outcome(SUBMITTED, None, None, None, ("verify",)).checks_status == "error"
    assert Outcome(SUBMITTED, None, None, None, ("review",)).checks_status == "error"
    assert Outcome(SUBMITTED, None, Verification("t", status="pass"), None, ("verify", "review")).checks_status == "error"
    assert Outcome(SUBMITTED, None, None, None, ()).checks_status == "skipped"
    assert Outcome(SUBMITTED, None, None, None, ()).checks_passed is None


def test_failed_verification_beats_error_and_unfinished_run_is_never_pass():
    v_fail, v_pass = Verification("t", status="fail"), Verification("t", status="pass")
    assert Outcome(SUBMITTED, None, v_fail, Review("error"), ("verify", "review")).checks_status == "fail"
    unfinished = AgentResult("step_limit", 60, None, 0)
    out = Outcome(unfinished, None, v_pass, Review("pass"), ("verify", "review"))
    assert out.checks_status == "error"
    assert "did not submit" in out.problems[0]


class FakeSandbox:
    """Stands in for both the agent's sandbox and the verification sandboxes it spawns."""

    def __init__(self, results):
        self.results = list(results)

    def exec(self, command, timeout):
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def spawn(self, workdir, results_dir):
        return self

    def results_path(self, name):
        return name

    def visible_workdir(self):
        return "/workspace"

    def restore_env(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


@pytest.fixture
def changed(repo, tmp_path):
    repo = workspace.prepare_local(repo, tmp_path / "run")
    (repo / "pkg" / "mod.py").write_text("changed\n", encoding="utf-8")
    (repo / "pkg" / "test_mod.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    baseline = TestRun("pytest", 0, {"pkg/test_mod.py::test_y": "passed"})
    return repo, Setup(Project("python"), True, "", baseline, PytestRunner("pytest"))


def test_timed_out_test_command_is_error_not_pass(changed):
    repo, s = changed
    sb = FakeSandbox([ExecResult(124, "partial output", timed_out=True)] * 3)
    v = verify(sb, repo, ["pkg/test_mod.py"], s)
    assert v.status == "error" and any("timed out" in e for e in v.errors)


def test_crashing_sandbox_is_error_not_pass(changed):
    repo, s = changed
    v = verify(FakeSandbox([RuntimeError("docker daemon went away")]), repo, ["pkg/test_mod.py"], s)
    assert v.status == "error" and "docker daemon went away" in v.errors[0]


def test_unparseable_results_are_error_not_pass(changed):
    repo, s = changed
    # Exit 0 everywhere, but no report file is ever written: the outcome is unknown, not a pass.
    v = verify(FakeSandbox([ExecResult(0, "all good")] * 3), repo, ["pkg/test_mod.py"], s)
    assert v.status == "error" and any("could not read per-test results" in e for e in v.errors)


def test_failed_verification_is_fail(changed):
    repo, s = changed
    v = verify(FakeSandbox([ExecResult(1, "1 failed")] * 3), repo, ["pkg/missing_test.py"], s)
    assert v.status == "fail" and not v.ok
