"""Test-path classification, diffs that leave the index alone, and reviewer independence."""

import pytest

from agent import workspace
from agent.config import Settings
from agent.orchestrator import Options, solve
from agent.providers import make_review_llm
from agent.review import Review
from agent.verify import is_test_path
from test_checks import submit
from test_loop import FakeLLM, define, tool
from test_verify import TEST, calc_project


@pytest.mark.parametrize("path, expected", [
    ("numpy/testing/utils.py", False),  # library code for writing tests, not a test
    ("numpy/testing/_private/utils.py", False),
    ("src/testing.py", False),
    ("numpy/testing/tests/test_utils.py", True),
    ("pkg/tests/helpers.py", True),
    ("tests/conftest.py", True),
])
def test_testing_packages_are_source(path, expected):
    assert is_test_path(path) is expected


def test_inspecting_the_diff_leaves_the_agents_index_untouched(repo, tmp_path):
    copy = workspace.prepare_local(repo, tmp_path / "run")
    (copy / "pkg" / "mod.py").write_text("changed\n", encoding="utf-8")
    (copy / "new.py").write_text("x = 1\n", encoding="utf-8")
    index = copy / ".git" / "index"
    before = index.read_bytes(), index.stat().st_mtime_ns
    trusted_index = workspace.trusted_dir(copy) / "index"
    trusted_before = trusted_index.read_bytes()
    tree = workspace.candidate_tree(copy)
    assert workspace.changed_files(copy, tree) == ["new.py", "pkg/mod.py"]
    workspace.diff(copy, tree), workspace.diff_stat(copy, tree)
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    assert trusted_index.read_bytes() == trusted_before


def test_review_model_gets_its_own_client(monkeypatch):
    import agent.providers as providers
    made = []
    monkeypatch.setattr(providers, "make_llm", lambda s: made.append((s.model, s.effort)) or "review-client")
    s = Settings()
    assert make_review_llm(s, "agent-client") == "agent-client"
    s.review_model, s.review_effort = "claude-sonnet-5-5", "max"
    assert make_review_llm(s, "agent-client") == "review-client"
    assert made == [("claude-sonnet-5-5", "max")] and s.model == "claude-opus-5-5"  # agent settings unchanged


def fix_turn():
    return ([define(), tool("e1", "str_replace", path="calc.py", old_str="len(xs) - 1", new_str="len(xs)"),
             tool("e2", "create_file", path="tests/test_pair.py",
                  content="from calc import average\n\ndef test_pair():\n    assert average([2, 4]) == 3\n")],
            "tool_use")


def run_calc(tmp_path, reviewer, extra_turns=(), **opts):
    repo, sb = calc_project(tmp_path)
    llm = FakeLLM([fix_turn(), *extra_turns, submit(1, ["tests/test_pair.py"]), submit(2, ["tests/test_pair.py"])])
    seen = []

    def spy(review_llm, *args):
        seen.append(review_llm)
        return reviewer(review_llm, *args)
    out = solve("task", repo, tmp_path / "run", Settings(), sb, llm,
                Options(install=False, test_cmd=TEST, **opts), reviewer=spy, review_llm="review-client")
    return out, seen


def test_reviewer_uses_the_review_client(tmp_path):
    out, seen = run_calc(tmp_path, lambda *a: Review("pass"))
    assert seen == ["review-client"] and out.checks_status == "pass"


def test_review_when_needed_skips_low_risk_changes(tmp_path):
    out, seen = run_calc(tmp_path, lambda *a: Review("pass"), review_when_needed=True)
    assert seen == [] and out.review is None
    assert out.checks_status == "pass", out.problems


def test_review_when_needed_still_reviews_flagged_changes_and_counts_the_verdict(tmp_path):
    config = ([tool("e3", "create_file", path="pytest.ini", content="[pytest]\n")], "tool_use")
    out, seen = run_calc(tmp_path, lambda *a: Review("fail", ["pytest.ini: unrelated config"]),
                         extra_turns=[config], review_when_needed=True, max_check_failures=1)
    assert len(seen) == 2  # flagged (test config changed), so reviewed: once per submission
    assert out.checks_status == "fail" and "pytest.ini: unrelated config" in out.problems


def test_flagged_change_without_any_review_is_inconclusive(tmp_path):
    config = ([tool("e3", "create_file", path="pytest.ini", content="[pytest]\n")], "tool_use")
    out, _ = run_calc(tmp_path, lambda *a: Review("pass"), extra_turns=[config], review=False)
    assert out.verification.ok and out.verification.needs_review
    assert out.checks_status == "error"
    assert any("needs an independent review" in p for p in out.problems)
