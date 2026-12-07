import json
import subprocess

import pytest

from agent import workspace
from agent.github import GitHubClient, GitHubError
from agent.issue_flow import RunRecord, build_task, pr_title, publish
from fake_github import FakeGitHub
from test_github import make_issue


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def remote(tmp_path):
    """Bare repos at <git_base>/acme/calc.git (upstream) and <git_base>/me/calc.git (fork)."""
    base = tmp_path / "gitbase"
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q", "-b", "main")
    (seed / "calc.py").write_text("def average(xs):\n    return sum(xs) / len(xs) - 1\n", encoding="utf-8")
    git(seed, "add", "-A")
    git(seed, "commit", "-q", "-m", "init")
    (base / "acme").mkdir(parents=True)
    (base / "me").mkdir()
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(base / "acme" / "calc.git"))
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(base / "me" / "calc.git"))
    return base


def test_build_task_wraps_issue_and_mentions_guides(tmp_path):
    (tmp_path / "CONTRIBUTING.md").write_text("be nice", encoding="utf-8")
    issue = make_issue(comments=[{"author": "bob", "body": "x" * 5000}])
    task = build_task(issue, tmp_path)
    assert "<issue>" in task and "Title: average() is off by one" in task
    assert '<comment author="bob">' in task and "comment truncated" in task
    assert "CONTRIBUTING.md" in task


def test_pr_title_is_capped():
    rec = RunRecord("u", "acme/calc", 7, "x" * 200, "main")
    assert len(pr_title(rec)) == 72


def solved_run(tmp_path, remote, status="submitted", checks_status="pass"):
    run_dir = tmp_path / "run"
    repo = workspace.clone((remote / "acme" / "calc.git").as_uri(), run_dir, "main")
    (repo / "calc.py").write_text("def average(xs):\n    return sum(xs) / len(xs)\n", encoding="utf-8")
    RunRecord("https://github.com/acme/calc/issues/7", "acme/calc", 7, "average() is off by one", "main",
              status=status, submission={"summary": "Removed stray -1.", "verification": "pytest: 1 passed"},
              checks_passed=checks_status == "pass", checks_status=checks_status,
              verified_tree=workspace.candidate_tree(repo)).save(run_dir)
    return run_dir


def fake_api(push):
    return (FakeGitHub()
            .on("GET", "/user", body={"login": "me", "id": 42, "name": "Me"})
            .on("GET", "/repos/acme/calc", body={"full_name": "acme/calc", "default_branch": "main",
                                                 "permissions": {"push": push}})
            .on("GET", "/repos/me/calc", body={"full_name": "me/calc", "parent": {"full_name": "acme/calc"}})
            .on("GET", "/repos/me/calc/branches/agent/issue-7")  # taken, so agent/issue-7-2 is used
            .on("POST", "/repos/acme/calc/pulls", status=201, body={"html_url": "https://github.com/acme/calc/pull/9"}))


def test_publish_pushes_to_fork_and_opens_draft_pr(tmp_path, remote):
    run_dir = solved_run(tmp_path, remote)
    fake = fake_api(push=False)
    gh = GitHubClient(token="tok", git_base=remote.as_uri(), transport=fake.transport())

    assert publish(run_dir, gh) == "https://github.com/acme/calc/pull/9"

    pushed = git(remote / "me" / "calc.git", "log", "-1", "--format=%an <%ae>%n%s", "agent/issue-7-2")
    assert pushed.splitlines() == ["Me <42+me@users.noreply.github.com>", "Fix #7: average() is off by one"]
    [payload] = fake.sent("POST", "/repos/acme/calc/pulls")
    assert payload["head"] == "me:agent/issue-7-2" and payload["base"] == "main" and payload["draft"] is True
    assert payload["body"].startswith("Fixes #7") and "calc.py" in payload["body"]
    assert RunRecord.load(run_dir).pr_url.endswith("/pull/9")
    # No credentials or remotes were written into the repo the sandbox can read.
    assert "tok" not in (run_dir / "repo" / ".git" / "config").read_text(encoding="utf-8")
    with pytest.raises(GitHubError, match="already published"):
        publish(run_dir, gh)


def test_publish_pushes_to_upstream_when_permitted(tmp_path, remote):
    run_dir = solved_run(tmp_path, remote)
    fake = fake_api(push=True)
    gh = GitHubClient(token="tok", git_base=remote.as_uri(), transport=fake.transport())
    publish(run_dir, gh, draft=False)
    [payload] = fake.sent("POST", "/repos/acme/calc/pulls")
    assert payload["head"] == "agent/issue-7" and payload["draft"] is False
    git(remote / "acme" / "calc.git", "rev-parse", "agent/issue-7")


def test_publish_refuses_unfinished_or_empty_runs(tmp_path, remote):
    gh = GitHubClient(token="tok", git_base=remote.as_uri(), transport=fake_api(False).transport())
    run_dir = solved_run(tmp_path, remote, status="step_limit")
    with pytest.raises(GitHubError, match="step_limit"):
        publish(run_dir, gh)
    git(run_dir / "repo", "checkout", "-q", "--", ".")
    with pytest.raises(GitHubError, match="no changes"):
        publish(run_dir, gh, force=True)


def test_publish_refuses_failed_checks_unless_forced(tmp_path, remote):
    run_dir = solved_run(tmp_path, remote)
    rec = RunRecord.load(run_dir)
    rec.checks_passed, rec.checks_status, rec.problems = False, "fail", ["test does not reproduce the bug"]
    rec.save(run_dir)
    gh = GitHubClient(token="tok", git_base=remote.as_uri(), transport=fake_api(False).transport())
    with pytest.raises(GitHubError, match="does not reproduce"):
        publish(run_dir, gh)
    assert publish(run_dir, gh, force=True).endswith("/pull/9")


def test_pr_body_includes_check_evidence(tmp_path, remote):
    from agent.issue_flow import pr_body
    rec = RunRecord("u", "acme/calc", 7, "t", "main", submission={"summary": "s", "verification": "v"},
                    evidence="- `pytest x` fails without the fix (exit 1) and passes with it.")
    assert "fails without the fix" in pr_body(rec, "calc.py | 2 +-", "me")


@pytest.mark.parametrize("checks_status", ["error", "skipped"])
def test_publish_refuses_inconclusive_or_skipped_checks(tmp_path, remote, checks_status):
    run_dir = solved_run(tmp_path, remote, checks_status=checks_status)
    gh = GitHubClient(token="tok", git_base=remote.as_uri(), transport=fake_api(False).transport())
    with pytest.raises(GitHubError, match=f"status: {checks_status}"):
        publish(run_dir, gh)


def test_forced_unverified_publish_is_draft_only_and_labeled(tmp_path, remote):
    run_dir = solved_run(tmp_path, remote, checks_status="error")
    rec = RunRecord.load(run_dir)
    rec.problems = ["review error: review call timed out after 900s"]
    rec.save(run_dir)
    fake = fake_api(False)
    gh = GitHubClient(token="tok", git_base=remote.as_uri(), transport=fake.transport())
    with pytest.raises(GitHubError, match="only be opened as a draft"):
        publish(run_dir, gh, draft=False, force=True)
    assert fake.sent("POST", "/repos/acme/calc/pulls") == []
    publish(run_dir, gh, draft=True, force=True)
    [payload] = fake.sent("POST", "/repos/acme/calc/pulls")
    assert payload["draft"] is True
    assert "Unverified" in payload["body"] and "review call timed out" in payload["body"]


def test_old_record_without_checks_status_is_not_treated_as_verified(tmp_path, remote):
    run_dir = solved_run(tmp_path, remote)
    data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    del data["checks_status"]
    data["checks_passed"] = None  # what a crashed review used to record
    (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")
    gh = GitHubClient(token="tok", git_base=remote.as_uri(), transport=fake_api(False).transport())
    with pytest.raises(GitHubError, match="status: skipped"):
        publish(run_dir, gh)
