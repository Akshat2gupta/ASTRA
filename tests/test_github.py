import pytest

from agent.github import GitHubClient, GitHubError, Issue, IssueRef, parse_issue_url, triage
from fake_github import FakeGitHub

ISSUE = "/repos/acme/calc/issues/7"


def make_issue(**over):
    base = dict(ref=IssueRef("acme", "calc", 7), title="average() is off by one",
                body="average([2, 4]) returns 2 instead of 3.", state="open", labels=["bug"],
                url="https://github.com/acme/calc/issues/7", author="alice")
    base.update(over)
    return Issue(**base)


def test_parse_issue_url():
    ref = parse_issue_url("https://github.com/acme/calc/issues/7#issuecomment-1")
    assert (ref.owner, ref.repo, ref.number) == ("acme", "calc", 7)
    with pytest.raises(ValueError):
        parse_issue_url("https://github.com/acme/calc/pull/7")


def test_triage():
    assert triage(make_issue()) == []
    reasons = triage(make_issue(state="closed", labels=["wontfix"], open_linked_prs=["https://x/pr/1"]))
    assert len(reasons) == 3
    assert triage(make_issue(title="bug", body=""))  # too vague


def test_get_issue_collects_comments_and_open_prs():
    fake = (FakeGitHub()
            .on("GET", ISSUE, body={"title": "t", "body": "b", "state": "open", "labels": [{"name": "bug"}],
                                    "html_url": "https://github.com/acme/calc/issues/7", "user": {"login": "alice"}})
            .on("GET", f"{ISSUE}/comments", body=[{"user": {"login": "bob"}, "body": "same here"}])
            .on("GET", f"{ISSUE}/timeline", body=[
                {"event": "cross-referenced", "source": {"issue": {
                    "pull_request": {}, "state": "open", "html_url": "https://github.com/acme/calc/pull/8"}}},
                {"event": "cross-referenced", "source": {"issue": {
                    "pull_request": {}, "state": "closed", "html_url": "https://github.com/acme/calc/pull/5"}}},
                {"event": "labeled"},
            ]))
    gh = GitHubClient(token="t", transport=fake.transport())
    issue = gh.get_issue(IssueRef("acme", "calc", 7))
    assert issue.labels == ["bug"] and issue.comments == [{"author": "bob", "body": "same here"}]
    assert issue.open_linked_prs == ["https://github.com/acme/calc/pull/8"]


def test_push_target_uses_upstream_when_allowed_else_existing_fork():
    fake = FakeGitHub().on("GET", "/repos/me/calc", body={"full_name": "me/calc", "parent": {"full_name": "acme/calc"}})
    gh = GitHubClient(token="t", transport=fake.transport())
    assert gh.push_target({"full_name": "acme/calc", "permissions": {"push": True}}, "me") == "acme/calc"
    assert gh.push_target({"full_name": "acme/calc", "permissions": {"push": False}}, "me") == "me/calc"
    assert not fake.sent("POST", "/repos/acme/calc/forks")


def test_ensure_fork_creates_and_waits():
    fake = FakeGitHub().on("POST", "/repos/acme/calc/forks", status=202, body={"full_name": "me/calc"})
    # The fork 404s until the POST creates it.
    fake.hooks[("POST", "/repos/acme/calc/forks")] = lambda: fake.on(
        "GET", "/repos/me/calc", body={"full_name": "me/calc", "parent": {"full_name": "acme/calc"}})
    gh = GitHubClient(token="t", transport=fake.transport())
    assert gh.ensure_fork("acme/calc", "me") == "me/calc"
    assert len(fake.sent("POST", "/repos/acme/calc/forks")) == 1


def test_errors_carry_status_and_message():
    gh = GitHubClient(token="t", transport=FakeGitHub().transport())
    with pytest.raises(GitHubError, match="404: Not Found"):
        gh.get_repo("acme/missing")


def test_auth_env_does_not_contain_raw_token():
    env = GitHubClient(token="secret-token").git_auth_env()
    assert env["GIT_CONFIG_KEY_0"] == "http.extraHeader"
    assert "secret-token" not in "".join(env.values())
    assert GitHubClient(token="").git_auth_env() == {}
