"""Issue URL -> working copy -> agent run -> (reviewed) draft pull request.

A run is saved in its run directory (run.json, patch.diff, pr_body.md) so the
human review step can happen between solving and publishing.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import workspace
from .github import GitHubClient, GitHubError, Issue
from .status import ERROR, FAIL, PASS, SKIPPED

MAX_COMMENT_CHARS = 4000


@dataclass
class RunRecord:
    issue_url: str
    repo: str
    number: int
    title: str
    base_branch: str
    status: str = "pending"
    submission: dict | None = None
    patch_lines: int = 0
    checks_passed: bool | None = None  # None: checks were disabled
    checks_status: str | None = None  # pass | fail | error | skipped; None in records from older versions
    verified_tree: str | None = None  # git tree id of the exact working copy that passed the checks
    clarification: str | None = None  # the agent's question, when it stopped to ask one
    evidence: str = ""
    problems: list[str] = field(default_factory=list)  # from verification and review
    branch: str | None = None
    pr_url: str | None = None
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def save(self, run_dir: Path) -> None:
        (run_dir / "run.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, run_dir: Path) -> "RunRecord":
        return cls(**json.loads((run_dir / "run.json").read_text(encoding="utf-8")))

    @property
    def status_of_checks(self) -> str:
        if self.checks_status:
            return self.checks_status
        # Older records only have checks_passed; None there could also mean a crashed review.
        return {True: PASS, False: FAIL, None: SKIPPED}[self.checks_passed]


def build_task(issue: Issue, repo: Path) -> str:
    parts = [
        f"Resolve GitHub issue #{issue.ref.number} in {issue.ref.full_repo}.",
        "",
        "<issue>",
        f"Title: {issue.title}",
        f"Author: {issue.author}",
        f"Labels: {', '.join(issue.labels) or '(none)'}",
        "",
        issue.body.strip() or "(no description)",
        "</issue>",
    ]
    for c in issue.comments:
        body = c["body"].strip()
        if len(body) > MAX_COMMENT_CHARS:
            body = body[:MAX_COMMENT_CHARS] + "\n[... comment truncated ...]"
        parts += ["", f'<comment author="{c["author"]}">', body, "</comment>"]
    guides = [name for name in ("CONTRIBUTING.md", ".github/CONTRIBUTING.md", "AGENTS.md", "CLAUDE.md")
              if (repo / name).is_file()]
    if guides:
        parts += ["", f"The repository has contributor guidelines in {', '.join(guides)}. Read and follow them."]
    return "\n".join(parts)


def pr_title(record: RunRecord) -> str:
    title = f"Fix #{record.number}: {record.title}"
    return title if len(title) <= 72 else title[:69] + "..."


def pr_body(record: RunRecord, stat: str, login: str | None) -> str:
    sub = record.submission or {}
    opener = f" Opened by @{login}." if login else ""
    status = record.status_of_checks
    warning = [] if status == PASS else [
        f"> [!WARNING]\n> **Unverified:** the automatic checks did not pass (status: {status.upper()}). "
        "Do not merge without reviewing and testing this change yourself.",
        *[f"> - {p}" for p in record.problems[:10]],
        "",
    ]
    success = sub.get("success") or {}
    sections = []
    for key, title in (("acceptance_criteria", "Acceptance criteria"), ("assumptions", "Assumptions"),
                       ("open_questions", "Open questions for maintainers")):
        if success.get(key):
            sections += [f"## {title}", *[f"- {item}" for item in success[key]], ""]
    return "\n".join([
        f"Fixes #{record.number}",
        "",
        *warning,
        "## Summary",
        sub.get("summary", "").strip(),
        "",
        *sections,
        "## Verification",
        *([record.evidence, ""] if record.evidence else []),
        sub.get("verification", "").strip(),
        "",
        "## Changes",
        "```",
        stat,
        "```",
        "",
        "---",
        f"_Prepared with an AI coding agent.{opener}_",
    ])


def choose_branch(gh: GitHubClient, target: str, number: int) -> str:
    base = f"agent/issue-{number}"
    branch, n = base, 1
    while gh.branch_exists(target, branch):
        n += 1
        branch = f"{base}-{n}"
    return branch


def publish(run_dir: Path, gh: GitHubClient, draft: bool = True, force: bool = False) -> str:
    """Commit, push and open a pull request for a finished run. Returns the PR URL."""
    gh.require_token()
    record = RunRecord.load(run_dir)
    repo = run_dir / "repo"
    if record.pr_url:
        raise GitHubError(f"already published: {record.pr_url}")
    if record.status in ("pending", "interrupted"):
        # Not even --force: the working copy may be half-edited, and no check ran on it.
        raise GitHubError(f"the run was {record.status.replace('pending', 'never finished')}; "
                          "re-run the issue instead of publishing it")
    if record.status != "submitted" and not force:
        raise GitHubError(f"run ended with status '{record.status}', not 'submitted' (use --force to publish anyway)")
    tree = workspace.candidate_tree(repo)
    status = record.status_of_checks
    if status == PASS and tree != record.verified_tree:
        # Edited after the checks ran (or no tree was recorded): what would be pushed is unverified.
        status = ERROR
        record.problems = [*record.problems, "the working copy changed after verification, so this exact "
                           "change was not verified"]
        record.checks_status, record.checks_passed = status, False
    if status != PASS:
        problems = "; ".join(record.problems) or "see verification.json and review.json"
        if not force:
            raise GitHubError(f"the checks did not pass (status: {status}: {problems}). "
                              "Use --force to publish anyway as an unverified draft")
        if not draft:
            raise GitHubError(f"the checks did not pass (status: {status}), so the PR can only be opened as a draft")
    stat = workspace.diff_stat(repo, tree)
    if not stat:
        raise GitHubError("the run produced no changes")

    user = gh.get_user()
    login = user["login"]
    identity = (user.get("name") or login, f"{user['id']}+{login}@users.noreply.github.com")
    upstream = gh.get_repo(record.repo)
    target = gh.push_target(upstream, login)
    branch = choose_branch(gh, target, record.number)

    body = pr_body(record, stat, login)
    (run_dir / "pr_body.md").write_text(body, encoding="utf-8")
    sub = record.submission or {}
    message = f"{pr_title(record)}\n\n{sub.get('summary', '').strip()}\n\nFixes {record.repo}#{record.number}"
    workspace.commit_branch(repo, branch, message, identity, tree=tree)
    workspace.push(repo, gh.git_url(target), branch, auth=gh.git_auth_env())

    head = branch if target == upstream["full_name"] else f"{target.split('/')[0]}:{branch}"
    pr = gh.create_pull(record.repo, head, record.base_branch, pr_title(record), body, draft=draft)
    record.branch, record.pr_url = branch, pr["html_url"]
    record.save(run_dir)
    return record.pr_url
