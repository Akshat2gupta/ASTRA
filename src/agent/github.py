"""GitHub REST API client: issues in, forks/branches/pull requests out.

The token is used only by this process (API calls and git push). It is never
written into the repository or exposed inside the sandbox.
"""

from __future__ import annotations

import base64
import os
import re
import time
from dataclasses import dataclass, field

import httpx

API = "https://api.github.com"
GIT_BASE = "https://github.com"
SKIP_LABELS = {"wontfix", "invalid", "duplicate", "question", "discussion"}

_ISSUE_URL = re.compile(r"^https?://github\.com/([^/]+)/([^/]+)/issues/(\d+)/?(?:[#?].*)?$")


class GitHubError(RuntimeError):
    pass


@dataclass
class IssueRef:
    owner: str
    repo: str
    number: int

    @property
    def full_repo(self) -> str:
        return f"{self.owner}/{self.repo}"


@dataclass
class Issue:
    ref: IssueRef
    title: str
    body: str
    state: str
    labels: list[str]
    url: str
    author: str
    is_pull_request: bool = False
    comments: list[dict] = field(default_factory=list)  # {"author", "body"}
    open_linked_prs: list[str] = field(default_factory=list)  # PR URLs


def parse_issue_url(url: str) -> IssueRef:
    m = _ISSUE_URL.match(url.strip())
    if not m:
        raise ValueError(f"not a GitHub issue URL: {url}")
    return IssueRef(m.group(1), m.group(2).removesuffix(".git"), int(m.group(3)))


def triage(issue: Issue) -> list[str]:
    """Reasons not to work on this issue. Empty means go ahead."""
    reasons = []
    if issue.is_pull_request:
        reasons.append("this is a pull request, not an issue")
    if issue.state != "open":
        reasons.append(f"issue is {issue.state}")
    skip = SKIP_LABELS & {label.lower() for label in issue.labels}
    if skip:
        reasons.append(f"labeled {', '.join(sorted(skip))}")
    if issue.open_linked_prs:
        reasons.append(f"already has open PRs: {', '.join(issue.open_linked_prs)}")
    if len((issue.title + issue.body).strip()) < 30:
        reasons.append("issue description is too short to act on")
    return reasons


class GitHubClient:
    def __init__(self, token: str | None = None, api: str = API, git_base: str = GIT_BASE,
                 transport: httpx.BaseTransport | None = None):
        self.token = token if token is not None else os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        self.git_base = git_base.rstrip("/")
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self.http = httpx.Client(base_url=api, headers=headers, timeout=30, transport=transport)

    # -- low level -----------------------------------------------------------

    def _request(self, method: str, path: str, ok: tuple[int, ...] = (200, 201), **kw) -> httpx.Response:
        resp = self.http.request(method, path, **kw)
        if resp.status_code not in ok:
            try:
                message = resp.json().get("message", resp.text)
            except ValueError:
                message = resp.text
            raise GitHubError(f"{method} {path} -> {resp.status_code}: {message}")
        return resp

    def _paginate(self, path: str, limit: int = 300) -> list[dict]:
        items, page = [], 1
        while len(items) < limit:
            batch = self._request("GET", path, params={"per_page": 100, "page": page}).json()
            items += batch
            if len(batch) < 100:
                break
            page += 1
        return items[:limit]

    def require_token(self) -> None:
        if not self.token:
            raise GitHubError("set GITHUB_TOKEN (needs repo contents + pull request write access)")

    # -- reading -------------------------------------------------------------

    def get_issue(self, ref: IssueRef, max_comments: int = 50) -> Issue:
        base = f"/repos/{ref.full_repo}/issues/{ref.number}"
        data = self._request("GET", base).json()
        comments = [
            {"author": c["user"]["login"], "body": c.get("body") or ""}
            for c in self._paginate(f"{base}/comments", limit=max_comments)
        ]
        return Issue(
            ref=ref,
            title=data["title"],
            body=data.get("body") or "",
            state=data["state"],
            labels=[label["name"] for label in data.get("labels", [])],
            url=data["html_url"],
            author=data["user"]["login"],
            is_pull_request="pull_request" in data,
            comments=comments,
            open_linked_prs=self._open_linked_prs(base),
        )

    def _open_linked_prs(self, issue_path: str) -> list[str]:
        prs = []
        for event in self._paginate(f"{issue_path}/timeline"):
            source = (event.get("source") or {}).get("issue") or {}
            if event.get("event") == "cross-referenced" and "pull_request" in source and source.get("state") == "open":
                prs.append(source["html_url"])
        return sorted(set(prs))

    def get_repo(self, full_repo: str) -> dict:
        return self._request("GET", f"/repos/{full_repo}").json()

    def get_user(self) -> dict:
        self.require_token()
        return self._request("GET", "/user").json()

    def branch_exists(self, full_repo: str, branch: str) -> bool:
        resp = self._request("GET", f"/repos/{full_repo}/branches/{branch}", ok=(200, 404))
        return resp.status_code == 200

    # -- writing -------------------------------------------------------------

    def push_target(self, upstream: dict, login: str) -> str:
        """Repo to push the branch to: upstream if we may push there, else our fork."""
        if (upstream.get("permissions") or {}).get("push"):
            return upstream["full_name"]
        return self.ensure_fork(upstream["full_name"], login)

    def ensure_fork(self, full_repo: str, login: str, wait_s: int = 120) -> str:
        repo_name = full_repo.split("/")[1]
        existing = self._request("GET", f"/repos/{login}/{repo_name}", ok=(200, 404))
        if existing.status_code == 200 and (existing.json().get("parent") or {}).get("full_name") == full_repo:
            return existing.json()["full_name"]
        fork = self._request("POST", f"/repos/{full_repo}/forks", ok=(202,)).json()["full_name"]
        # Forking is asynchronous; wait until the fork can be read.
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if self._request("GET", f"/repos/{fork}", ok=(200, 404)).status_code == 200:
                return fork
            time.sleep(3)
        raise GitHubError(f"fork {fork} was not ready after {wait_s}s")

    def create_pull(self, full_repo: str, head: str, base: str, title: str, body: str, draft: bool = True) -> dict:
        return self._request("POST", f"/repos/{full_repo}/pulls", json={
            "title": title, "head": head, "base": base, "body": body, "draft": draft,
            "maintainer_can_modify": True,
        }).json()

    # -- git transport -------------------------------------------------------

    def git_url(self, full_repo: str) -> str:
        return f"{self.git_base}/{full_repo}.git"

    def git_auth_env(self) -> dict[str, str]:
        """Environment that authenticates one git command without storing the token.

        Passed as environment rather than `-c` arguments, so the header doesn't show
        up in process listings; git (2.31+) reads GIT_CONFIG_* as command-scoped config.
        """
        if not self.token:
            return {}
        basic = base64.b64encode(f"x-access-token:{self.token}".encode()).decode()
        return {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.extraHeader",
                "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}"}
