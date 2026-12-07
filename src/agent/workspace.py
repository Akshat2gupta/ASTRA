"""Per-run working copy of the target repository, and the resulting patch.

The working copy (run_dir/repo) is mounted into the sandbox together with its
.git, which the agent can rewrite: move HEAD, add hooks, set core.fsmonitor or
url.*.insteadOf. So the host never runs git against that .git. Right after the
copy or clone, before the agent starts, it is snapshotted to run_dir/git, which
is outside the sandbox, and the baseline commit is pinned there as
refs/agent/baseline. Diffs, the candidate tree, verification checkouts, commits
and pushes all use that trusted git dir, with the working copy as its work tree
and a throwaway index, so the agent's own index and history are never touched.

The "candidate tree" is exactly what would be published: every file in the
working copy that git would track. Verification checks out that tree, and
publishing commits that same tree.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

IGNORE = shutil.ignore_patterns(".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache")
_AGENT_ID = ("coding-agent", "coding-agent@localhost")
BASELINE_REF = "refs/agent/baseline"


def _git(repo: Path | None, *args: str, identity: tuple[str, str] = _AGENT_ID, pre: list[str] | None = None,
         env: dict[str, str] | None = None, input: str | None = None) -> str:
    argv = ["git", "-c", f"user.name={identity[0]}", "-c", f"user.email={identity[1]}", *(pre or []), *args]
    proc = subprocess.run(argv, cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          input=input, stdin=None if input is not None else subprocess.DEVNULL,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})})
    if proc.returncode != 0:
        # Only stderr, never argv or env: `env` may carry an auth header.
        raise RuntimeError(f"git {next((a for a in args if not a.startswith('-')), '')} failed: {proc.stderr.strip()}")
    return proc.stdout


def trusted_dir(repo: Path) -> Path:
    return repo.parent / "git"


def _tgit(repo: Path, *args: str, work_tree: Path | None = None, index: Path | None = None, **kw) -> str:
    """git with the trusted git dir; the work tree defaults to the agent's working copy."""
    loc = [f"--git-dir={trusted_dir(repo)}", f"--work-tree={work_tree or repo}"]
    env = {"GIT_INDEX_FILE": str(index)} if index else None
    return _git(None, *args, pre=[*kw.pop("pre", []), *loc], env=env, **kw)


# Build artifacts that must never show up in the agent's diff. Written to
# .git/info/exclude, so the repo's own .gitignore stays untouched.
EXCLUDE = ["__pycache__/", "*.py[cod]", ".pytest_cache/", ".mypy_cache/", ".ruff_cache/", "*.egg-info/",
           ".tox/", ".coverage", "node_modules/", "target/", ".venv/"]


def _exclude_artifacts(repo: Path) -> None:
    info = repo / ".git" / "info"
    info.mkdir(parents=True, exist_ok=True)
    with (info / "exclude").open("a", encoding="utf-8") as f:
        f.write("\n# coding-agent\n" + "\n".join(EXCLUDE) + "\n")


def _pin_baseline(repo: Path) -> None:
    """Snapshot repo/.git to the trusted dir and pin HEAD as the baseline. Call before the agent runs."""
    shutil.copytree(repo / ".git", trusted_dir(repo), symlinks=True)
    _git(None, f"--git-dir={trusted_dir(repo)}", "update-ref", BASELINE_REF, "HEAD")


def prepare_local(source: Path, run_dir: Path) -> Path:
    """Copy a local repo into the run directory and commit a baseline.

    The agent never touches the original. Uncommitted changes in the source are
    part of the baseline, so the final diff contains only the agent's edits.
    """
    repo = run_dir / "repo"
    shutil.copytree(source, repo, ignore=IGNORE)
    if (repo / ".git").is_file():
        # A worktree or submodule: its .git points at the original's git dir, which must not be written to.
        (repo / ".git").unlink()
    if not (repo / ".git").exists():
        _git(repo, "init", "-q")
    _exclude_artifacts(repo)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "--no-verify", "-m", "coding-agent baseline")
    _pin_baseline(repo)
    return repo


def clone(url: str, run_dir: Path, branch: str, auth: dict[str, str] | None = None) -> Path:
    """Clone a remote repo; HEAD is the baseline.

    A blobless partial clone keeps full commit history (so pushing to a fork
    never hits shallow-clone errors) while downloading file contents lazily.
    """
    repo = run_dir / "repo"
    run_dir.mkdir(parents=True, exist_ok=True)
    # No CRLF conversion (Git for Windows defaults to it): the files must be byte-for-byte what
    # upstream has, both for the Linux sandbox and so a commit never rewrites line endings.
    _git(None, "clone", "-q", "-c", "core.autocrlf=false", "--filter=blob:none", "--branch", branch,
         "--single-branch", url, str(repo), env=auth)
    _exclude_artifacts(repo)
    _pin_baseline(repo)
    return repo


# -- the candidate tree ------------------------------------------------------

def candidate_tree(repo: Path) -> str:
    """Hash the working copy into a tree object in the trusted git dir. Returns the tree id."""
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"
        _tgit(repo, "read-tree", BASELINE_REF, index=index)
        _tgit(repo, "add", "-A", index=index)
        return _tgit(repo, "write-tree", index=index).strip()


def _diff(repo: Path, tree: str | None, *args: str) -> str:
    return _tgit(repo, "diff", "--no-ext-diff", "--no-textconv", "--no-renames", *args,
                 BASELINE_REF, tree or candidate_tree(repo))


def diff(repo: Path, tree: str | None = None) -> str:
    return _diff(repo, tree, "--binary")


def diff_stat(repo: Path, tree: str | None = None) -> str:
    return _diff(repo, tree, "--stat").strip()


def changed_files(repo: Path, tree: str | None = None) -> list[str]:
    return [line for line in _diff(repo, tree, "--name-only").splitlines() if line]


def tree_files(repo: Path, tree: str) -> set[str]:
    return set(_tgit(repo, "ls-tree", "-r", "--name-only", "-z", tree).split("\0")) - {""}


def with_baseline_paths(repo: Path, tree: str, paths: list[str]) -> str:
    """`tree` with `paths` as they are at baseline (deleted if they didn't exist then)."""
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"
        _tgit(repo, "read-tree", tree, index=index)
        lines = []
        for path in paths:
            entry = _tgit(repo, "ls-tree", "-z", BASELINE_REF, "--", path).rstrip("\0")
            if entry:
                meta, name = entry.split("\t", 1)
                mode, _, sha = meta.split()
                lines.append(f"{mode} {sha}\t{name}")
            else:
                lines.append(f"0 {'0' * 40}\t{path}")
        if lines:
            _tgit(repo, "update-index", "-z", "--index-info", index=index, input="\0".join(lines) + "\0")
        return _tgit(repo, "write-tree", index=index).strip()


def baseline_tree(repo: Path) -> str:
    return _tgit(repo, "rev-parse", f"{BASELINE_REF}^{{tree}}").strip()


def checkout(repo: Path, tree: str, dest: Path) -> None:
    """Write `tree` into a fresh directory `dest` (no .git), for verification."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"
        _tgit(repo, "read-tree", tree, index=index, work_tree=dest)
        _tgit(repo, "checkout-index", "-a", "-f", index=index, work_tree=dest)


# -- build artifacts -----------------------------------------------------------

# Ignored paths that are caches or bulky intermediates rather than things the code needs at run time.
_OVERLAY_SKIP = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox",
                 "node_modules", ".venv", "venv", "build", "dist", ".eggs", "htmlcov"}
OVERLAY_MAX_BYTES = 1_500_000_000


def snapshot_ignored(repo: Path, dest: Path, max_bytes: int = OVERLAY_MAX_BYTES) -> list[str]:
    """Copy the ignored files the environment build left in the repo (compiled extensions,
    *.egg-info, generated _version.py) to `dest`. Call after setup, before the agent runs.

    Verification checks out only tracked files, so without these a fresh checkout of a
    package with C extensions, or with a version file generated at install time, can't
    even be imported. Returns the copied paths; stops at `max_bytes`.
    """
    listing = _tgit(repo, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory")
    copied, total = [], 0
    for rel in sorted(p for p in listing.split("\0") if p):
        parts = rel.rstrip("/").split("/")
        if any(part in _OVERLAY_SKIP for part in parts) or rel.endswith((".pyc", ".pyo")):
            continue
        src = repo / rel.rstrip("/")
        files = [src] if src.is_file() else [f for f in src.rglob("*") if f.is_file()] if src.is_dir() else []
        size = sum(f.stat().st_size for f in files if not f.is_symlink())
        if total + size > max_bytes:
            break
        target = dest / rel.rstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, target, symlinks=True, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, target, follow_symlinks=False)
        copied.append(rel)
        total += size
    return copied


def apply_overlay(overlay: Path, dest: Path) -> None:
    """Copy the snapshotted artifacts into a verification checkout, never replacing a checked-out file."""
    for src in overlay.rglob("*"):
        target = dest / src.relative_to(overlay)
        if src.is_dir() and not src.is_symlink():
            target.mkdir(parents=True, exist_ok=True)
        elif not target.exists() and not target.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target, follow_symlinks=False)


# -- publishing --------------------------------------------------------------

def commit_branch(repo: Path, branch: str, message: str, identity: tuple[str, str], tree: str | None = None) -> str:
    """Commit the candidate tree on top of the baseline as `branch`, in the trusted git dir. Returns the sha."""
    tree = tree or candidate_tree(repo)
    sha = _tgit(repo, "commit-tree", tree, "-p", BASELINE_REF, "-m", message, identity=identity).strip()
    _tgit(repo, "update-ref", f"refs/heads/{branch}", sha)
    return sha


def push(repo: Path, url: str, branch: str, auth: dict[str, str] | None = None) -> None:
    # Push to an explicit URL, from the trusted git dir, so neither the agent's
    # .git/config (insteadOf, hooks) nor stored credentials are involved.
    _git(None, f"--git-dir={trusted_dir(repo)}", "push", "-q", url,
         f"refs/heads/{branch}:refs/heads/{branch}", env=auth)
