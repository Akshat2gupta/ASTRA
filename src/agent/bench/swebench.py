"""Per-instance environments: SWE-bench's prebuilt Docker images.

Each image has the repo at /testbed, checked out at the instance's base commit,
with its dependencies installed into the conda env `testbed` (editable, so the
installed package points at /testbed). The agent's working copy is copied out
of the image and mounted back at /testbed, so the image's environment runs the
agent's code.
"""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from .. import workspace
from .dataset import Instance

IMAGE_TEMPLATE = "swebench/sweb.eval.x86_64.{id}:latest"
TESTBED = "/testbed"
PRELUDE = "source /opt/miniconda3/bin/activate testbed >/dev/null 2>&1 && "
# The mounted repo is owned by another user as far as git in the container can tell.
INIT = ("git config --global --add safe.directory '*'",)


@dataclass
class RepoSpec:
    test_cmd: str | None  # trusted command the agent and verification use
    verify: bool  # whether our runner can read per-test results for it


def image_for(instance_id: str, template: str = IMAGE_TEMPLATE) -> str:
    # Docker repository names can't contain "__"; SWE-bench encodes it as _1776_.
    return template.format(id=instance_id.replace("__", "_1776_").lower())


def spec_for(inst: Instance) -> RepoSpec:
    """How to run tests for this repo. The full suite is never run: on these repos it takes hours."""
    if inst.repo == "django/django":
        return RepoSpec("python tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1", True)
    if inst.repo == "sympy/sympy":
        # sympy's own runner prints results in a format we don't parse: the agent can use it, but
        # verification can't, so this repo relies on the review alone.
        return RepoSpec("python bin/test -C --verbose", False)
    return RepoSpec("python -m pytest -rA -p no:cacheprovider", True)


def task_for(inst: Instance, hints: bool = False) -> str:
    text = [f"Resolve this GitHub issue in the {inst.repo} repository.", "", "<issue>",
            inst.problem_statement.strip(), "</issue>"]
    if hints and inst.hints_text.strip():
        text += ["", "<comment author=\"maintainers\">", inst.hints_text.strip(), "</comment>"]
    return "\n".join(text)


def _docker(*args: str, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)


def docker_ready() -> str | None:
    """None if the Docker daemon answers, else why not."""
    try:
        res = _docker("info", "--format", "{{.ServerVersion}}", timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"docker is not available: {e}"
    return None if res.returncode == 0 else (res.stderr.strip() or "the Docker daemon is not running")


def ensure_image(image: str, timeout: int = 3600) -> None:
    if _docker("image", "inspect", image, timeout=60).returncode == 0:
        return
    res = _docker("pull", image, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"could not pull {image}: {res.stderr.strip()[-500:]}")


def remove_image(image: str) -> None:
    _docker("rmi", "-f", image, timeout=300)


def prepare_repo(inst: Instance, image: str, run_dir: Path) -> Path:
    """Copy /testbed out of the image into run_dir/repo, as a working copy with a pinned baseline."""
    staging = run_dir / "testbed"
    name = f"coding-agent-cp-{uuid.uuid4().hex[:10]}"
    res = _docker("create", "--name", name, image, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"could not create a container from {image}: {res.stderr.strip()[-500:]}")
    try:
        res = _docker("cp", f"{name}:{TESTBED}", str(staging), timeout=1800)
        if res.returncode != 0:
            raise RuntimeError(f"could not copy {TESTBED} out of {image}: {res.stderr.strip()[-500:]}")
    finally:
        _docker("rm", "-f", name, timeout=120)
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=staging, capture_output=True, text=True).stdout.strip()
        if head != inst.base_commit:
            raise RuntimeError(f"{image} is at {head or 'no commit'}, expected base commit {inst.base_commit}")
        # Keep bytes and modes exactly as they are in the Linux image.
        for key, value in (("core.autocrlf", "false"), ("core.filemode", "false"), ("core.symlinks", "true")):
            subprocess.run(["git", "config", key, value], cwd=staging, check=True, capture_output=True)
        return workspace.prepare_local(staging, run_dir)
    finally:
        from .runner import _rmtree
        _rmtree(staging)
