"""Where the agent's commands run.

The repo lives in a host work directory. File tools edit it directly (with path
checks); shell commands run inside a Docker container that mounts only that
directory. LocalSandbox runs commands on the host and exists for development
when Docker is unavailable.

Verification never reuses the agent's sandbox. After setup (dependencies
installed, before the agent runs) the environment is frozen; each verification
checkout gets a fresh sandbox spawned from that frozen environment.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecResult:
    exit_code: int
    output: str
    timed_out: bool = False


class Sandbox:
    def __init__(self, workdir: Path):
        self.workdir = workdir.resolve()
        self.results_dir: Path | None = None  # set on spawned sandboxes: where test reports go

    def resolve(self, path: str) -> Path:
        """Map a repo-relative path to the host, refusing anything outside workdir."""
        p = (self.workdir / path).resolve()
        if p != self.workdir and self.workdir not in p.parents:
            raise ValueError(f"path escapes the repository: {path}")
        return p

    def exec(self, command: str, timeout: int) -> ExecResult:
        raise NotImplementedError

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def disable_network(self) -> None:
        """Called after setup: the agent and verification don't get network access."""

    def freeze(self, env_dirs: list[str]) -> None:
        """Snapshot the prepared environment, including dependency dirs inside the repo (node_modules)."""

    def spawn(self, workdir: Path, results_dir: Path) -> "Sandbox":
        """A new sandbox for `workdir`, started from the frozen environment, with no network."""
        raise NotImplementedError

    def restore_env(self) -> None:
        """Copy the frozen dependency dirs into this (spawned) sandbox's workdir."""

    def visible_workdir(self) -> str:
        """The workdir as commands in this sandbox see it."""
        return self.workdir.as_posix()

    def results_path(self, name: str) -> str:
        """Path of a report file as commands in this sandbox see it."""
        assert self.results_dir is not None, "only spawned sandboxes have a results dir"
        return (self.results_dir / name).as_posix()

    def __enter__(self) -> "Sandbox":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|SESSION", re.IGNORECASE)
_SECRET_PREFIX = ("ANTHROPIC_", "OPENAI_", "GITHUB_", "GH_", "AWS_", "AZURE_", "GOOGLE_", "GCP_", "GIT_CONFIG_")


def scrubbed_env() -> dict[str, str]:
    """The host environment without credentials, for commands the agent controls."""
    return {k: v for k, v in os.environ.items()
            if not _SECRET_NAME.search(k) and not k.upper().startswith(_SECRET_PREFIX)}


def _run(argv: list[str], timeout: int, cwd: Path | None = None, env: dict[str, str] | None = None) -> ExecResult:
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace")
        return ExecResult(exit_code=124, output=out, timed_out=True)
    return ExecResult(proc.returncode, proc.stdout.decode("utf-8", "replace"))


class DockerSandbox(Sandbox):
    MOUNT = "/workspace"

    RESULTS = "/results"
    ENV_DIR = "/opt/agent-env"

    def __init__(self, workdir: Path, image: str, network: bool = True, results_dir: Path | None = None,
                 mount: str = MOUNT, prelude: str = "", init: tuple[str, ...] = ()):
        """`mount` is where the repo appears in the container. Prebuilt environments
        (SWE-bench images) expect it where they installed it, e.g. /testbed. `prelude`
        is prepended to every command (e.g. activating a conda env); `init` commands
        run once after the container starts."""
        super().__init__(workdir)
        self.image = image
        self.network = network
        # Absolute, like workdir: `docker run -v` reads a relative path as a named volume.
        self.results_dir = results_dir.resolve() if results_dir else None
        self.mount, self.prelude, self.init = mount, prelude, tuple(init)
        self.name = f"coding-agent-{uuid.uuid4().hex[:10]}"
        self.frozen_image: str | None = None  # owned by this sandbox, removed in stop()

    # Docker's default capabilities minus raw sockets, mknod, chroot, setfcap, ...: enough for
    # package installs and test suites running as root inside the container, and no more.
    CAPS = ["CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "SETUID", "SETGID", "KILL"]

    def start(self) -> None:
        argv = [
            "docker", "run", "-d", "--rm", "--name", self.name,
            "-v", f"{self.workdir}:{self.mount}", "-w", self.mount,
            *(["-v", f"{self.results_dir}:{self.RESULTS}"] if self.results_dir else []),
            "--memory", "4g", "--pids-limit", "512",
            "--cap-drop", "ALL", *[a for cap in self.CAPS for a in ("--cap-add", cap)],
            "--security-opt", "no-new-privileges",
        ]
        if not self.network:
            argv += ["--network", "none"]
        argv += [self.image, "sleep", "infinity"]
        res = _run(argv, timeout=300)
        if res.exit_code != 0:
            raise RuntimeError(f"failed to start container: {res.output.strip()}")
        for command in self.init:
            res = self.exec(command, timeout=300)
            if res.exit_code != 0:
                raise RuntimeError(f"sandbox init command failed ({command}): {res.output[-500:].strip()}")

    def exec(self, command: str, timeout: int) -> ExecResult:
        # `timeout` inside the container kills the process tree; the host-side
        # timeout is a backstop in case docker itself hangs.
        argv = ["docker", "exec", "-w", self.mount, self.name,
                "timeout", "-k", "5", str(timeout), "bash", "-lc", self.prelude + command]
        res = _run(argv, timeout=timeout + 15)
        if res.exit_code == 124:
            res.timed_out = True
        return res

    def disable_network(self) -> None:
        """Cut the running container off the network. Nothing inside it can reconnect:
        that needs the Docker daemon, which isn't reachable from the container."""
        if not self.network:
            return
        res = _run(["docker", "network", "disconnect", "-f", "bridge", self.name], timeout=60)
        check = _run(["docker", "inspect", "-f", "{{len .NetworkSettings.Networks}}", self.name], timeout=60)
        if res.exit_code != 0 or check.output.strip() != "0":
            raise RuntimeError(f"could not disable the sandbox's network: {(res.output + check.output).strip()}")
        self.network = False

    def stop(self) -> None:
        _run(["docker", "rm", "-f", self.name], timeout=60)
        if self.frozen_image:
            _run(["docker", "rmi", "-f", self.frozen_image], timeout=120)

    def freeze(self, env_dirs: list[str]) -> None:
        for d in env_dirs:
            self.exec(f"if [ -d {d} ]; then mkdir -p {self.ENV_DIR} && cp -a {d} {self.ENV_DIR}/; fi", timeout=900)
        tag = f"{self.name}-env"
        res = _run(["docker", "commit", self.name, tag], timeout=900)
        if res.exit_code != 0:
            raise RuntimeError(f"failed to snapshot the environment: {res.output.strip()}")
        self.frozen_image = tag

    def spawn(self, workdir: Path, results_dir: Path) -> "DockerSandbox":
        return DockerSandbox(workdir, self.frozen_image or self.image, network=False, results_dir=results_dir,
                             mount=self.mount, prelude=self.prelude, init=self.init)

    def results_path(self, name: str) -> str:
        return f"{self.RESULTS}/{name}"

    def visible_workdir(self) -> str:
        return self.mount

    def restore_env(self) -> None:
        res = self.exec(f"if [ -d {self.ENV_DIR} ]; then cp -a {self.ENV_DIR}/. {self.mount}/; fi", timeout=900)
        if res.exit_code != 0:
            raise RuntimeError(f"failed to restore dependencies: {res.output[-500:]}")


def find_bash() -> str | None:
    """bash for running commands on the host. On Windows, System32\\bash.exe and the
    WindowsApps alias are WSL launchers: they run in the default WSL distro (with
    Docker Desktop, often one without /bin/bash), not on this filesystem. Prefer
    Git Bash, found next to git."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent  # <Git>\cmd\git.exe or <Git>\bin\git.exe
        for candidate in (root / "bin" / "bash.exe", root / "usr" / "bin" / "bash.exe"):
            if candidate.is_file():
                return str(candidate)
    for d in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(d) / "bash.exe"
        lowered = str(candidate).lower()
        if candidate.is_file() and "system32" not in lowered and "windowsapps" not in lowered:
            return str(candidate)
    return None


class LocalSandbox(Sandbox):
    """Runs commands directly on the host. No isolation: development only.

    Commands get the host environment minus credentials, but they can still read
    any file the user can (including a .env file), so never use it on untrusted issues.
    """

    def __init__(self, workdir: Path):
        super().__init__(workdir)
        bash = find_bash()
        if not bash:
            raise RuntimeError("bash not found on PATH")
        self.bash = bash

    def exec(self, command: str, timeout: int) -> ExecResult:
        return _run([self.bash, "-c", command], timeout=timeout, cwd=self.workdir, env=scrubbed_env())

    def freeze(self, env_dirs: list[str]) -> None:
        # Copied out of the working copy now, before the agent can modify them.
        self._env = self.workdir.parent / "env"
        for d in env_dirs:
            if (self.workdir / d).is_dir():
                shutil.copytree(self.workdir / d, self._env / d, symlinks=True, dirs_exist_ok=True)

    def spawn(self, workdir: Path, results_dir: Path) -> "LocalSandbox":
        sb = LocalSandbox(workdir)
        sb.results_dir = results_dir.resolve()
        sb._env = getattr(self, "_env", None)
        return sb

    def restore_env(self) -> None:
        env = getattr(self, "_env", None)
        if env and env.is_dir():
            shutil.copytree(env, self.workdir, symlinks=True, dirs_exist_ok=True)
