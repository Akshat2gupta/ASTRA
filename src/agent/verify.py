"""Environment setup, baseline tests, and independent checks on the agent's patch.

Nothing here trusts the agent. Test commands come from project detection or the
operator's --test-cmd; the agent only names its regression tests ("selectors"),
which are validated and quoted (see runners.py). Every check runs in a fresh
checkout of the exact tree that would be published (see workspace.py), in a new
sandbox spawned from the environment frozen before the agent started:

  1. the selected tests pass with the patch, and at least one of them really ran;
  2. they fail with only the patch's test changes applied (source changes
     reverted), so they really reproduce the bug;
  3. the full suite has no failures that weren't failing at baseline, and no
     test that passed at baseline has disappeared or become skipped.

Changes to test configuration are allowed but never pass on their own: they are
flagged and need an independent review.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import workspace
from .runners import FAILED, PASSED, SKIPPED, Runner, runner_for
from .sandbox import Sandbox
from .status import ERROR, FAIL, PASS

SETUP_TIMEOUT_S = 900
SUITE_TIMEOUT_S = 900

_TEST_PATH = re.compile(
    r"(^|/)(tests?|spec|__tests__)/"
    r"|(^|/)test_[^/]*\.py$|_test\.(py|go)$|(^|/)conftest\.py$"
    r"|\.(test|spec)\.[cm]?[jt]sx?$"
)
# Files that change how tests are collected or run. Editing them can be a legitimate
# part of a fix, but it can also switch tests off, so it always needs a review.
_TEST_CONFIG = re.compile(
    r"(^|/)(conftest\.py|pytest\.ini|tox\.ini|setup\.cfg|pyproject\.toml|noxfile\.py|package\.json"
    r"|(jest|vitest|vite|karma|playwright)\.config\.[cm]?[jt]s|\.mocharc(\.[a-z]+)?|Cargo\.toml|Makefile)$"
    r"|(^|/)\.cargo/config(\.toml)?$|(^|/)\.github/workflows/"
)


@dataclass
class Project:
    kind: str  # python | node | go | rust | unknown
    install: list[str] = field(default_factory=list)
    test: str | None = None
    env_dirs: list[str] = field(default_factory=list)  # dependency dirs inside the repo, e.g. node_modules
    runner_hint: str | None = None  # the test runner behind `npm test`: jest | vitest


@dataclass
class TestRun:
    command: str
    exit_code: int
    results: dict[str, str] | None  # test id -> passed | failed | skipped; None if unreadable
    timed_out: bool = False
    tail: str = ""

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def ids(self, status: str) -> list[str]:
        return sorted(t for t, s in (self.results or {}).items() if s == status)

    @property
    def failed(self) -> list[str]:
        return self.ids(FAILED)


@dataclass
class Setup:
    project: Project
    install_ok: bool
    install_log: str
    baseline: TestRun | None
    runner: Runner | None = None
    suite: bool = True  # False: only the agent's selected tests are checked (big suites, benchmarks)
    overlay: Path | None = None  # ignored build artifacts copied into every verification checkout

    def describe(self) -> str:
        lines = [f"Project type: {self.project.kind}"]
        if self.project.install:
            state = "succeeded" if self.install_ok else "FAILED (see the end of its output below)"
            lines.append(f"Dependency install ({' && '.join(self.project.install)}) {state}.")
            if not self.install_ok:
                lines.append(self.install_log[-1500:])
        if self.runner is None:
            lines.append("No test command was detected, so your fix cannot be verified automatically. "
                         "Find out how this project runs its tests.")
        else:
            cmd = self.runner.command
            lines.append(f"Test command: `{cmd}`. This is the command verification uses. Run tests with exactly "
                         f"this command, adding selectors to run specific tests: `{cmd} <selector>`, where a "
                         f"selector is {self.runner.selector_help}. Don't invent a different invocation"
                         + (" (for example bare `pytest`, which can fail to import the project)."
                            if self.runner.kind == "pytest" else "."))
        b = self.baseline
        if self.runner is not None and not self.suite:
            lines.append("Verification runs your selected tests (with and without your fix); "
                         "the full suite is not run, so also run the existing tests near your change yourself.")
        if b is None:
            pass
        elif b.passed:
            lines.append(f"Baseline: `{b.command}` passes before any changes.")
        else:
            lines.append(f"Baseline: the test suite exits {b.exit_code} BEFORE any changes"
                         + (" (timed out)" if b.timed_out else "") + ".")
            if b.failed:
                shown = b.failed[:30]
                more = f" (+{len(b.failed) - len(shown)} more)" if len(b.failed) > len(shown) else ""
                lines.append("Already failing (not your concern unless related to the task): "
                             + ", ".join(shown) + more)
        return "\n".join(lines)


def is_test_path(path: str) -> bool:
    return bool(_TEST_PATH.search(path.replace("\\", "/")))


def is_test_config(path: str) -> bool:
    return bool(_TEST_CONFIG.search(path.replace("\\", "/")))


_TEST_EXTRAS = ("test", "tests", "testing", "dev")


def test_extras(repo: Path) -> list[str]:
    """Extras of the project that hold its test dependencies, from pyproject.toml or setup.cfg."""
    declared: list[str] = []
    for name, header in (("pyproject.toml", r"\[project\.optional-dependencies\]"),
                         ("setup.cfg", r"\[options\.extras_require\]")):
        try:
            text = (repo / name).read_text(encoding="utf-8")
        except OSError:
            continue
        section = re.search(header + r"\s*\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
        if section:
            declared += re.findall(r"^[\"']?([A-Za-z0-9_.-]+)[\"']?\s*[=:]", section.group(1), re.M)
    return [e for e in _TEST_EXTRAS if e in declared]


def detect(repo: Path) -> Project:
    if any((repo / f).exists() for f in ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt",
                                          "pytest.ini", "tox.ini")) or list(repo.glob("test*/**/*.py")):
        install = []
        if (repo / "pyproject.toml").exists() or (repo / "setup.py").exists():
            # Test-only plugins (pytest-timeout, pytest-asyncio, ...) usually live in an extra, and
            # the repo's pytest config can refuse to start without them.
            extras = test_extras(repo)
            install.append(f"pip install -q -e '.[{','.join(extras)}]'" if extras else "pip install -q -e .")
        for req in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt", "dev-requirements.txt"):
            if (repo / req).exists():
                install.append(f"pip install -q -r {req}")
        install.append("pip install -q pytest")
        # No cache provider: keeps .pytest_cache out of the diff.
        return Project("python", install, "python -m pytest -q -rfE -p no:cacheprovider")
    if (repo / "package.json").exists():
        try:
            scripts = json.loads((repo / "package.json").read_text(encoding="utf-8")).get("scripts", {})
        except (ValueError, OSError):
            scripts = {}
        test = scripts.get("test", "")
        has_test = bool(test) and "no test specified" not in test
        install = ["npm ci" if (repo / "package-lock.json").exists() else "npm install"]
        hint = "vitest" if "vitest" in test else "jest" if re.search(r"\bjest\b|react-scripts test", test) else None
        return Project("node", install, "npm test --silent" if has_test else None, ["node_modules"], hint)
    if (repo / "go.mod").exists():
        return Project("go", ["go mod download"], "go test ./...")
    if (repo / "Cargo.toml").exists():
        return Project("rust", ["cargo fetch"], "cargo test")
    return Project("unknown")


# -- running tests in a clean checkout -----------------------------------------

def _run_tree(sandbox: Sandbox, repo: Path, tree: str, label: str, runner: Runner,
              commands: list[tuple[str, object]], overlay: Path | None = None) -> list[TestRun]:
    """Check out `tree` into a fresh dir, spawn a sandbox for it, and run each (name, command builder)."""
    root = repo.parent / "verify"
    root.mkdir(exist_ok=True)
    attempt = root / f"{len(list(root.iterdir())) + 1:02d}-{label}"
    # `reports` is writable by the tests (mounted into the sandbox); `logs` is host-only, so code
    # under test can't plant a symlink there that makes the host overwrite one of its own files.
    work, reports, logs = attempt / "tree", attempt / "reports", attempt / "logs"
    reports.mkdir(parents=True)
    logs.mkdir()
    workspace.checkout(repo, tree, work)
    if overlay is not None:
        workspace.apply_overlay(overlay, work)
    runs = []
    try:
        with sandbox.spawn(work, reports) as sb:
            sb.restore_env()
            for name, build in commands:
                command = build(sb.results_path(f"{name}.xml"))
                res = sb.exec(command, timeout=SUITE_TIMEOUT_S)
                (logs / f"{name}.log").write_text(res.output, encoding="utf-8")
                results = None if res.timed_out else runner.parse(res.output, reports / f"{name}.xml",
                                                                   sb.visible_workdir())
                runs.append(TestRun(command, res.exit_code, results, res.timed_out, res.output[-3000:]))
    finally:
        shutil.rmtree(work, ignore_errors=True)  # the reports and logs stay, for debugging
    return runs


def setup(sandbox: Sandbox, repo: Path, install: bool = True,
          test_cmd: str | None = None, install_cmds: list[str] | None = None, suite: bool = True) -> Setup:
    project = detect(repo)
    if install_cmds is not None:
        project.install = install_cmds
    if test_cmd:
        project.test = test_cmd
    if not install:
        project.install = []
    ok, log = True, ""
    for cmd in project.install:
        res = sandbox.exec(cmd, timeout=SETUP_TIMEOUT_S)
        log += f"$ {cmd}\n{res.output[-4000:]}\n"
        if res.exit_code != 0:
            ok = False
            break
    sandbox.freeze(project.env_dirs)
    overlay = repo.parent / "overlay"
    if overlay.exists():
        shutil.rmtree(overlay)
    overlay.mkdir()
    workspace.snapshot_ignored(repo, overlay)
    runner = runner_for(project.test, project.runner_hint) if project.test else None
    baseline = None
    if runner and suite:
        [baseline] = _run_tree(sandbox, repo, workspace.baseline_tree(repo), "baseline", runner,
                               [("suite", runner.suite)], overlay)
    return Setup(project, ok, log, baseline, runner, suite, overlay)


# -- checks on a submission ---------------------------------------------------

@dataclass
class Verification:
    tests: list[str]
    status: str = ERROR  # pass | fail | error; set by verify()
    tree: str | None = None  # the exact tree that was verified
    after: TestRun | None = None  # selected tests, with the patch
    before: TestRun | None = None  # selected tests, with the patch's source changes reverted
    suite: TestRun | None = None
    new_failures: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # the change is wrong
    errors: list[str] = field(default_factory=list)  # the check could not reach a verdict
    needs_review: list[str] = field(default_factory=list)  # passes only with an independent review
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == PASS

    def feedback(self) -> str:
        parts = ["Automatic verification of your submission failed:"]
        parts += [f"- {p}" for p in self.problems]
        parts += [f"- Could not verify: {e}" for e in self.errors]
        for label, run in (("Your selected tests with the fix", self.after),
                           ("Full test suite", self.suite if self.new_failures else None)):
            if run is not None and not run.passed:
                parts.append(f"\n{label} (`{run.command}`, exit {run.exit_code}), end of output:\n{run.tail[-2000:]}")
        parts.append("\nFix these problems, then call `submit` again.")
        return "\n".join(parts)

    def evidence(self) -> str:
        """Short markdown summary for the PR body and the reviewer."""
        lines = []
        selected = " ".join(f"`{t}`" for t in self.tests)
        if self.after is not None and self.after.passed and self.before is not None and not self.before.passed:
            lines.append(f"- Regression test(s) {selected} fail without the fix and pass with it "
                         "(run in a clean checkout of this exact patch).")
        elif self.after is not None and self.after.passed:
            lines.append(f"- Regression test(s) {selected} pass with the fix.")
        if self.suite is not None:
            if not self.new_failures:
                lines.append(f"- Full suite `{self.suite.command}`: no new failures.")
            else:
                lines.append(f"- Full suite `{self.suite.command}`: new failures: {', '.join(self.new_failures)}")
        lines += [f"- Needs review: {n}" for n in self.needs_review]
        lines += [f"- Note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {**asdict(self), "ok": self.ok}


def verify(sandbox: Sandbox, repo: Path, tests: list[str], setup_info: Setup | None) -> Verification:
    """Run every check. Never raises: an infrastructure failure becomes an ERROR verdict."""
    v = Verification(tests=list(tests) if isinstance(tests, list) else [])
    try:
        _verify(v, sandbox, repo, tests, setup_info)
    except Exception as e:  # sandbox died, git failed, ...: not a pass, and not the agent's fault either
        v.errors.append(f"verification crashed: {e!r}")
    v.status = FAIL if v.problems else ERROR if v.errors else PASS
    return v


def _timed_out(v: Verification, run: TestRun, label: str) -> bool:
    if run.timed_out:
        v.errors.append(f"{label} (`{run.command}`) timed out, so its result is unknown")
    return run.timed_out


def _unreadable(v: Verification, run: TestRun, label: str) -> bool:
    if run.results is None:
        v.errors.append(f"could not read per-test results of {label} (`{run.command}`, exit {run.exit_code}); "
                        "this test runner is not supported for verification, so the outcome is inconclusive")
    return run.results is None


def _verify(v: Verification, sandbox: Sandbox, repo: Path, tests: list[str], setup_info: Setup | None) -> None:
    v.tree = workspace.candidate_tree(repo)
    files = workspace.changed_files(repo, v.tree)
    source = [f for f in files if not is_test_path(f)]
    if not files:
        v.problems.append("The submission contains no changes to the repository.")
    if not source and files:
        v.problems.append("Only test files changed. The fix must change the code under test.")
    config = [f for f in files if is_test_config(f)]
    if config:
        v.needs_review.append("the patch changes test configuration (" + ", ".join(config) + "); "
                              "check that it doesn't disable, skip or weaken tests")

    runner = setup_info.runner if setup_info else None
    if runner is None:
        v.errors.append("there is no trusted test command (the project type was not detected); "
                        "the operator must pass --test-cmd")
        return
    in_tree = workspace.tree_files(repo, v.tree)
    exists = lambda p: p in in_tree or any(f.startswith(p + "/") for f in in_tree)  # noqa: E731
    selector_problems = runner.check_selectors(tests, exists)
    if selector_problems:
        v.problems += selector_problems
        return
    if not files:
        return

    overlay = setup_info.overlay
    commands = [("selected", lambda report: runner.selected(tests, report))]
    if setup_info.suite:
        commands.append(("suite", runner.suite))
    runs = _run_tree(sandbox, repo, v.tree, "after", runner, commands, overlay)
    v.after, v.suite = runs[0], runs[1] if setup_info.suite else None
    _check_selected_after(v, v.after)
    if source:
        before_tree = workspace.with_baseline_paths(repo, v.tree, source)
        [v.before] = _run_tree(sandbox, repo, before_tree, "before", runner,
                               [("selected", lambda report: runner.selected(tests, report))], overlay)
        _check_selected_before(v, v.before)
    if setup_info.suite:
        _compare_suite(v, setup_info.baseline, v.suite, files, runner)
    else:
        v.notes.append("the full test suite was not run (selected tests only)")


def _check_selected_after(v: Verification, run: TestRun) -> None:
    if _timed_out(v, run, "your selected tests") or _unreadable(v, run, "your selected tests"):
        return
    passed, failed, skipped = run.ids(PASSED), run.ids(FAILED), run.ids(SKIPPED)
    if failed or not run.passed:
        v.problems.append(f"Your selected tests do not pass with your changes (exit {run.exit_code}"
                          + (f"; failing: {', '.join(failed[:10])}" if failed else "") + ").")
    elif not passed:
        v.problems.append("None of your selected tests ran and passed"
                          + (f" ({len(skipped)} skipped)" if skipped else "") + ". A skipped or deselected "
                          "test proves nothing: select a test that runs and checks the fix.")
    elif skipped:
        v.notes.append(f"{len(skipped)} selected test(s) were skipped: {', '.join(skipped[:10])}")


def _check_selected_before(v: Verification, run: TestRun) -> None:
    if _timed_out(v, run, "your selected tests without your source changes"):
        return
    if _unreadable(v, run, "your selected tests without your source changes"):
        return
    if run.failed:
        return  # reproduces the bug
    if not run.passed:
        v.errors.append(f"without your source changes the selected tests exit {run.exit_code} but no test "
                        "is reported as failing, so it is unclear whether they reproduce the bug")
        return
    v.problems.append("Your selected tests also pass WITHOUT your source changes, so they do not reproduce "
                      "the bug. Add or change a test that fails before your fix and passes after it.")


def _compare_suite(v: Verification, baseline: TestRun | None, now: TestRun, changed: list[str],
                   runner: Runner) -> None:
    if baseline is None:
        v.errors.append("there is no baseline run of the test suite to compare against")
        return
    if _timed_out(v, now, "the full test suite"):
        return
    if baseline.timed_out:
        v.errors.append("the baseline test suite timed out, so regressions can't be told apart")
        return
    if baseline.results is None or now.results is None:
        if baseline.passed and not now.passed:
            v.new_failures = ["(suite passed at baseline and fails now)"]
            v.problems.append("The full test suite passed before your change and fails now.")
        else:
            _unreadable(v, now if now.results is None else baseline, "the full test suite")
        return

    base, cur = baseline.results, now.results
    v.new_failures = sorted(t for t, s in cur.items() if s == FAILED and base.get(t) != FAILED)
    if v.new_failures:
        v.problems.append("The full test suite has failures that were not there before your change: "
                          + ", ".join(v.new_failures[:20]))
    if not now.passed and not now.failed:
        v.errors.append(f"the full test suite exits {now.exit_code} but reports no failing test")

    # Tests that passed at baseline must still run. Losing one in a test file the patch
    # edited may be a legitimate rename; losing one anywhere else means tests were switched off.
    gone = sorted(t for t, s in base.items() if s == PASSED and cur.get(t) in (None, SKIPPED))
    touched = [t for t in gone if runner.in_files(t, changed)]
    untouched = [t for t in gone if t not in touched]
    if untouched:
        v.problems.append("Tests that passed before your change no longer run or are now skipped: "
                          + ", ".join(untouched[:20]) + ". Don't disable, skip or deselect existing tests.")
    if touched:
        v.needs_review.append("tests that passed at baseline no longer run in files the patch edited: "
                              + ", ".join(touched[:20]))
    if baseline.failed:
        v.notes.append(f"{len(baseline.failed)} test(s) were already failing before the change, so the suite "
                       "check covers only the others: " + ", ".join(baseline.failed[:10]))
