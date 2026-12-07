"""Test-runner adapters: trusted commands in, per-test results out.

The command that runs the tests always comes from project detection or the
operator's --test-cmd. The agent only names which tests are its regression
tests ("selectors"); each selector is validated for the runner and shell-quoted,
so it can't inject commands or options.

`parse` returns {test id: "passed" | "failed" | "skipped"}, or None when the
results can't be read reliably. None never counts as a pass. Test ids start
with the test's file where the runner reports it, so a vanished test can be
traced to a file the patch edited.

Supported: pytest (JUnit XML), go test (-json), cargo test (libtest output),
Jest and Vitest (JSON reporter). Anything else runs, but its results are
unreadable, so verification is inconclusive.
"""

from __future__ import annotations

import json
import re
import shlex
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable

MAX_SELECTORS = 20
MAX_REPORT_BYTES = 50_000_000
PASSED, FAILED, SKIPPED = "passed", "failed", "skipped"

Exists = Callable[[str], bool]  # does this repo-relative path exist in the tree under test?


def _readable_report(report: Path) -> bool:
    """Written by code under test, so: a regular file (not a symlink to a host file), of sane size."""
    return not report.is_symlink() and report.is_file() and report.stat().st_size <= MAX_REPORT_BYTES


def _path_problem(path: str, exists: Exists) -> str | None:
    if not path or path.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", path):
        return "must be a path relative to the repository root"
    if any(part == ".." for part in re.split(r"[/\\]", path)):
        return "must not contain '..'"
    if not exists(path.rstrip("/")):
        return f"{path} does not exist in your change"
    return None


class Runner:
    """Base adapter: runs the trusted command and only knows its exit code."""

    kind = "generic"
    selector_help = "a repo-relative path to a test file"
    _selector = re.compile(r"^[\w][\w./-]*$")

    def __init__(self, command: str):
        self.command = command

    # -- commands ----------------------------------------------------------

    def suite(self, report: str) -> str:
        """Command for the whole suite; `report` is where structured results may be written."""
        return self.command

    def selected(self, selectors: list[str], report: str) -> str:
        return f"{self.suite(report)} {' '.join(shlex.quote(s) for s in selectors)}"

    # -- selectors ---------------------------------------------------------

    def check_selectors(self, selectors: list, exists: Exists) -> list[str]:
        """Problems with the agent's selectors; empty means they are safe to run."""
        if not isinstance(selectors, list) or not selectors:
            return [f"Name your regression test(s) in `tests` ({self.selector_help})."]
        if len(selectors) > MAX_SELECTORS:
            return [f"Name at most {MAX_SELECTORS} tests."]
        problems = []
        for s in selectors:
            if not isinstance(s, str) or not s or len(s) > 300 or s.startswith("-") or not self._selector.match(s):
                problems.append(f"Invalid test selector {s!r}: expected {self.selector_help}. "
                                "Selectors are not shell commands and can't contain options.")
                continue
            problem = self._check(s, exists)
            if problem:
                problems.append(f"Invalid test selector {s!r}: {problem}.")
        return problems

    def _check(self, selector: str, exists: Exists) -> str | None:
        return _path_problem(selector, exists)

    # -- results -----------------------------------------------------------

    def parse(self, output: str, report: Path, root: str) -> dict[str, str] | None:
        """`report` is the host path of the report file; `root` is the checkout dir as the runner saw it."""
        return None

    def in_files(self, test_id: str, files: list[str]) -> bool:
        """Is this test defined in one of `files`? Used to tell a renamed test from a disabled one."""
        return test_id.split("::")[0] in files


class PytestRunner(Runner):
    kind = "pytest"
    selector_help = "a pytest node id such as tests/test_calc.py::test_average, or a test file"
    _selector = re.compile(r"^[\w][\w./-]*(::[\w\-\[\].,=+@]+)*$")

    def suite(self, report: str) -> str:
        # xunit1 records each test's file, so ids match pytest node ids.
        return f"{self.command} -o junit_family=xunit1 --junitxml={shlex.quote(report)}"

    def _check(self, selector: str, exists: Exists) -> str | None:
        return _path_problem(selector.split("::")[0], exists)

    def parse(self, output: str, report: Path, root: str) -> dict[str, str] | None:
        if not _readable_report(report):
            return None
        try:
            suite = ET.parse(report).getroot()
        except ET.ParseError:
            return None
        results: dict[str, str] = {}
        for case in suite.iter("testcase"):
            test_id = _pytest_id(case.get("file") or "", case.get("classname") or "", case.get("name") or "")
            if case.find("failure") is not None or case.find("error") is not None:
                status = FAILED
            elif case.find("skipped") is not None:
                status = SKIPPED
            else:
                status = PASSED
            # A test can appear twice (e.g. a teardown error); the worst status wins.
            if results.get(test_id) != FAILED:
                results[test_id] = status
        return results


def _pytest_id(file: str, classname: str, name: str) -> str:
    """Rebuild a pytest node id (tests/test_a.py::TestX::test_y) from junit attributes."""
    file = file.replace("\\", "/")  # Windows writes native separators; git paths use /
    if not file:
        return f"{classname}::{name}" if classname else name
    module = file[:-3].replace("/", ".") if file.endswith(".py") else file
    rest = classname[len(module) + 1:] if classname.startswith(module + ".") else ""
    return "::".join([file, *([p for p in rest.split(".") if p]), name])


class GoRunner(Runner):
    """`go test -json`. Selectors: a package dir (./pkg), optionally with a test name (./pkg:TestName)."""

    kind = "go"
    selector_help = "a package dir such as ./pkg, or ./pkg:TestName"
    _selector = re.compile(r"^\.(/[\w.-]+)*/?(:(Test|Example|Fuzz)\w*)?$")
    _package = re.compile(r"^(\.|\.\.\.|\./.*|.*/\.\.\.)$")  # package patterns in the trusted command

    def suite(self, report: str) -> str:
        return f"{self.command} -json"

    def selected(self, selectors: list[str], report: str) -> str:
        # The trusted command without its package patterns, then the selected packages.
        base = [t for t in shlex.split(self.command) if not self._package.match(t)]
        pkgs = sorted({s.split(":")[0] for s in selectors})
        names = sorted({s.split(":")[1] for s in selectors if ":" in s})
        run = ["-run", f"^({'|'.join(names)})$"] if names else []
        return shlex.join([*base, "-json", *pkgs, *run])

    def _check(self, selector: str, exists: Exists) -> str | None:
        path = selector.split(":")[0].removeprefix(".").strip("/")
        return None if not path else _path_problem(path, exists)

    def parse(self, output: str, report: Path, root: str) -> dict[str, str] | None:
        results: dict[str, str] = {}
        failed_pkgs, events = set(), 0
        for line in output.splitlines():
            if not line.startswith("{"):
                continue  # build errors and other stderr text
            try:
                e = json.loads(line)
            except ValueError:
                continue
            action, pkg, test = e.get("Action"), e.get("Package", ""), e.get("Test")
            events += 1
            if action in ("pass", "fail", "skip") and test:
                results[f"{pkg}::{test}"] = {"pass": PASSED, "fail": FAILED, "skip": SKIPPED}[action]
            elif action in ("fail", "build-fail") and not test:
                failed_pkgs.add(pkg)
        for pkg in failed_pkgs:
            if not any(k.startswith(pkg + "::") and v == FAILED for k, v in results.items()):
                results[f"{pkg}::(build or package failure)"] = FAILED
        return results if events else None

    def in_files(self, test_id: str, files: list[str]) -> bool:
        # Ids are import paths (example.com/mod/pkg::TestX); match the package dir of edited _test.go files.
        pkg = test_id.split("::")[0]
        dirs = {f.rpartition("/")[0] for f in files if f.endswith("_test.go")}
        return any(pkg == d or pkg.endswith("/" + d) for d in dirs if d) or ("" in dirs and pkg.count("/") <= 2)


class CargoRunner(Runner):
    """`cargo test`, read from libtest's human-readable output. Selectors are full test paths."""

    kind = "cargo"
    selector_help = "a full test path such as tests::parses_empty_input"
    _selector = re.compile(r"^[A-Za-z_]\w*(::[A-Za-z_]\w*)*$")
    _binary = re.compile(r"^\s*(?:Running (?:unittests )?(\S+)|Doc-tests (\S+))")
    _test = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)\b")
    _count = re.compile(r"^running (\d+) tests?$")

    def selected(self, selectors: list[str], report: str) -> str:
        return f"{self.command} -- --exact {' '.join(shlex.quote(s) for s in selectors)}"

    def _check(self, selector: str, exists: Exists) -> str | None:
        return None  # names can't be checked against files; a name that matches nothing runs no test

    def parse(self, output: str, report: Path, root: str) -> dict[str, str] | None:
        results: dict[str, str] = {}
        binary, expected = "", 0
        for line in output.splitlines():
            line = line.rstrip()
            m = self._binary.match(line)
            if m:
                binary = m.group(1) or f"doc:{m.group(2)}"
                continue
            m = self._count.match(line)
            if m:
                expected += int(m.group(1))
                continue
            m = self._test.match(line)
            if m:
                results[f"{binary}::{m.group(1)}"] = {"ok": PASSED, "FAILED": FAILED, "ignored": SKIPPED}[m.group(2)]
        if re.search(r"^error(\[E\d+\])?: (could not compile|aborting)", output, re.MULTILINE):
            results["(build)::could not compile"] = FAILED
        elif len(results) < expected or not re.search(r"^running \d+ tests?$", output, re.MULTILINE):
            return None  # quiet or unfamiliar output: some results are missing
        return results

    def in_files(self, test_id: str, files: list[str]) -> bool:
        # Ids start with the test binary's root file; unit tests can live in any module under src/.
        binary = test_id.split("::")[0]
        return binary in files or (binary.startswith("src/") and any(f.startswith("src/") and f.endswith(".rs")
                                                                     for f in files))


class JestRunner(Runner):
    """Jest or Vitest through the project's npm script, with the JSON reporter. Selectors are test files."""

    kind = "jest"
    selector_help = "a test file path such as src/sum.test.js"
    reporter = "--json --outputFile={report}"

    def _args(self, report: str) -> str:
        # Arguments after `--` reach the script's test runner (npm, yarn and pnpm all accept it).
        via_script = re.match(r"(npm|yarn|pnpm)\b", self.command) and not re.search(r"(^|\s)--(\s|$)", self.command)
        return f"{' --' if via_script else ''} {self.reporter.format(report=shlex.quote(report))}"

    def suite(self, report: str) -> str:
        return f"{self.command}{self._args(report)}"

    def parse(self, output: str, report: Path, root: str) -> dict[str, str] | None:
        if not _readable_report(report):
            return None
        try:
            suites = json.loads(report.read_text(encoding="utf-8"))["testResults"]
            if not isinstance(suites, list):
                return None
        except (ValueError, KeyError, TypeError):
            return None
        prefix = root.replace("\\", "/").rstrip("/") + "/"
        results: dict[str, str] = {}
        for suite in suites:
            name = str(suite.get("name", "")).replace("\\", "/")
            file = name[len(prefix):] if name.lower().startswith(prefix.lower()) else name
            cases = suite.get("assertionResults") or []
            for case in cases:
                title = " > ".join([*case.get("ancestorTitles", []), case.get("title", "")])
                status = case.get("status")
                results[f"{file}::{title}"] = PASSED if status == "passed" else FAILED if status == "failed" else SKIPPED
            if suite.get("status") == "failed" and not any(c.get("status") == "failed" for c in cases):
                results[f"{file}::(suite failed to run)"] = FAILED
        return results


class DjangoRunner(Runner):
    """Django's own test runner (tests/runtests.py) at --verbosity 2, which prints one line per test.

    Test ids are dotted labels under tests/, e.g. `admin_views.tests.AdminViewsTest.test_x`.
    """

    kind = "django"
    selector_help = ("a test label under tests/, such as `admin_views.tests.AdminViewsTest.test_x`, "
                     "`admin_views.tests` or `admin_views`")
    _selector = re.compile(r"^[A-Za-z_]\w*(\.\w+)*$")
    # `test_x (module.Class)` (Django < 4.1) or `test_x (module.Class.test_x)`, optionally followed
    # by the docstring's first line, then ` ... <status>`.
    _line = re.compile(r"^(\w+) \(([\w.]+)\)(?:\n(?!\w+ \([\w.]+\)).*?)? \.\.\. "
                       r"(ok|FAIL|ERROR|skipped|expected failure|unexpected success)", re.MULTILINE)
    _ran = re.compile(r"^Ran (\d+) tests? in", re.MULTILINE)

    def _check(self, selector: str, exists: Exists) -> str | None:
        top = selector.split(".")[0]
        return None if exists(f"tests/{top}") else f"tests/{top} does not exist"

    def parse(self, output: str, report: Path, root: str) -> dict[str, str] | None:
        results: dict[str, str] = {}
        for name, where, status in self._line.findall(output):
            test_id = where if where.endswith("." + name) else f"{where}.{name}"
            outcome = {"ok": PASSED, "expected failure": PASSED, "skipped": SKIPPED}.get(status, FAILED)
            if results.get(test_id) != FAILED:
                results[test_id] = outcome
        ran = self._ran.search(output)
        if ran is None or (int(ran.group(1)) > 0 and not results):
            return None  # the run didn't finish, or its output format wasn't recognized
        return results

    def in_files(self, test_id: str, files: list[str]) -> bool:
        # admin_views.tests.AdminViewsTest.test_x is defined in tests/admin_views/tests.py
        parts = test_id.split(".")
        return any(f"tests/{'/'.join(parts[:i])}.py" in files for i in range(1, len(parts)))


class VitestRunner(JestRunner):
    kind = "vitest"
    reporter = "--reporter=json --outputFile={report}"


def runner_for(command: str, hint: str | None = None) -> Runner:
    """Pick the adapter from the trusted command; `hint` is the runner detection found behind `npm test`."""
    for pattern, cls in ((r"\bpytest\b", PytestRunner), (r"\bgo test\b", GoRunner), (r"\bcargo test\b", CargoRunner),
                         (r"\bvitest\b", VitestRunner), (r"\bjest\b", JestRunner),
                         (r"\btests/runtests\.py\b", DjangoRunner)):
        if re.search(pattern, command):
            return cls(command)
    if hint and re.match(r"(npm|yarn|pnpm)( run)? test\b", command):
        return {"jest": JestRunner, "vitest": VitestRunner}.get(hint, Runner)(command)
    return Runner(command)
