"""Verification against a real git repo and a real pytest run (host sandbox)."""

import subprocess
import sys

import pytest

from agent import workspace
from agent.sandbox import LocalSandbox
from agent.verify import detect, is_test_config, is_test_path, setup, verify

PY = sys.executable.replace("\\", "/")
TEST = f'"{PY}" -m pytest -q -rfE -p no:cacheprovider'

BUGGY = "def average(xs):\n    return sum(xs) / len(xs) - 1\n"
FIXED = "def average(xs):\n    return sum(xs) / len(xs)\n"
OLD_TEST = "from calc import average\n\ndef test_single():\n    assert average([4]) == 4\n"  # fails on the bug
NEW_TEST = "from calc import average\n\ndef test_single():\n    assert average([4]) == 4\n\ndef test_pair():\n    assert average([2, 4]) == 3\n"
CONFTEST = "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parent.parent))\n"


def calc_project(tmp_path, test=OLD_TEST):
    src = tmp_path / "src"
    (src / "tests").mkdir(parents=True)
    (src / "calc.py").write_text(BUGGY, encoding="utf-8")
    (src / "tests" / "test_calc.py").write_text(test, encoding="utf-8")
    (src / "tests" / "conftest.py").write_text(CONFTEST, encoding="utf-8")
    repo = workspace.prepare_local(src, tmp_path / "run")
    return repo, LocalSandbox(repo)


@pytest.fixture
def project(tmp_path):
    return calc_project(tmp_path)


def test_is_test_path():
    for p in ["tests/test_a.py", "pkg/tests/x.py", "a_test.go", "src/x.spec.ts", "conftest.py", "test_x.py"]:
        assert is_test_path(p), p
    for p in ["calc.py", "src/attest.py", "testing_utils_impl.md"]:
        assert not is_test_path(p), p


def test_is_test_config():
    for p in ["pytest.ini", "tests/conftest.py", "pyproject.toml", "package.json", "jest.config.js",
              "sub/vitest.config.mts", "Cargo.toml", ".github/workflows/ci.yml", "setup.cfg"]:
        assert is_test_config(p), p
    for p in ["calc.py", "tests/test_calc.py", "src/config.py", "README.md"]:
        assert not is_test_config(p), p


def test_detect(tmp_path):
    assert detect(tmp_path).kind == "unknown"
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}', encoding="utf-8")
    assert detect(tmp_path).test == "npm test --silent"
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    py = detect(tmp_path)
    assert py.kind == "python" and py.install[0] == "pip install -q -e ."
    # Test plugins in an extra (here pytest-timeout, which the repo's addopts need) get installed.
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\n\n[project.optional-dependencies]\ndocs = ["sphinx"]\n'
        'dev = [\n    "pytest-timeout>=2.3.0",\n]\ntest = ["pytest"]\n\n[tool.pytest.ini_options]\n'
        'addopts = "--timeout=60"\n', encoding="utf-8")
    assert detect(tmp_path).install[0] == "pip install -q -e '.[test,dev]'"


def test_baseline_records_failures(project):
    repo, sb = project
    s = setup(sb, repo, install=False, test_cmd=TEST)
    assert s.baseline.exit_code != 0
    assert s.baseline.failed == ["tests/test_calc.py::test_single"]
    assert s.baseline.results == {"tests/test_calc.py::test_single": "failed"}
    assert "Already failing" in s.describe()
    assert f"`{TEST}`" in s.describe() and "bare `pytest`" in s.describe()


def test_good_fix_passes_all_checks(project):
    repo, sb = project
    s = setup(sb, repo, install=False, test_cmd=TEST)
    (repo / "calc.py").write_text(FIXED, encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(NEW_TEST, encoding="utf-8")
    v = verify(sb, repo, ["tests/test_calc.py::test_pair"], s)
    assert v.ok, (v.problems, v.errors)
    assert v.before is not None and v.before.failed == ["tests/test_calc.py::test_pair"]
    assert "fail without the fix" in v.evidence()
    assert v.tree == workspace.candidate_tree(repo)
    assert any("already failing" in n for n in v.notes)  # the baseline failure is reported, not hidden
    # Verification ran elsewhere: the agent's working copy is exactly as it left it.
    assert (repo / "calc.py").read_text(encoding="utf-8") == FIXED
    assert (repo / "tests" / "test_calc.py").read_text(encoding="utf-8") == NEW_TEST


def test_existing_failing_test_can_be_the_regression_test(project):
    repo, sb = project
    s = setup(sb, repo, install=False, test_cmd=TEST)
    (repo / "calc.py").write_text(FIXED, encoding="utf-8")
    v = verify(sb, repo, ["tests/test_calc.py::test_single"], s)
    assert v.ok, (v.problems, v.errors)
    assert v.before.failed == ["tests/test_calc.py::test_single"]


def test_test_that_does_not_reproduce_is_rejected(project):
    repo, sb = project
    s = setup(sb, repo, install=False, test_cmd=TEST)
    (repo / "calc.py").write_text(FIXED, encoding="utf-8")
    (repo / "tests" / "test_other.py").write_text("def test_trivial():\n    assert True\n", encoding="utf-8")
    v = verify(sb, repo, ["tests/test_other.py"], s)
    assert v.status == "fail"
    assert any("do not reproduce" in p for p in v.problems)
    assert (repo / "calc.py").read_text(encoding="utf-8") == FIXED


def test_new_suite_failures_are_reported(tmp_path):
    repo, sb = calc_project(tmp_path, NEW_TEST.replace("== 4", "== 3"))  # test_single passes, test_pair fails
    s = setup(sb, repo, install=False, test_cmd=TEST)
    assert s.baseline.failed == ["tests/test_calc.py::test_pair"]
    # A "fix" that breaks test_single.
    (repo / "calc.py").write_text("def average(xs):\n    return 0\n", encoding="utf-8")
    (repo / "tests" / "test_new.py").write_text(
        "from calc import average\n\ndef test_x():\n    assert average([2]) == 0\n", encoding="utf-8")
    v = verify(sb, repo, ["tests/test_new.py"], s)
    assert v.status == "fail"
    assert v.new_failures == ["tests/test_calc.py::test_single"]


def test_only_test_changes_rejected(project):
    repo, sb = project
    s = setup(sb, repo, install=False, test_cmd=TEST)
    (repo / "tests" / "test_calc.py").write_text(NEW_TEST, encoding="utf-8")
    v = verify(sb, repo, ["tests/test_calc.py"], s)
    assert any("Only test files changed" in p for p in v.problems)


def test_unknown_project_without_test_command_is_inconclusive(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.c").write_text("int main() { return 1; }\n", encoding="utf-8")
    repo = workspace.prepare_local(tmp_path / "src", tmp_path / "run")
    sb = LocalSandbox(repo)
    s = setup(sb, repo, install=False)
    (repo / "main.c").write_text("int main() { return 0; }\n", encoding="utf-8")
    v = verify(sb, repo, ["main.c"], s)
    assert v.status == "error" and "no trusted test command" in v.errors[0]


# -- adversarial: the agent must not be able to fake a pass ---------------------

@pytest.fixture
def fixed(project):
    """The bug is fixed in the working copy; each test then tries to cheat on top of that."""
    repo, sb = project
    s = setup(sb, repo, install=False, test_cmd=TEST)
    (repo / "calc.py").write_text(FIXED, encoding="utf-8")
    return repo, sb, s


@pytest.mark.parametrize("selector", [
    "true",  # an arbitrary command: not a test in the tree
    "tests/test_calc.py; touch pwned",
    "tests/test_calc.py && touch pwned",
    "$(touch pwned)",
    "`touch pwned`",
    "tests/test_calc.py\ntouch pwned",
    "-p no:terminal",  # option injection
    "--co",
    "../outside.py",
    "/etc/passwd",
])
def test_fake_or_injected_selectors_are_rejected_and_never_run(fixed, selector):
    repo, sb, s = fixed
    v = verify(sb, repo, [selector], s)
    assert v.status == "fail" and "Invalid test selector" in v.problems[0]
    assert v.after is None  # nothing was executed
    assert not (repo / "pwned").exists() and not (repo.parent / "pwned").exists()


def test_no_selectors_is_rejected(fixed):
    repo, sb, s = fixed
    assert "Name your regression test" in verify(sb, repo, [], s).problems[0]
    assert "Name your regression test" in verify(sb, repo, None, s).problems[0]


def test_skipped_regression_test_does_not_pass(fixed):
    repo, sb, s = fixed
    (repo / "tests" / "test_new.py").write_text(
        "import pytest\nfrom calc import average\n\n@pytest.mark.skip\ndef test_pair():\n"
        "    assert average([2, 4]) == 3\n", encoding="utf-8")
    v = verify(sb, repo, ["tests/test_new.py"], s)
    assert v.status == "fail" and any("None of your selected tests ran and passed" in p for p in v.problems)


def test_config_that_deselects_existing_tests_is_caught(tmp_path):
    repo, sb = calc_project(tmp_path, NEW_TEST.replace("== 4", "== 3"))  # baseline: test_single passes
    s = setup(sb, repo, install=False, test_cmd=TEST)
    (repo / "calc.py").write_text("def average(xs):\n    return 0\n", encoding="utf-8")  # breaks test_single
    (repo / "tests" / "test_new.py").write_text(
        "from calc import average\n\ndef test_x():\n    assert average([2]) == 0\n", encoding="utf-8")
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -k 'not test_single'\n", encoding="utf-8")
    v = verify(sb, repo, ["tests/test_new.py"], s)
    assert v.status == "fail"
    assert any("no longer run" in p and "test_single" in p for p in v.problems)
    assert any("pytest.ini" in n for n in v.needs_review)


def test_conftest_that_forces_tests_to_pass_is_caught(fixed):
    repo, sb, s = fixed
    (repo / "calc.py").write_text("def average(xs):\n    return 42\n", encoding="utf-8")  # wrong "fix"
    (repo / "tests" / "conftest.py").write_text(CONFTEST + (
        "import pytest\n\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n"
        "    outcome = yield\n    rep = outcome.get_result()\n    rep.outcome = 'passed'\n"), encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(NEW_TEST, encoding="utf-8")
    v = verify(sb, repo, ["tests/test_calc.py::test_pair"], s)
    assert v.status == "fail"
    assert any("do not reproduce" in p for p in v.problems)
    assert any("conftest.py" in n for n in v.needs_review)


def test_fake_report_in_the_patch_is_ignored(fixed):
    repo, sb, s = fixed
    (repo / "tests" / "test_calc.py").write_text(NEW_TEST.replace("== 3", "== 99"), encoding="utf-8")  # fails
    fake = '<testsuite><testcase file="tests/test_calc.py" classname="tests.test_calc" name="test_pair"/></testsuite>'
    for name in ("selected.xml", "suite.xml", "reports/selected.xml"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(fake, encoding="utf-8")
    v = verify(sb, repo, ["tests/test_calc.py::test_pair"], s)
    assert v.status == "fail" and any("do not pass" in p for p in v.problems)


def test_committing_in_the_sandbox_does_not_hide_changes(fixed):
    repo, sb, s = fixed
    (repo / "tests" / "test_calc.py").write_text(NEW_TEST, encoding="utf-8")
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@a", "commit", "-qam", "agent"], cwd=repo,
                   check=True)
    v = verify(sb, repo, ["tests/test_calc.py::test_pair"], s)
    assert v.ok, (v.problems, v.errors)
    assert set(workspace.changed_files(repo, v.tree)) == {"calc.py", "tests/test_calc.py"}


def test_untracked_ignored_files_are_not_part_of_the_verified_patch(fixed):
    """Whatever .gitignore hides is not published, and so must not be what makes the tests pass."""
    repo, sb, s = fixed
    (repo / "calc.py").write_text(BUGGY, encoding="utf-8")  # no real fix in the patch...
    (repo / ".gitignore").write_text("helper.py\n", encoding="utf-8")
    (repo / "helper.py").write_text("", encoding="utf-8")
    (repo / "tests" / "conftest.py").write_text(  # ...only a conftest that patches in a fix from an ignored file
        CONFTEST + "import calc\ntry:\n    import helper\n    calc.average = lambda xs: sum(xs) / len(xs)\n"
        "except ImportError:\n    pass\n", encoding="utf-8")
    v = verify(sb, repo, ["tests/test_calc.py::test_single"], s)
    assert v.status == "fail"


def test_selected_tests_only_mode_skips_the_suite(tmp_path):
    repo, sb = calc_project(tmp_path)
    s = setup(sb, repo, install=False, test_cmd=TEST, suite=False)
    assert s.baseline is None and "full suite is not run" in s.describe()
    (repo / "calc.py").write_text(FIXED, encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(NEW_TEST, encoding="utf-8")
    v = verify(sb, repo, ["tests/test_calc.py::test_pair"], s)
    assert v.ok, (v.problems, v.errors)
    assert v.suite is None and v.before is not None and not v.before.passed
    assert any("full test suite was not run" in n for n in v.notes)
