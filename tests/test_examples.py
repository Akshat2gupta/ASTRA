"""The toy-calc example, through the real setup and verification pipeline."""

import shutil
import subprocess
from pathlib import Path

import pytest

from agent import workspace
from agent.sandbox import LocalSandbox
from agent.verify import detect, setup, verify

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "toy-calc"
REGRESSION = "\n\ndef test_average_pair():\n    assert average([2, 4]) == 3\n"


@pytest.fixture
def calc(tmp_path):
    repo = workspace.prepare_local(EXAMPLE, tmp_path / "run")
    return repo, LocalSandbox(repo)


def test_documented_test_command_collects_the_tests(calc):
    repo, sb = calc
    assert detect(repo).test == "python -m pytest -q -rfE -p no:cacheprovider"
    s = setup(sb, repo, install=False)
    # The unmodified example fails because of the bug, not because of an import error.
    assert s.baseline.results == {"tests/test_calc.py::test_average_single": "failed"}
    assert "ModuleNotFoundError" not in s.baseline.tail


@pytest.mark.skipif(shutil.which("pytest") is None, reason="no pytest executable on PATH")
def test_bare_pytest_also_imports_the_module(calc):
    """What the agent ran in the failing Windows --no-docker run; pytest.ini's pythonpath fixes it."""
    repo, _ = calc
    out = subprocess.run(["pytest", "-q", "-p", "no:cacheprovider"], cwd=repo, capture_output=True, text=True)
    assert "ModuleNotFoundError" not in out.stdout + out.stderr
    assert "1 failed" in out.stdout


def test_fix_is_verified_against_the_original_bug(calc):
    repo, sb = calc
    s = setup(sb, repo, install=False)
    calc_py = repo / "calc.py"
    calc_py.write_text(calc_py.read_text(encoding="utf-8").replace(" - 1", ""), encoding="utf-8")
    test_py = repo / "tests" / "test_calc.py"
    test_py.write_text(test_py.read_text(encoding="utf-8").rstrip("\n") + REGRESSION, encoding="utf-8")

    v = verify(sb, repo, ["tests/test_calc.py::test_average_pair"], s)
    assert v.ok, (v.problems, v.errors)
    # The regression test fails on the original implementation and passes on the fix.
    assert v.before.results["tests/test_calc.py::test_average_pair"] == "failed"
    assert v.after.results == {"tests/test_calc.py::test_average_pair": "passed"}
    assert v.suite.results == {"tests/test_calc.py::test_average_single": "passed",
                               "tests/test_calc.py::test_average_pair": "passed"}
