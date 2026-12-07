"""Test-runner adapters: commands, selector safety, and per-test result parsing."""

import json
import shlex
import shutil
from pathlib import Path

import pytest

from agent import workspace
from agent.runners import (CargoRunner, GoRunner, JestRunner, PytestRunner, Runner, VitestRunner, _pytest_id,
                           runner_for)
from agent.sandbox import LocalSandbox
from agent.verify import TestRun, Verification, _compare_suite, detect, setup, verify

ANY = lambda p: True  # noqa: E731


def test_runner_for_picks_the_adapter_from_the_trusted_command():
    assert isinstance(runner_for("python -m pytest -q"), PytestRunner)
    assert isinstance(runner_for("go test ./..."), GoRunner)
    assert isinstance(runner_for("cargo test --all"), CargoRunner)
    assert isinstance(runner_for("npx vitest run"), VitestRunner)
    assert isinstance(runner_for("npx jest"), JestRunner)
    assert isinstance(runner_for("npm test --silent", "jest"), JestRunner)
    assert isinstance(runner_for("npm test --silent", "vitest"), VitestRunner)
    assert type(runner_for("npm test --silent")) is Runner  # mocha, node --test, ...: unsupported
    assert type(runner_for("make check", "jest")) is Runner


def test_detect_finds_the_runner_behind_npm_test(tmp_path):
    for script, hint in [("jest --ci", "jest"), ("vitest run", "vitest"), ("react-scripts test", "jest"),
                         ("mocha", None)]:
        (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": script}}), encoding="utf-8")
        assert detect(tmp_path).runner_hint == hint, script


# -- pytest ------------------------------------------------------------------

def test_pytest_ids_match_node_ids():
    assert _pytest_id("tests/test_a.py", "tests.test_a", "test_x") == "tests/test_a.py::test_x"
    assert _pytest_id("tests/test_a.py", "tests.test_a.TestK", "test_x[1-2]") == "tests/test_a.py::TestK::test_x[1-2]"
    assert _pytest_id("tests\\test_a.py", "tests.test_a", "test_x") == "tests/test_a.py::test_x"  # Windows


def test_pytest_report_parsing(tmp_path):
    report = tmp_path / "r.xml"
    report.write_text(
        '<testsuites><testsuite>'
        '<testcase file="t/test_a.py" classname="t.test_a" name="test_ok"/>'
        '<testcase file="t/test_a.py" classname="t.test_a" name="test_bad"><failure message="x"/></testcase>'
        '<testcase file="t/test_a.py" classname="t.test_a" name="test_skip"><skipped/></testcase>'
        '<testcase file="t/test_a.py" classname="t.test_a" name="test_teardown"/>'
        '<testcase file="t/test_a.py" classname="t.test_a" name="test_teardown"><error message="td"/></testcase>'
        '</testsuite></testsuites>', encoding="utf-8")
    assert PytestRunner("pytest").parse("", report, "") == {
        "t/test_a.py::test_ok": "passed", "t/test_a.py::test_bad": "failed",
        "t/test_a.py::test_skip": "skipped", "t/test_a.py::test_teardown": "failed"}
    assert PytestRunner("pytest").parse("", tmp_path / "missing.xml", "") is None
    (tmp_path / "bad.xml").write_text("<testsuite", encoding="utf-8")
    assert PytestRunner("pytest").parse("", tmp_path / "bad.xml", "") is None


# -- go ----------------------------------------------------------------------

GO_OUTPUT = "\n".join([
    "go: downloading example.com/dep v1.0.0",  # stderr text mixed in
    json.dumps({"Action": "run", "Package": "example.com/m/calc", "Test": "TestAdd"}),
    json.dumps({"Action": "output", "Package": "example.com/m/calc", "Test": "TestAdd", "Output": "--- PASS\n"}),
    json.dumps({"Action": "pass", "Package": "example.com/m/calc", "Test": "TestAdd"}),
    json.dumps({"Action": "fail", "Package": "example.com/m/calc", "Test": "TestDiv"}),
    json.dumps({"Action": "skip", "Package": "example.com/m/calc", "Test": "TestSlow"}),
    json.dumps({"Action": "fail", "Package": "example.com/m/calc"}),
    "# example.com/m/broken",
    "broken/x.go:3:1: syntax error",
    json.dumps({"Action": "fail", "Package": "example.com/m/broken"}),
])


def test_go_json_parsing():
    assert GoRunner("go test ./...").parse(GO_OUTPUT, Path("x"), "") == {
        "example.com/m/calc::TestAdd": "passed", "example.com/m/calc::TestDiv": "failed",
        "example.com/m/calc::TestSlow": "skipped", "example.com/m/broken::(build or package failure)": "failed"}
    assert GoRunner("go test ./...").parse("build failed, no json at all", Path("x"), "") is None


def test_go_commands_and_selectors():
    go = GoRunner("go test -race ./...")
    assert go.suite("r") == "go test -race ./... -json"
    assert shlex.split(go.selected(["./calc:TestDiv", "./calc:TestAdd"], "r")) == \
        ["go", "test", "-race", "-json", "./calc", "-run", "^(TestAdd|TestDiv)$"]
    exists = lambda p: p == "calc"  # noqa: E731
    assert go.check_selectors(["./calc", "./calc:TestDiv", "."], exists) == []
    for bad in ["./calc:TestDiv|.*", "./calc; rm -rf /", "calc", "./nope", "./calc:notATest", "-exec=evil"]:
        assert go.check_selectors([bad], exists), bad


def test_go_vanished_tests_are_traced_to_edited_package_dirs():
    go = GoRunner("go test ./...")
    assert go.in_files("example.com/m/calc::TestAdd", ["calc/calc_test.go"])
    assert not go.in_files("example.com/m/calc::TestAdd", ["other/x_test.go", "calc/calc.go"])


# -- cargo -------------------------------------------------------------------

CARGO_OUTPUT = """\
   Compiling calc v0.1.0 (/workspace)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.50s
     Running unittests src/lib.rs (target/debug/deps/calc-1234)

running 3 tests
test tests::adds ... ok
test tests::divides ... FAILED
test tests::slow ... ignored

failures:
    tests::divides
test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out

     Running tests/api.rs (target/debug/deps/api-5678)

running 1 test
test parses_empty ... ok

test result: ok. 1 passed; 0 failed; 0 ignored

   Doc-tests calc

running 1 test
test src/lib.rs - add (line 3) ... ok
"""


def test_cargo_output_parsing():
    assert CargoRunner("cargo test").parse(CARGO_OUTPUT, Path("x"), "") == {
        "src/lib.rs::tests::adds": "passed", "src/lib.rs::tests::divides": "failed",
        "src/lib.rs::tests::slow": "skipped", "tests/api.rs::parses_empty": "passed",
        "doc:calc::src/lib.rs - add (line 3)": "passed"}


def test_cargo_compile_error_is_a_failure_and_quiet_output_is_unreadable():
    broken = "   Compiling calc v0.1.0\nerror[E0425]: cannot find function `div`\nerror: could not compile `calc`\n"
    assert CargoRunner("cargo test").parse(broken, Path("x"), "") == {"(build)::could not compile": "failed"}
    quiet = "\nrunning 3 tests\n...\ntest result: ok. 3 passed; 0 failed\n"
    assert CargoRunner("cargo test -q").parse(quiet, Path("x"), "") is None
    assert CargoRunner("cargo test").parse("something else entirely", Path("x"), "") is None


def test_cargo_selectors():
    cargo = CargoRunner("cargo test")
    assert cargo.selected(["tests::adds", "parses_empty"], "r") == "cargo test -- --exact tests::adds parses_empty"
    assert cargo.check_selectors(["tests::adds"], ANY) == []
    for bad in ["tests::adds; ls", "--ignored", "tests::*", "a b"]:
        assert cargo.check_selectors([bad], ANY), bad


# -- jest / vitest -----------------------------------------------------------

def jest_report(root):
    return {"testResults": [
        {"name": f"{root}/src/sum.test.js", "status": "failed", "assertionResults": [
            {"ancestorTitles": ["sum"], "title": "adds", "status": "passed"},
            {"ancestorTitles": ["sum"], "title": "negatives", "status": "failed"},
            {"ancestorTitles": [], "title": "later", "status": "pending"},
        ]},
        {"name": f"{root}/src/broken.test.js", "status": "failed", "assertionResults": [],
         "message": "SyntaxError: Unexpected token"},
    ]}


@pytest.mark.parametrize("root", ["/workspace", "C:\\Users\\me\\run\\verify\\01-after\\tree"])
def test_jest_report_parsing(tmp_path, root):
    report = tmp_path / "r.json"
    report.write_text(json.dumps(jest_report(root)), encoding="utf-8")
    assert JestRunner("npm test").parse("", report, root) == {
        "src/sum.test.js::sum > adds": "passed", "src/sum.test.js::sum > negatives": "failed",
        "src/sum.test.js::later": "skipped", "src/broken.test.js::(suite failed to run)": "failed"}
    report.write_text('{"unexpected": true}', encoding="utf-8")
    assert JestRunner("npm test").parse("", report, root) is None


def test_jest_and_vitest_commands():
    assert JestRunner("npm test --silent").suite("/results/s.xml") == \
        "npm test --silent -- --json --outputFile=/results/s.xml"
    assert JestRunner("npx jest").suite("r.json") == "npx jest --json --outputFile=r.json"
    assert VitestRunner("npm test --silent").selected(["src/a.test.ts"], "r") == \
        "npm test --silent -- --reporter=json --outputFile=r src/a.test.ts"


@pytest.mark.skipif(shutil.which("npm") is None, reason="npm is not installed")
def test_node_project_end_to_end_with_real_npm(tmp_path):
    """npm passes the reporter arguments through to the script, and results come back per test."""
    src = tmp_path / "src"
    (src / "test").mkdir(parents=True)
    (src / "package.json").write_text(json.dumps({"name": "t", "scripts": {"test": "node jest-shim.js"}}),
                                      encoding="utf-8")
    (src / "sum.js").write_text("module.exports = (a, b) => a + b + 1;\n", encoding="utf-8")
    (src / "test" / "sum.test.js").write_text(
        "const sum = require('../sum');\ntest('adds', () => sum(1, 2) === 3);\n", encoding="utf-8")
    # A tiny Jest-compatible runner: test files call test(name, fn); fn returns true to pass.
    (src / "jest-shim.js").write_text("""\
const fs = require('fs'), path = require('path');
const args = process.argv.slice(2);
const out = (args.find(a => a.startsWith('--outputFile=')) || '').slice('--outputFile='.length);
let files = args.filter(a => !a.startsWith('-'));
if (!files.length) files = fs.readdirSync('test').filter(f => f.endsWith('.test.js')).map(f => 'test/' + f);
const results = [];
let failed = 0;
for (const f of files) {
  const cases = [];
  global.test = (title, fn) => { const ok = fn() === true; if (!ok) failed++;
    cases.push({ancestorTitles: [], title, status: ok ? 'passed' : 'failed'}); };
  require(path.resolve(f));
  results.push({name: path.resolve(f), status: cases.some(c => c.status === 'failed') ? 'failed' : 'passed',
                assertionResults: cases});
}
if (out) fs.writeFileSync(out, JSON.stringify({testResults: results}));
process.exit(failed ? 1 : 0);
""", encoding="utf-8")
    repo = workspace.prepare_local(src, tmp_path / "run")
    sb = LocalSandbox(repo)
    s = setup(sb, repo, install=False)
    assert isinstance(s.runner, JestRunner)
    assert s.baseline.results == {"test/sum.test.js::adds": "failed"}

    (repo / "sum.js").write_text("module.exports = (a, b) => a + b;\n", encoding="utf-8")
    (repo / "test" / "sum.test.js").write_text(
        "const sum = require('../sum');\ntest('adds', () => sum(1, 2) === 3);\n"
        "test('zero', () => sum(0, 0) === 0);\n", encoding="utf-8")
    v = verify(sb, repo, ["test/sum.test.js"], s)
    assert v.ok, (v.problems, v.errors)
    assert v.before.results["test/sum.test.js::zero"] == "failed"
    assert v.suite.results == {"test/sum.test.js::adds": "passed", "test/sum.test.js::zero": "passed"}


# -- comparing a run with the baseline -----------------------------------------

def run(exit_code, results):
    return TestRun("cmd", exit_code, results)


def compare(baseline, now, changed=(), runner=None):
    v = Verification(tests=[])
    _compare_suite(v, baseline, now, list(changed), runner or PytestRunner("pytest"))
    return v


def test_already_failing_baseline_is_reported_and_only_new_failures_count():
    base = run(1, {"a.py::x": "failed", "a.py::y": "passed"})
    v = compare(base, run(1, {"a.py::x": "failed", "a.py::y": "passed"}))
    assert not v.problems and not v.errors
    assert "already failing" in v.notes[0]
    v = compare(base, run(1, {"a.py::x": "failed", "a.py::y": "failed"}))
    assert v.new_failures == ["a.py::y"]


def test_unreadable_results_are_inconclusive_unless_the_suite_clearly_broke():
    assert "inconclusive" in compare(run(1, None), run(1, None)).errors[0]
    assert "inconclusive" in compare(run(0, None), run(0, None)).errors[0]  # exit 0 is not proof: tests may be off
    assert compare(run(0, None), run(1, None)).new_failures == ["(suite passed at baseline and fails now)"]
    assert "inconclusive" in compare(run(1, {"a::b": "failed"}), run(1, None)).errors[0]


def test_nonzero_exit_without_a_failing_test_is_inconclusive():
    v = compare(run(0, {"a.py::x": "passed"}), run(2, {"a.py::x": "passed"}))
    assert "reports no failing test" in v.errors[0]


def test_vanished_tests():
    base = run(0, {"tests/test_a.py::x": "passed", "tests/test_b.py::y": "passed"})
    v = compare(base, run(0, {"tests/test_a.py::x2": "passed", "tests/test_b.py::y": "skipped"}),
                changed=["tests/test_a.py"])
    assert any("tests/test_b.py::y" in p for p in v.problems)  # untouched file: switched off
    assert any("tests/test_a.py::x" in n for n in v.needs_review)  # edited file: maybe renamed, needs review


DJANGO_OUT = """Testing against Django installed in '/testbed/django'
test_basic (admin_views.tests.AdminViewBasicTest) ... ok
test_doc (admin_views.tests.AdminViewBasicTest)
Checks the docstring line. ... FAIL
test_new_style (forms_tests.tests.test_forms.FormsTestCase.test_new_style) ... ERROR
test_skip (admin_views.tests.AdminViewBasicTest) ... skipped 'no db'
test_xf (admin_views.tests.T) ... expected failure
----------------------------------------------------------------------
Ran 5 tests in 0.123s

FAILED (failures=1, errors=1, skipped=1)
"""


def test_django_runner():
    from agent.runners import DjangoRunner, runner_for
    r = runner_for("python tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1")
    assert isinstance(r, DjangoRunner)
    assert r.parse(DJANGO_OUT, None, "/testbed") == {
        "admin_views.tests.AdminViewBasicTest.test_basic": "passed",
        "admin_views.tests.AdminViewBasicTest.test_doc": "failed",
        "forms_tests.tests.test_forms.FormsTestCase.test_new_style": "failed",
        "admin_views.tests.AdminViewBasicTest.test_skip": "skipped",
        "admin_views.tests.T.test_xf": "passed",
    }
    assert r.parse("ImportError: boom", None, "") is None  # the run never finished
    assert r.parse("Ran 3 tests in 1s\nOK", None, "") is None  # tests ran, but no lines recognized
    assert r.in_files("admin_views.tests.AdminViewBasicTest.test_basic", ["tests/admin_views/tests.py"])
    assert r.selected(["admin_views.tests.AdminViewBasicTest"], "rep").endswith("admin_views.tests.AdminViewBasicTest")
    exists = lambda p: p == "tests/admin_views"  # noqa: E731
    assert r.check_selectors(["admin_views.tests"], exists) == []
    assert len(r.check_selectors(["-k", "nope.tests", "a;rm -rf /"], exists)) == 3
