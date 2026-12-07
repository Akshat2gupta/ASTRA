"""SWE-bench runner: dataset, environments, cost, resumable runs, grading report.

Docker and the model are faked; `test_run_instance_end_to_end` drives a real
agent loop, real verification and real git through one instance.
"""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest

from agent import workspace
from agent.bench import cost, report, runner, swebench
from agent.bench.dataset import Instance, fetch_rows, load, select
from agent.config import Settings
from agent.sandbox import DockerSandbox, LocalSandbox

ROW = {"instance_id": "acme__calc-1", "repo": "acme/calc", "base_commit": "abc", "version": "1.0",
       "problem_statement": "average([2, 4]) returns 2 instead of 3.", "hints_text": "look at calc.py",
       "patch": "GOLD PATCH", "test_patch": "HIDDEN TEST PATCH", "FAIL_TO_PASS": '["tests/test_calc.py::test_pair"]'}


def inst(i="acme__calc-1", repo="acme/calc"):
    return Instance(i, repo, "abc", "1.0", "average([2, 4]) returns 2 instead of 3.", "look at calc.py")


# -- dataset ---------------------------------------------------------------------

def test_fetch_rows_pages_through_the_api(tmp_path):
    rows = [dict(ROW, instance_id=f"acme__calc-{n}") for n in range(150)]
    seen = []

    def handler(request):
        offset, length = int(request.url.params["offset"]), int(request.url.params["length"])
        seen.append(offset)
        page = rows[offset:offset + length]
        return httpx.Response(200, json={"rows": [{"row_idx": offset + i, "row": r} for i, r in enumerate(page)],
                                         "num_rows_total": len(rows)})

    transport = httpx.MockTransport(handler)
    assert len(fetch_rows("lite", transport)) == 150 and seen == [0, 100]
    loaded = load("lite", tmp_path, transport)
    assert len(loaded) == 150 and (tmp_path / "swe-bench-lite.jsonl").exists()
    assert len(load("lite", tmp_path, httpx.MockTransport(lambda r: httpx.Response(500)))) == 150  # cached


def test_select():
    pool = [inst(f"r__x-{n}", "a/a" if n % 2 else "b/b") for n in range(10)]
    assert [i.instance_id for i in select(pool, ids=["r__x-3", "r__x-5"])] == ["r__x-3", "r__x-5"]
    assert all(i.repo == "a/a" for i in select(pool, repos=["a/a"]))
    assert len(select(pool, limit=3)) == 3
    assert select(pool, seed=1, limit=4) == select(pool, seed=1, limit=4) != select(pool, limit=4)
    with pytest.raises(ValueError, match="not in the dataset"):
        select(pool, ids=["nope"])


# -- environments ----------------------------------------------------------------

def test_image_and_specs():
    assert swebench.image_for("django__django-11099") == "swebench/sweb.eval.x86_64.django_1776_django-11099:latest"
    assert "runtests.py" in swebench.spec_for(inst(repo="django/django")).test_cmd
    assert swebench.spec_for(inst(repo="sympy/sympy")).verify is False
    assert "pytest" in swebench.spec_for(inst(repo="psf/requests")).test_cmd


def test_task_never_contains_hidden_fields():
    task = swebench.task_for(Instance.from_row(ROW))
    assert "average([2, 4])" in task and "<issue>" in task
    assert "GOLD" not in task and "HIDDEN" not in task and "test_pair" not in task
    assert "look at calc.py" not in task
    assert "look at calc.py" in swebench.task_for(Instance.from_row(ROW), hints=True)


def test_docker_sandbox_uses_mount_prelude_and_init(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("agent.sandbox._run", lambda argv, timeout, **kw: calls.append(argv) or NS(
        exit_code=0, output="", timed_out=False))
    sb = DockerSandbox(tmp_path, "img", network=False, mount="/testbed", prelude="source x && ", init=("echo hi",))
    sb.start()
    sb.exec("pytest", timeout=10)
    run, init, exe = calls
    assert f"{tmp_path.resolve()}:/testbed" in run and "--network" in run
    assert init[-1] == "source x && echo hi" and exe[-1] == "source x && pytest"
    child = sb.spawn(tmp_path / "w", tmp_path / "r")
    assert (child.mount, child.prelude, child.init) == ("/testbed", "source x && ", ("echo hi",))
    calls.clear()
    monkeypatch.chdir(tmp_path)
    sb.spawn(Path("w"), Path("r")).start()  # relative paths, as the CLI's default runs/ dir gives
    assert f"{(tmp_path / 'w').resolve()}:/testbed" in calls[0]
    assert f"{(tmp_path / 'r').resolve()}:{DockerSandbox.RESULTS}" in calls[0]


# -- cost -------------------------------------------------------------------------

def test_cost_accounts_for_each_providers_cache_semantics():
    u = NS(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=800_000, cache_creation_input_tokens=0)
    # OpenAI: 200K uncached + 800K cached + 100K out
    assert cost.cost_usd("openai", "gpt-5", u) == pytest.approx(0.2 * 1.25 + 0.8 * 0.125 + 0.1 * 10)
    # Anthropic: input_tokens already excludes cache reads
    assert cost.cost_usd("anthropic", "claude-opus-5-5", u) == pytest.approx(1.0 * 4 + 0.8 * 0.20 + 0.1 * 20)
    assert cost.cost_usd("openai", "unknown-model", u) is None


# -- the bench loop ----------------------------------------------------------------

def fake_solve(inst, bench, settings, cfg):
    ok = inst.instance_id.endswith("1")
    result = runner.InstanceResult(inst.instance_id, inst.repo, "submitted" if ok else "step_limit",
                                   "pass" if ok else None, steps=5, cost_usd=0.5, seconds=60,
                                   patch_lines=4 if ok else 0, verified=True)
    return {"instance_id": inst.instance_id, "model_name_or_path": cfg.model_name,
            "model_patch": "diff" if ok else ""}, result


def test_run_bench_writes_predictions_and_resumes(tmp_path):
    bench = runner.BenchDir(tmp_path / "b")
    cfg = runner.BenchConfig("lite", "coding-agent__test", workers=2)
    pool = [inst(f"r__x-{n}") for n in range(4)]
    runner.run_bench(pool[:2], bench, Settings(), cfg, solve_one=fake_solve)
    assert bench.done() == {"r__x-0", "r__x-1"}

    calls = []
    def counting(i, *a):
        calls.append(i.instance_id)
        return fake_solve(i, *a)
    runner.run_bench(pool, bench, Settings(), cfg, solve_one=counting)
    assert sorted(calls) == ["r__x-2", "r__x-3"]  # finished instances are skipped
    preds = [json.loads(line) for line in bench.predictions.read_text(encoding="utf-8").splitlines()]
    assert {p["model_name_or_path"] for p in preds} == {"coding-agent__test"} and len(preds) == 4
    assert json.loads((bench.path / "config.json").read_text(encoding="utf-8"))["bench"]["dataset"] == "lite"


def test_report_joins_official_grades_with_our_metrics(tmp_path):
    bench = runner.BenchDir(tmp_path / "b")
    pool = [inst(f"r__x-{n}", "a/a" if n < 2 else "b/b") for n in range(4)]
    runner.run_bench(pool, bench, Settings(), runner.BenchConfig("lite", "m"), solve_one=fake_solve)
    # Our checks passed on x-1 only. The harness resolved x-1 and x-2.
    grades = tmp_path / "g.json"
    grades.write_text(json.dumps({"resolved_ids": ["r__x-1", "r__x-2"], "unresolved_ids": ["r__x-3"],
                                  "empty_patch_ids": ["r__x-0"]}), encoding="utf-8")
    s = report.summarize(bench.load_results(), report.load_grades(grades))
    assert (s.resolved, s.instances, s.graded) == (2, 4, 4) and s.resolve_rate == 0.5
    assert s.checks_precision == 1.0 and s.checks_recall == 0.5
    assert s.by_repo == {"a/a": (1, 2), "b/b": (1, 2)}
    assert s.total_cost == 2.0 and s.cost_per_instance == 0.5
    text = report.render(s, "t")
    assert "**2 / 4 (50.0%)**" in text and "precision" in text
    assert "not graded yet" in report.render(report.summarize(bench.load_results()), "t")


def test_harness_command_and_report_lookup(tmp_path):
    bench = runner.BenchDir(tmp_path)
    cmd = report.harness_command(bench, "verified", "run1", 8)
    assert cmd[1:3] == ["-m", "swebench.harness.run_evaluation"]
    assert "princeton-nlp/SWE-bench_Verified" in cmd and "run1" in cmd
    (tmp_path / "coding-agent__gpt-5.run1.json").write_text("{}", encoding="utf-8")
    assert report.find_harness_report(bench, "coding-agent__gpt-5", "run1") is not None


# -- one real instance, without Docker ----------------------------------------------

def test_run_instance_end_to_end(tmp_path, monkeypatch):
    from test_loop import FakeLLM, define, tool
    from test_verify import BUGGY, CONFTEST, FIXED, OLD_TEST, NEW_TEST, TEST

    def prepare_repo(inst, image, run_dir):
        src = tmp_path / "src"
        (src / "tests").mkdir(parents=True)
        (src / "calc.py").write_text(BUGGY, encoding="utf-8")
        (src / "tests" / "test_calc.py").write_text(OLD_TEST, encoding="utf-8")
        (src / "tests" / "conftest.py").write_text(CONFTEST, encoding="utf-8")
        return workspace.prepare_local(src, run_dir)

    llm = FakeLLM([
        ([define(), tool("e1", "str_replace", path="calc.py", old_str="len(xs) - 1", new_str="len(xs)"),
          tool("e2", "str_replace", path="tests/test_calc.py", old_str=OLD_TEST.rstrip("\n"),
               new_str=NEW_TEST.rstrip("\n"))], "tool_use"),
        ([tool("s1", "submit", summary="removed - 1", verification="ran it",
               tests=["tests/test_calc.py::test_pair"])], "tool_use"),
    ])
    llm.usage = NS(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    llm.settings = Settings()
    monkeypatch.setattr(swebench, "ensure_image", lambda image: None)
    monkeypatch.setattr(swebench, "prepare_repo", prepare_repo)
    monkeypatch.setattr(swebench, "spec_for", lambda inst: swebench.RepoSpec(TEST, True))
    monkeypatch.setattr(runner, "make_llm", lambda settings: llm)
    monkeypatch.setattr(runner, "make_review_llm", lambda settings, l: l)
    monkeypatch.setattr(runner, "DockerSandbox", lambda repo, image, **kw: LocalSandbox(repo))

    bench = runner.BenchDir(tmp_path / "bench")
    cfg = runner.BenchConfig("lite", "coding-agent__fake", review=False)
    prediction, result = runner.run_instance(inst(), bench, Settings(), cfg)

    trajectory = bench.runs / "acme__calc-1" / "trajectory.jsonl"
    assert result.status == "submitted" and result.checks_status == "pass", (
        result.error or trajectory.read_text(encoding="utf-8")[-3000:])
    assert result.verified and result.steps == 2 and result.cost_usd is not None
    assert "-    return sum(xs) / len(xs) - 1" in prediction["model_patch"]
    assert prediction["instance_id"] == "acme__calc-1"
    run_dir = bench.runs / "acme__calc-1"
    assert (run_dir / "patch.diff").read_text(encoding="utf-8") == prediction["model_patch"]
    assert not (run_dir / "repo").exists()  # working copy cleaned up by default
    assert (run_dir / "trajectory.jsonl").exists()


def test_run_instance_environment_failure_is_recorded_not_raised(tmp_path, monkeypatch):
    def boom(image):
        raise RuntimeError("pull access denied")
    monkeypatch.setattr(swebench, "ensure_image", boom)
    prediction, result = runner.run_instance(inst(), runner.BenchDir(tmp_path), Settings(),
                                             runner.BenchConfig("lite", "m"))
    assert result.status == "env_error" and "pull access denied" in result.error
    assert prediction["model_patch"] == ""
