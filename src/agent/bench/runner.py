"""Run the agent over many SWE-bench instances and write predictions for the official grader.

A bench directory holds:
  predictions.jsonl   one line per finished instance, in the SWE-bench format
  results.jsonl       our own metrics per instance (status, checks, steps, tokens, cost, time)
  runs/<instance_id>/ trajectory, patch, verification and review of each instance
  config.json         the settings the run started with

Both JSONL files are appended as instances finish, so an interrupted run resumes
where it stopped: instances already in predictions.jsonl are skipped.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import stat
import threading
import time
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

from .. import workspace
from ..config import Settings
from ..orchestrator import Options, solve
from ..providers import make_llm, make_review_llm
from ..sandbox import DockerSandbox
from ..trajectory import Trajectory
from . import swebench
from .cost import cost_usd
from .dataset import Instance


@dataclass
class BenchConfig:
    dataset: str
    model_name: str  # model_name_or_path in the predictions file
    image_template: str = swebench.IMAGE_TEMPLATE
    workers: int = 1
    verify: bool = True
    review: bool = True
    hints: bool = False
    keep_repos: bool = False  # the working copies are large; by default only the artifacts are kept
    remove_images: bool = False  # delete each instance's image afterwards, to bound disk use


@dataclass
class InstanceResult:
    instance_id: str
    repo: str
    status: str  # the agent's final status, or env_error / crashed
    checks_status: str | None = None
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cost_usd: float | None = None
    seconds: float = 0.0
    patch_lines: int = 0
    verified: bool = False  # our in-loop verification ran on this repo
    error: str | None = None


class BenchDir:
    def __init__(self, path: Path):
        self.path = path
        self.predictions = path / "predictions.jsonl"
        self.results = path / "results.jsonl"
        self.runs = path / "runs"
        self._lock = threading.Lock()

    def done(self) -> set[str]:
        if not self.predictions.exists():
            return set()
        return {json.loads(line)["instance_id"] for line in self.predictions.read_text(encoding="utf-8").splitlines()
                if line.strip()}

    def record(self, prediction: dict, result: InstanceResult) -> None:
        with self._lock:
            self.path.mkdir(parents=True, exist_ok=True)
            with self.results.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(result)) + "\n")
            # Written last: an instance counts as done only once its prediction is on disk.
            with self.predictions.open("a", encoding="utf-8") as f:
                f.write(json.dumps(prediction) + "\n")

    def load_results(self) -> list[InstanceResult]:
        if not self.results.exists():
            return []
        latest: dict[str, InstanceResult] = {}
        for line in self.results.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = InstanceResult(**json.loads(line))
                latest[r.instance_id] = r  # a re-run instance keeps its newest result
        return list(latest.values())


def _rmtree(path: Path) -> None:
    """Delete a tree, including read-only files (git objects are read-only, which blocks deletion on Windows)."""
    def make_writable(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)
    if path.exists():
        shutil.rmtree(path, onerror=make_writable)


def _usage_of(*llms) -> dict:
    total = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    seen = set()
    for llm in llms:
        if llm is None or id(llm) in seen:
            continue
        seen.add(id(llm))
        for key in total:
            total[key] += getattr(llm.usage, key, 0) or 0
    return total


def run_instance(inst: Instance, bench: BenchDir, settings: Settings, cfg: BenchConfig) -> tuple[dict, InstanceResult]:
    """Solve one instance. Never raises: environment and agent failures become an empty prediction."""
    started = time.monotonic()
    run_dir = bench.runs / inst.instance_id
    _rmtree(run_dir)  # an unfinished earlier attempt
    run_dir.mkdir(parents=True)
    result = InstanceResult(inst.instance_id, inst.repo, status="env_error")
    patch = ""
    image = swebench.image_for(inst.instance_id, cfg.image_template)
    llm = review_llm = None
    try:
        swebench.ensure_image(image)
        repo = swebench.prepare_repo(inst, image, run_dir)
        result.status = "crashed"
        spec = swebench.spec_for(inst)
        result.verified = cfg.verify and spec.verify
        options = Options(install=False, test_cmd=spec.test_cmd, verify=result.verified, review=cfg.review,
                          network=False, suite=False)
        settings = replace(settings, budget=replace(settings.budget))  # per-instance copy
        llm = make_llm(settings)
        review_llm = make_review_llm(settings, llm)
        # Started without network: the environment is prebuilt, and the fix must not be fetched from upstream.
        sandbox = DockerSandbox(repo, image, network=False, mount=swebench.TESTBED,
                                prelude=swebench.PRELUDE, init=swebench.INIT)
        with sandbox:
            outcome = solve(swebench.task_for(inst, cfg.hints), repo, run_dir, settings, sandbox, llm, options,
                            review_llm=review_llm)
        result.status, result.steps = outcome.result.status, outcome.result.steps
        result.checks_status = outcome.checks_status
        # Submitted or not, whatever the agent left is its prediction: that's how SWE-bench scores agents.
        patch = workspace.diff(repo)
        if not cfg.keep_repos:
            for name in ("repo", "git", "verify", "overlay", "env"):
                _rmtree(run_dir / name)
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        if cfg.remove_images:
            swebench.remove_image(image)

    (run_dir / "patch.diff").write_text(patch, encoding="utf-8")
    usage = _usage_of(llm, review_llm)
    for key, value in usage.items():
        setattr(result, key, value)
    if llm is not None:
        result.cost_usd = cost_usd(settings.provider, settings.model, llm.usage)
        if review_llm is not None and review_llm is not llm:
            extra = cost_usd(settings.provider, review_llm.settings.model, review_llm.usage)
            result.cost_usd = None if result.cost_usd is None or extra is None else result.cost_usd + extra
    result.patch_lines = len(patch.splitlines())
    result.seconds = round(time.monotonic() - started, 1)
    prediction = {"instance_id": inst.instance_id, "model_name_or_path": cfg.model_name, "model_patch": patch}
    return prediction, result


def run_bench(instances: list[Instance], bench: BenchDir, settings: Settings, cfg: BenchConfig,
              on_done: Callable[[InstanceResult, int, int], None] | None = None,
              solve_one: Callable[..., tuple[dict, InstanceResult]] = run_instance) -> list[InstanceResult]:
    """Solve every instance not already in predictions.jsonl, `cfg.workers` at a time."""
    bench.path.mkdir(parents=True, exist_ok=True)
    config = bench.path / "config.json"
    if not config.exists():
        config.write_text(json.dumps({"bench": asdict(cfg), "provider": settings.provider, "model": settings.model,
                                      "effort": settings.effort}, indent=2), encoding="utf-8")
    done = bench.done()
    todo = [i for i in instances if i.instance_id not in done]
    finished: list[InstanceResult] = []

    def one(inst: Instance) -> InstanceResult:
        prediction, result = solve_one(inst, bench, settings, cfg)
        bench.record(prediction, result)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(cfg.workers, 1)) as pool:
        for future in concurrent.futures.as_completed([pool.submit(one, i) for i in todo]):
            result = future.result()
            finished.append(result)
            if on_done:
                on_done(result, len(finished), len(todo))
    Trajectory(bench.path / "bench.jsonl").log("bench_finished", instances=len(finished))
    return finished
