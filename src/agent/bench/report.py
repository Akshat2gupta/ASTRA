"""Grading with the official SWE-bench harness, and the summary report.

Resolution is only ever decided by the official harness (hidden FAIL_TO_PASS /
PASS_TO_PASS tests). Our own numbers (steps, cost, whether our checks passed)
come from results.jsonl. Joining the two also measures our verifier: how often
"checks passed" agreed with "actually resolved".
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import dataset_id
from .runner import BenchDir, InstanceResult

GRADES = "grades.json"


def harness_command(bench: BenchDir, dataset: str, run_id: str, workers: int) -> list[str]:
    return [sys.executable, "-m", "swebench.harness.run_evaluation",
            "--dataset_name", dataset_id(dataset), "--predictions_path", str(bench.predictions.resolve()),
            "--max_workers", str(workers), "--run_id", run_id]


def find_harness_report(bench: BenchDir, model_name: str, run_id: str) -> Path | None:
    """The harness writes <model_name_or_path with / as __>.<run_id>.json in its working directory."""
    expected = bench.path / f"{model_name.replace('/', '__')}.{run_id}.json"
    return expected if expected.exists() else None


def grade_local(bench: BenchDir, dataset: str, model_name: str, run_id: str, workers: int) -> Path:
    """Run the official harness (needs `pip install swebench`, Docker, and Linux, macOS or WSL)."""
    try:
        import swebench  # noqa: F401
    except ImportError:
        raise RuntimeError("the swebench package is not installed: pip install swebench")
    proc = subprocess.run(harness_command(bench, dataset, run_id, workers), cwd=bench.path)
    if proc.returncode != 0:
        raise RuntimeError(f"the SWE-bench harness exited {proc.returncode}")
    report = find_harness_report(bench, model_name, run_id)
    if report is None:
        raise RuntimeError(f"the harness finished but wrote no report for run id {run_id} in {bench.path}")
    shutil.copyfile(report, bench.path / GRADES)
    return bench.path / GRADES


def load_grades(path: Path) -> tuple[set[str], set[str]]:
    """(resolved ids, graded ids) from a harness or sb-cli report."""
    data = json.loads(path.read_text(encoding="utf-8"))
    resolved = set(data.get("resolved_ids") or data.get("resolved") or [])
    graded = set()
    for key in ("completed_ids", "submitted_ids", "resolved_ids", "unresolved_ids", "error_ids", "empty_patch_ids"):
        graded |= set(data.get(key) or [])
    return resolved, graded


@dataclass
class Summary:
    instances: int
    submitted: int
    checks_passed: int
    empty_patches: int
    env_errors: int
    crashed: int
    total_cost: float | None
    cost_per_instance: float | None
    median_minutes: float
    mean_steps: float
    resolved: int | None = None
    graded: int | None = None
    # Verifier agreement, on graded instances where our verification ran.
    checks_precision: float | None = None  # P(resolved | checks passed)
    checks_recall: float | None = None  # P(checks passed | resolved)
    by_repo: dict[str, tuple[int, int]] = field(default_factory=dict)  # repo -> (resolved, total)

    @property
    def resolve_rate(self) -> float | None:
        return None if self.resolved is None or not self.instances else self.resolved / self.instances


def summarize(results: list[InstanceResult], grades: tuple[set[str], set[str]] | None = None) -> Summary:
    costs = [r.cost_usd for r in results]
    known = [c for c in costs if c is not None]
    total = sum(known) if known and len(known) == len(costs) else None
    s = Summary(
        instances=len(results),
        submitted=sum(r.status == "submitted" for r in results),
        checks_passed=sum(r.checks_status == "pass" for r in results),
        empty_patches=sum(r.patch_lines == 0 for r in results),
        env_errors=sum(r.status == "env_error" for r in results),
        crashed=sum(r.status == "crashed" for r in results),
        total_cost=total,
        cost_per_instance=total / len(results) if total is not None and results else None,
        median_minutes=round(statistics.median(r.seconds for r in results) / 60, 1) if results else 0.0,
        mean_steps=round(statistics.mean(r.steps for r in results), 1) if results else 0.0,
    )
    if grades is not None:
        resolved, graded = grades
        s.resolved = sum(r.instance_id in resolved for r in results)
        s.graded = sum(r.instance_id in graded for r in results)
        checked = [r for r in results if r.verified and r.instance_id in graded]
        passed = [r for r in checked if r.checks_status == "pass"]
        hits = [r for r in checked if r.instance_id in resolved]
        if passed:
            s.checks_precision = sum(r.instance_id in resolved for r in passed) / len(passed)
        if hits:
            s.checks_recall = sum(r.checks_status == "pass" for r in hits) / len(hits)
        for r in results:
            ok, n = s.by_repo.get(r.repo, (0, 0))
            s.by_repo[r.repo] = (ok + (r.instance_id in resolved), n + 1)
    return s


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def render(s: Summary, title: str) -> str:
    lines = [f"# {title}", "", "| Metric | Value |", "|---|---|"]
    if s.resolved is not None:
        lines.append(f"| **Resolved (official harness)** | **{s.resolved} / {s.instances} ({_pct(s.resolve_rate)})** |")
        if s.graded is not None and s.graded < s.instances:
            lines.append(f"| Not graded (missing from the harness report) | {s.instances - s.graded} |")
    else:
        lines.append("| Resolved | not graded yet: run `agent bench grade` |")
    lines += [
        f"| Agent submitted | {s.submitted} / {s.instances} |",
        f"| Our checks passed | {s.checks_passed} / {s.instances} |",
        f"| Empty patches | {s.empty_patches} |",
        f"| Environment errors / crashes | {s.env_errors} / {s.crashed} |",
        f"| Total cost (approx.) | {_usd(s.total_cost)} |",
        f"| Cost per instance (approx.) | {_usd(s.cost_per_instance)} |",
        f"| Median time per instance | {s.median_minutes} min |",
        f"| Mean agent steps | {s.mean_steps} |",
    ]
    if s.resolved is not None:
        lines += [f"| Checks passed → resolved (precision) | {_pct(s.checks_precision)} |",
                  f"| Resolved → checks passed (recall) | {_pct(s.checks_recall)} |"]
    if s.by_repo:
        lines += ["", "## By repository", "", "| Repo | Resolved |", "|---|---|"]
        for repo, (ok, n) in sorted(s.by_repo.items(), key=lambda kv: -kv[1][1]):
            lines.append(f"| {repo} | {ok} / {n} ({_pct(ok / n)}) |")
    lines += ["", "_Costs are estimates from token counts and list prices in `bench/cost.py`._"]
    return "\n".join(lines) + "\n"
