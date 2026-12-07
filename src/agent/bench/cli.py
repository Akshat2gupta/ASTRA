"""`agent bench ...`: run SWE-bench, grade it, report it.

  agent bench run --dataset lite --limit 20 --seed 0     solve a sample, write predictions.jsonl
  agent bench grade bench/<name>                         official harness -> grades.json
  agent bench report bench/<name>                        resolve rate, cost, verifier agreement
"""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console

from ..config import Settings
from ..providers import make_llm, resolve_provider
from . import report as reporting
from . import swebench
from .dataset import DATASETS, load, select
from .runner import BenchConfig, BenchDir, InstanceResult, run_bench

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Benchmark the agent on SWE-bench.")
console = Console()
CONFIRM_ABOVE = 20


def _fail(message: str) -> None:
    console.print(f"[red]{message}[/]")
    raise typer.Exit(1)


@app.command()
def run(
    dataset: str = typer.Option("lite", help=f"Dataset: {' | '.join(DATASETS)}."),
    limit: Optional[int] = typer.Option(None, help="Run at most this many instances."),
    seed: Optional[int] = typer.Option(None, help="Shuffle with this seed before --limit (a random sample)."),
    instance: Optional[List[str]] = typer.Option(None, "--instance", help="Run these instance ids (repeatable)."),
    repo: Optional[List[str]] = typer.Option(None, "--repo", help="Only instances from this repo, e.g. django/django."),
    name: Optional[str] = typer.Option(None, help="Bench directory name (default: dataset, model and time)."),
    out: Path = typer.Option(Path("bench"), help="Where bench directories go."),
    workers: int = typer.Option(1, help="Instances solved in parallel."),
    provider: Optional[str] = typer.Option(None, help="anthropic | openai (default: whichever key is set)."),
    model: Optional[str] = typer.Option(None, help="Model ID."),
    effort: Optional[str] = typer.Option(None, help="low | medium | high | xhigh | max"),
    max_steps: Optional[int] = typer.Option(None, help="Maximum agent steps per instance."),
    verify: bool = typer.Option(True, "--verify/--no-verify", help="Our fails-before/passes-after check."),
    review: bool = typer.Option(True, "--review/--no-review", help="The independent diff review."),
    hints: bool = typer.Option(False, "--hints", help="Also show the issue's hints_text (not standard)."),
    keep_repos: bool = typer.Option(False, "--keep-repos", help="Keep each working copy (large)."),
    remove_images: bool = typer.Option(False, "--remove-images", help="Delete each image after use (saves disk)."),
    image_template: str = typer.Option(swebench.IMAGE_TEMPLATE, help="Image name pattern; {id} is the instance."),
    yes: bool = typer.Option(False, "--yes", "-y", help=f"Don't ask before running more than {CONFIRM_ABOVE}."),
) -> None:
    """Run the agent on SWE-bench instances and write predictions for grading."""
    problem = swebench.docker_ready()
    if problem:
        _fail(f"Docker is required for SWE-bench ({problem}). Start Docker Desktop and try again.")

    settings = Settings()
    try:
        settings.provider = resolve_provider(provider)
    except ValueError as e:
        _fail(str(e))
    if model:
        settings.model = model
    if effort:
        settings.effort = effort
    if max_steps:
        settings.budget.max_steps = max_steps
    make_llm(settings)  # resolves the provider's default model, and fails early without credentials

    try:
        instances = select(load(dataset, out / "data"), instance, repo, limit, seed)
    except ValueError as e:
        _fail(str(e))
    if not instances:
        _fail("No instances match.")

    name = name or f"{dataset}-{settings.model}-{time.strftime('%Y%m%d-%H%M%S')}"
    bench = BenchDir(out / name)
    done = bench.done()
    todo = [i for i in instances if i.instance_id not in done]
    console.print(f"[bold]{bench.path}[/]: {len(instances)} instances ({len(done & {i.instance_id for i in instances})} "
                  f"already done), provider {settings.provider}, model {settings.model}, {workers} worker(s)")
    if len(todo) > CONFIRM_ABOVE and not yes:
        typer.confirm(f"Run {len(todo)} instances? This can take hours and cost real money.", abort=True)

    cfg = BenchConfig(dataset=dataset, model_name=f"coding-agent__{settings.model}", image_template=image_template,
                      workers=workers, verify=verify, review=review, hints=hints, keep_repos=keep_repos,
                      remove_images=remove_images)

    def on_done(r: InstanceResult, n: int, total: int) -> None:
        style = {"submitted": "green", "env_error": "red", "crashed": "red"}.get(r.status, "yellow")
        cost = "" if r.cost_usd is None else f"  ${r.cost_usd:.2f}"
        console.print(f"[{n}/{total}] {r.instance_id}: [{style}]{r.status}[/]  checks {r.checks_status or '-'}  "
                      f"{r.steps} steps  {r.seconds / 60:.1f} min{cost}"
                      + (f"\n    [red]{r.error}[/]" if r.error else ""))

    run_bench(todo, bench, settings, cfg, on_done=on_done)
    console.print(reporting.render(reporting.summarize(bench.load_results()), f"SWE-bench {dataset}: {name}"))
    console.print(f"Next: [bold]agent bench grade {bench.path}[/]")


@app.command()
def grade(
    bench_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    workers: int = typer.Option(4, help="Parallel workers for the harness."),
    run_id: Optional[str] = typer.Option(None, help="Harness run id (default: the bench directory name)."),
) -> None:
    """Grade predictions with the official SWE-bench harness, then print the report."""
    import json

    bench = BenchDir(bench_dir)
    config = json.loads((bench.path / "config.json").read_text(encoding="utf-8"))
    dataset, model_name = config["bench"]["dataset"], config["bench"]["model_name"]
    run_id = run_id or bench.path.name
    if platform.system() == "Windows":
        console.print("[yellow]The official harness may not run on native Windows. If it fails, run this command "
                      "in WSL, or grade in the cloud:[/]\n"
                      f"  python -m swebench.harness.run_evaluation --dataset_name {reporting.dataset_id(dataset)} "
                      f"--predictions_path {bench.predictions} --max_workers {workers} --run_id {run_id}\n"
                      f"  (or: pip install sb-cli && sb-cli submit swe-bench_{dataset} test "
                      f"--predictions_path {bench.predictions} --run_id {run_id})\n"
                      f"then: agent bench report {bench.path} --grades <report.json>")
    try:
        grades = reporting.grade_local(bench, dataset, model_name, run_id, workers)
    except RuntimeError as e:
        _fail(str(e))
    _print_report(bench, grades)


@app.command()
def report(
    bench_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    grades: Optional[Path] = typer.Option(None, exists=True, dir_okay=False,
                                          help="Harness or sb-cli report JSON (default: <bench_dir>/grades.json)."),
) -> None:
    """Summarize a bench run: resolve rate (if graded), cost, time, verifier agreement."""
    bench = BenchDir(bench_dir)
    default = bench.path / reporting.GRADES
    _print_report(bench, grades or (default if default.exists() else None))


def _print_report(bench: BenchDir, grades: Path | None) -> None:
    results = bench.load_results()
    if not results:
        _fail(f"No results in {bench.path}.")
    summary = reporting.summarize(results, reporting.load_grades(grades) if grades else None)
    text = reporting.render(summary, f"SWE-bench: {bench.path.name}")
    (bench.path / "report.md").write_text(text, encoding="utf-8")
    console.print(text)
    console.print(f"Saved to {bench.path / 'report.md'}")
