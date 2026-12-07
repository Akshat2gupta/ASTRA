"""Command line entry points.

  agent solve --local ./repo "task"     work on a local repo, write a patch
  agent issue <issue-url> [--pr]        solve a GitHub issue; dry run unless --pr
  agent publish runs/<id>               open a draft PR from a reviewed dry run
  agent bench run|grade|report          benchmark on SWE-bench
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from . import workspace
from .config import Settings
from .env import load_dotenv
from .github import GitHubClient, GitHubError, parse_issue_url, triage
from .issue_flow import RunRecord, build_task, pr_body, publish as publish_run
from .providers import make_llm, make_review_llm, resolve_provider
from .orchestrator import Options, Outcome, solve as solve_task
from .sandbox import DockerSandbox, LocalSandbox
from .status import PASS, SKIPPED
from .bench.cli import app as bench_app

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()
app.add_typer(bench_app, name="bench")

NO_DOCKER = typer.Option(False, "--no-docker", help="Run commands on the host. No isolation: development only.")
IMAGE = typer.Option(None, help="Docker image for the sandbox.")
MODEL = typer.Option(None, help="Model ID (default: claude-opus-5-5, or gpt-5 / $OPENAI_MODEL for OpenAI).")
PROVIDER = typer.Option(None, help="anthropic | openai. Default: whichever API key is set (Claude if both).")
EFFORT = typer.Option(None, help="low | medium | high | xhigh | max")
MAX_STEPS = typer.Option(None, help="Maximum agent steps.")
RUNS_DIR = typer.Option(Path("runs"), help="Where run artifacts are written.")
INSTALL = typer.Option(None, "--install/--no-install",
                       help="Install project dependencies before starting. Default: on in Docker, off with --no-docker.")
TEST_CMD = typer.Option(None, help="Command that runs the test suite (overrides detection).")
VERIFY = typer.Option(True, "--verify/--no-verify", help="Re-run tests to check the agent's fix.")
REVIEW = typer.Option(True, "--review/--no-review", help="Have a separate model call review the diff.")
REVIEW_MODEL = typer.Option(None, help="Model for the reviewer (default: the agent's model). Same provider.")
REVIEW_EFFORT = typer.Option(None, help="Effort for the reviewer (default: the agent's effort).")
REVIEW_WHEN_NEEDED = typer.Option(False, "--review-when-needed",
                                  help="Skip the review call for small, verified changes with nothing flagged.")
NETWORK = typer.Option(False, "--allow-network",
                       help="Keep network access for the agent after dependencies are installed (off by default).")


@app.callback()
def main() -> None:
    """Autonomous coding agent."""
    # API keys can live in a .env file in the directory you run `agent` from.
    load_dotenv(Path.cwd() / ".env")


def _settings(provider, image, model, effort, max_steps, review_model=None, review_effort=None) -> Settings:
    settings = Settings()
    try:
        settings.provider = resolve_provider(provider)
    except ValueError as e:
        _fail(str(e))
    if image:
        settings.docker_image = image
    if model:
        settings.model = model
    if effort:
        settings.effort = effort
    if max_steps:
        settings.budget.max_steps = max_steps
    settings.review_model, settings.review_effort = review_model, review_effort
    return settings


def _new_run_dir(runs_dir: Path, label: str = "") -> Path:
    return runs_dir / (time.strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else ""))


def _print_event(kind: str, data: dict) -> None:
    if kind == "text":
        console.print(f"[bold cyan]step {data['step']}[/] {escape(data['text'].strip())}")
    elif kind == "tool":
        arg = data["input"].get("command") or data["input"].get("path") or data["input"].get("pattern") or ""
        style = "red" if data["is_error"] else "green"
        console.print(f"  [{style}]{escape(data['name'])}[/] {escape(str(arg)[:120])}")
        if data["is_error"] and data["name"] != "submit":
            console.print(f"    [dim]{escape(data['output'][:300])}[/]")
    elif kind == "phase":
        console.print(f"[bold magenta]== {data['name']} ==[/]")
    elif kind == "setup":
        console.print(f"[dim]{escape(data['text'])}[/]")
    elif kind == "verified":
        if data["ok"]:
            console.print("  [green]verification passed[/]")
        for p in data["problems"]:
            console.print(f"  [red]verification: {escape(p)}[/]")
    elif kind == "reviewed":
        if data["approved"]:
            console.print("  [green]review approved[/]")
        for p in data["problems"]:
            console.print(f"  [yellow]review: {escape(p)}[/]")
    elif kind == "check_failed":
        console.print("  [yellow]sent back to the agent[/]")


def _run(task: str, repo: Path, run_dir: Path, settings: Settings, no_docker: bool, options: Options) -> Outcome:
    llm = make_llm(settings)  # SDK clients are created here, so `--help` works without credentials
    console.print(f"Run directory: {run_dir}   provider: {settings.provider}   model: {settings.model}")
    sandbox = LocalSandbox(repo) if no_docker else DockerSandbox(repo, settings.docker_image)
    if no_docker:
        console.print("[yellow]--no-docker: commands run on your machine without isolation.[/]")

    try:
        with sandbox:
            outcome = solve_task(task, repo, run_dir, settings, sandbox, llm, options, emit=_print_event,
                                 review_llm=make_review_llm(settings, llm))
    except KeyboardInterrupt:
        # The trajectory already ends with status "interrupted"; run.json stays not-submitted.
        console.print(f"\n[red]Interrupted. Nothing was verified or published. Run directory: {run_dir}[/]")
        raise typer.Exit(130)

    result = outcome.result
    patch = workspace.diff(repo)
    (run_dir / "patch.diff").write_text(patch, encoding="utf-8")
    u = llm.usage
    checks = {"pass": "[green]PASS[/]", "fail": "[red]FAIL[/]", "error": "[red]ERROR (inconclusive)[/]",
              "skipped": "[yellow]skipped[/]"}[outcome.checks_status]
    console.print(Panel.fit(
        f"status: {result.status}   steps: {result.steps}   checks: {checks}\n"
        f"tokens in/out: {u.input_tokens}/{u.output_tokens}   cache read: {u.cache_read_input_tokens}\n"
        f"patch: {run_dir / 'patch.diff'} ({len(patch.splitlines())} lines)",
        title="Run finished",
    ))
    if result.submission:
        console.print(Panel(escape(result.submission["summary"]), title="Summary"))
        console.print(Panel(escape(outcome.evidence or result.submission["verification"]), title="Verification"))
    if result.clarification:
        console.print(Panel(escape(result.clarification), title="The agent needs clarification"))
    for problem in outcome.problems:
        console.print(f"[red]- {escape(problem)}[/]")
    return outcome


def _options(no_docker: bool, install: Optional[bool], test_cmd: Optional[str], verify: bool, review: bool,
             network: bool = False, review_when_needed: bool = False) -> Options:
    return Options(install=(not no_docker) if install is None else install,
                   test_cmd=test_cmd, verify=verify, review=review, network=network,
                   review_when_needed=review_when_needed)


def _fail(message: str) -> None:
    console.print(f"[red]{message}[/]")
    raise typer.Exit(1)


@app.command()
def solve(
    task: str = typer.Argument(..., help="Task description, or @path to read it from a file."),
    local: Path = typer.Option(..., "--local", exists=True, file_okay=False, help="Local repository to work on."),
    no_docker: bool = NO_DOCKER, image: Optional[str] = IMAGE, model: Optional[str] = MODEL,
    provider: Optional[str] = PROVIDER,
    effort: Optional[str] = EFFORT, max_steps: Optional[int] = MAX_STEPS, runs_dir: Path = RUNS_DIR,
    install: Optional[bool] = INSTALL, test_cmd: Optional[str] = TEST_CMD,
    verify: bool = VERIFY, review: bool = REVIEW, allow_network: bool = NETWORK,
    review_model: Optional[str] = REVIEW_MODEL, review_effort: Optional[str] = REVIEW_EFFORT,
    review_when_needed: bool = REVIEW_WHEN_NEEDED,
) -> None:
    """Solve a task in a copy of a local repository and write the resulting patch."""
    if task.startswith("@"):
        task = Path(task[1:]).read_text(encoding="utf-8")
    settings = _settings(provider, image, model, effort, max_steps, review_model, review_effort)
    run_dir = _new_run_dir(runs_dir)
    repo = workspace.prepare_local(local, run_dir)
    outcome = _run(task, repo, run_dir, settings, no_docker,
                   _options(no_docker, install, test_cmd, verify, review, allow_network, review_when_needed))
    ok = outcome.result.status == "submitted" and outcome.checks_status in (PASS, SKIPPED)
    raise typer.Exit(0 if ok else 1)


@app.command()
def issue(
    url: str = typer.Argument(..., help="GitHub issue URL, e.g. https://github.com/owner/repo/issues/123"),
    pr: bool = typer.Option(False, "--pr", help="Open a draft PR right away instead of stopping for review."),
    ready: bool = typer.Option(False, "--ready", help="With --pr: open a ready-for-review PR, not a draft."),
    force: bool = typer.Option(False, "--force", help="Work on the issue even if triage says to skip it."),
    no_docker: bool = NO_DOCKER, image: Optional[str] = IMAGE, model: Optional[str] = MODEL,
    provider: Optional[str] = PROVIDER,
    effort: Optional[str] = EFFORT, max_steps: Optional[int] = MAX_STEPS, runs_dir: Path = RUNS_DIR,
    install: Optional[bool] = INSTALL, test_cmd: Optional[str] = TEST_CMD,
    verify: bool = VERIFY, review: bool = REVIEW, allow_network: bool = NETWORK,
    review_model: Optional[str] = REVIEW_MODEL, review_effort: Optional[str] = REVIEW_EFFORT,
    review_when_needed: bool = REVIEW_WHEN_NEEDED,
) -> None:
    """Solve a GitHub issue. By default stops after the patch so you can review it."""
    gh = GitHubClient()
    try:
        ref = parse_issue_url(url)
        found = gh.get_issue(ref)
        upstream = gh.get_repo(ref.full_repo)
    except (ValueError, GitHubError) as e:
        _fail(str(e))

    console.print(f"[bold]#{ref.number}[/] {found.title}  ({ref.full_repo}, {len(found.comments)} comments)")
    reasons = triage(found)
    if reasons and not force:
        _fail("Skipping this issue: " + "; ".join(reasons) + ". Use --force to work on it anyway.")
    for reason in reasons:
        console.print(f"[yellow]warning: {reason}[/]")

    settings = _settings(provider, image, model, effort, max_steps, review_model, review_effort)
    run_dir = _new_run_dir(runs_dir, f"{ref.repo}-{ref.number}")
    base_branch = upstream["default_branch"]
    repo = workspace.clone(gh.git_url(ref.full_repo), run_dir, base_branch, auth=gh.git_auth_env())
    record = RunRecord(issue_url=found.url, repo=ref.full_repo, number=ref.number,
                       title=found.title, base_branch=base_branch)
    record.save(run_dir)  # status "pending" until the run ends: a killed process leaves an unpublishable record

    try:
        outcome = _run(build_task(found, repo), repo, run_dir, settings, no_docker,
                       _options(no_docker, install, test_cmd, verify, review, allow_network, review_when_needed))
    except typer.Exit:
        record.status = "interrupted"
        record.save(run_dir)
        raise
    result = outcome.result
    record.status, record.submission, record.clarification = result.status, result.submission, result.clarification
    record.checks_passed, record.checks_status = outcome.checks_passed, outcome.checks_status
    record.evidence, record.problems = outcome.evidence, outcome.problems
    record.verified_tree = outcome.verification.tree if outcome.verification and outcome.checks_passed else None
    record.patch_lines = len((run_dir / "patch.diff").read_text(encoding="utf-8").splitlines())
    record.save(run_dir)
    (run_dir / "pr_body.md").write_text(pr_body(record, workspace.diff_stat(repo), None), encoding="utf-8")

    if result.status != "submitted":
        if result.status == "needs_clarification":
            _fail(f"The agent stopped to ask a question instead of guessing:\n  {result.clarification}\n"
                  f"Ask it on the issue ({found.url}), then re-run once it is answered. Not opening a PR.")
        _fail(f"Agent did not finish (status: {result.status}). Not opening a PR.")
    if outcome.checks_status != PASS:
        _fail(f"The checks did not pass (status: {outcome.checks_status}). Not opening a PR. Inspect {run_dir}, "
              f"and run `agent publish {run_dir} --force` to open an unverified draft if you decide it is fine.")
    if not pr:
        console.print(
            f"\nDry run. Review [bold]{run_dir / 'patch.diff'}[/] and [bold]{run_dir / 'pr_body.md'}[/], then run:\n"
            f"  agent publish {run_dir}"
        )
        return
    try:
        console.print(f"[green]Opened PR:[/] {publish_run(run_dir, gh, draft=not ready)}")
    except (GitHubError, RuntimeError) as e:
        _fail(f"Publishing failed: {e}")


@app.command()
def publish(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Run directory from `agent issue`."),
    ready: bool = typer.Option(False, "--ready", help="Open a ready-for-review PR, not a draft."),
    force: bool = typer.Option(False, "--force", help="Publish an unverified draft even if the checks did not pass."),
) -> None:
    """Commit, push and open a pull request for a reviewed run."""
    try:
        url = publish_run(run_dir, GitHubClient(), draft=not ready, force=force)
    except (GitHubError, RuntimeError, FileNotFoundError) as e:
        _fail(f"Publishing failed: {e}")
    console.print(f"[green]Opened PR:[/] {url}")


if __name__ == "__main__":
    app()
