"""One task in one repo: set up, solve, verify, review.

    setup (install deps, baseline tests)
      -> agent loop
           -> on submit: verify (objective) -> review (independent model call)
           -> on rejection: feedback goes back to the agent, which keeps working

Checks fail closed: a check that is enabled but crashed, timed out, returned
something unparseable, or never ran makes the outcome ERROR, never PASS.
"""

from __future__ import annotations

import concurrent.futures
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from . import workspace
from .config import Settings
from .loop import AgentResult, run_agent
from .review import Review, review
from .sandbox import Sandbox
from .status import ERROR, PASS, SKIPPED, combine
from .trajectory import Trajectory
from .verify import Setup, Verification, setup as run_setup, verify


@dataclass
class Options:
    install: bool = True
    test_cmd: str | None = None
    verify: bool = True
    review: bool = True
    max_check_failures: int = 2
    review_timeout_s: int = 900
    network: bool = False  # keep network access after setup (dependency installs need it; the agent doesn't)
    # Skip the review call for low-risk changes: verified, nothing flagged for review, and small.
    # Off by default; a review that does run always counts.
    review_when_needed: bool = False
    suite: bool = True  # run the full test suite at baseline and in verification


LOW_RISK_MAX_LINES = 50


@dataclass
class Outcome:
    result: AgentResult
    setup: Setup | None
    verification: Verification | None
    review: Review | None
    required: tuple[str, ...] = ()  # the checks that were enabled: "verify", "review"

    @property
    def checks_status(self) -> str:
        """PASS only if every enabled check ran and passed on the final submission."""
        statuses = []
        if "verify" in self.required:
            statuses.append(self.verification.status if self.verification else ERROR)
        if "review" in self.required:
            statuses.append(self.review.status if self.review else ERROR)
        elif self.review is not None:
            statuses.append(self.review.status)  # optional, but it ran: its verdict counts
        if self._unreviewed_flags:
            statuses.append(ERROR)
        status = combine(statuses)
        if status == PASS and self.result.status != "submitted":
            return ERROR  # defensive: checks of an earlier submission don't cover an unfinished run
        return status

    @property
    def _unreviewed_flags(self) -> list[str]:
        """Verification findings that only an independent review can clear, when no review ran."""
        if self.verification is None or "review" in self.required or self.review is not None:
            return []
        return self.verification.needs_review

    @property
    def checks_passed(self) -> bool | None:
        """None when no checks were enabled; otherwise whether they all passed."""
        status = self.checks_status
        return None if status == SKIPPED else status == PASS

    @property
    def problems(self) -> list[str]:
        """Why the checks did not pass (empty when they did)."""
        out: list[str] = []
        if self.result.status != "submitted":
            out.append(f"the agent did not submit (status: {self.result.status})")
        if "verify" in self.required:
            if self.verification is None:
                out.append("verification did not run")
            else:
                out += self.verification.problems + [f"verification error: {e}" for e in self.verification.errors]
                out += [f"needs an independent review, but none ran: {n}" for n in self._unreviewed_flags]
        if "review" in self.required or self.review is not None:
            if self.review is None:
                out.append("review did not run")
            elif self.review.status == ERROR:
                out.append(f"review error: {self.review.error}")
            elif not self.review.approved:
                out += self.review.problems
        return out

    @property
    def evidence(self) -> str:
        return self.verification.evidence() if self.verification else ""


def _run_review(reviewer, timeout_s: int, *args) -> Review:
    """Call the reviewer; a crash, timeout or bad return value becomes an ERROR review."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        result = pool.submit(reviewer, *args).result(timeout=timeout_s)
    except concurrent.futures.TimeoutError:
        return Review(ERROR, error=f"review call timed out after {timeout_s}s")
    except Exception as e:
        return Review(ERROR, error=f"review call failed: {e!r}")
    finally:
        pool.shutdown(wait=False)  # a hung call is abandoned, not waited for
    if not isinstance(result, Review):
        return Review(ERROR, error=f"reviewer returned {type(result).__name__}, not a Review")
    return result


def _low_risk(v: Verification | None, diff: str) -> str | None:
    """Why a review can be skipped, or None if it can't."""
    if v is None or not v.ok or v.needs_review:
        return None
    changed = sum(1 for line in diff.splitlines()
                  if line[:1] in "+-" and not line.startswith(("+++", "---")))
    return f"verified, nothing flagged, {changed} changed lines" if changed <= LOW_RISK_MAX_LINES else None


def solve(task: str, repo: Path, run_dir: Path, settings: Settings, sandbox: Sandbox, llm,
          options: Options | None = None, emit: Callable[[str, dict], None] | None = None,
          reviewer: Callable[..., Review] = review, review_llm=None) -> Outcome:
    """`review_llm` is the reviewer's client (a different model, say); by default the agent's `llm`."""
    opts = options or Options()
    emit = emit or (lambda kind, data: None)
    traj = Trajectory(run_dir / "trajectory.jsonl")

    setup_info = None
    if opts.install or opts.test_cmd or opts.verify:
        emit("phase", {"name": "setup"})
        setup_info = run_setup(sandbox, repo, install=opts.install, test_cmd=opts.test_cmd, suite=opts.suite)
        traj.log("setup", project=asdict(setup_info.project), install_ok=setup_info.install_ok,
                 baseline=asdict(setup_info.baseline) if setup_info.baseline else None)
        emit("setup", {"text": setup_info.describe()})
    if not opts.network:
        sandbox.disable_network()  # before the agent runs; raises rather than run it with network

    state: dict = {"verification": None, "review": None, "accepted": None}

    def checks(submission: dict) -> str | None:
        """Run every enabled check. Returns feedback for the agent, or None to stop the loop."""
        state["verification"] = state["review"] = None
        if opts.verify:
            emit("phase", {"name": "verify"})
            v = verify(sandbox, repo, submission.get("tests"), setup_info)
            state["verification"] = v
            emit("verified", {"ok": v.ok, "problems": v.problems + v.errors})
            if not v.ok:
                return v.feedback()
        if opts.review:
            evidence = state["verification"].evidence() if state["verification"] else ""
            diff = workspace.diff(repo, state["verification"].tree if state["verification"] else None)
            skip = _low_risk(state["verification"], diff) if opts.review_when_needed else None
            if skip:
                traj.log("review_skipped", reason=skip)
                emit("phase", {"name": f"review skipped ({skip})"})
                return None
            emit("phase", {"name": "review"})
            r = _run_review(reviewer, opts.review_timeout_s, review_llm or llm, task, diff, submission, evidence)
            state["review"] = r
            if r.status == ERROR:
                # The agent can't fix a broken reviewer, so stop; the outcome records ERROR.
                traj.log("review_error", error=r.error)
                emit("reviewed", {"approved": None, "problems": [r.error]})
                return None
            emit("reviewed", {"approved": r.approved, "problems": r.problems})
            if not r.approved:
                return r.feedback()
        return None

    def check(submission: dict) -> str | None:
        feedback = checks(submission)
        state["accepted"] = submission if feedback is None else None
        return feedback

    def changed_so_far() -> list[str] | None:
        try:
            return workspace.changed_files(repo)
        except RuntimeError:
            return None

    # With review_when_needed, review is only mandatory when there is no verification to judge risk by.
    review_required = opts.review and not (opts.review_when_needed and opts.verify)
    required = tuple(name for name, on in (("verify", opts.verify), ("review", review_required)) if on)
    result = run_agent(task, sandbox, llm, settings, trajectory=traj, on_event=emit,
                       check=check if required else None,
                       max_check_failures=opts.max_check_failures,
                       environment=setup_info.describe() if setup_info else None,
                       changed_files=changed_so_far)

    # If the agent ran out of retries, its last submission was accepted unchecked.
    # Check it once more, so the run record is accurate.
    if required and result.status == "submitted" and state["accepted"] is not result.submission:
        checks(result.submission)
    if result.status != "submitted":
        # Results from an earlier, rejected submission don't describe the final working copy.
        state["verification"] = state["review"] = None

    outcome = Outcome(result, setup_info, state["verification"], state["review"], required)
    if outcome.verification:
        (run_dir / "verification.json").write_text(json.dumps(outcome.verification.to_json(), indent=2),
                                                   encoding="utf-8")
    if outcome.review:
        (run_dir / "review.json").write_text(json.dumps(asdict(outcome.review), indent=2), encoding="utf-8")
    traj.log("outcome", status=result.status, checks_status=outcome.checks_status, problems=outcome.problems)
    return outcome
