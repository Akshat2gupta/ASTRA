"""Independent review of the diff by a fresh model call that didn't write it."""

from __future__ import annotations

from dataclasses import dataclass, field

from .status import ERROR, FAIL, PASS

MAX_DIFF_CHARS = 60_000

REVIEW_SYSTEM = """\
You are a strict, experienced maintainer reviewing a pull request written by an \
AI agent for an open-source project. Decide whether you would merge it as is.

Request changes only for real problems:
- It does not fix the issue as described, or fixes only a symptom.
- It is incorrect, or breaks other callers or edge cases.
- It changes things unrelated to the issue (refactors, reformatting, stray debug \
code, leftover scratch files).
- The new test doesn't actually check the reported behavior, or the change \
doesn't satisfy one of the author's acceptance criteria.
- The tests or the change encode behavior the issue doesn't support (invented \
requirements), or rest on an assumption a maintainer would likely reject.
- It clearly ignores the surrounding code's conventions.
- It changes test configuration, or stops existing tests from running, without \
a clear need. The automatic checks list such changes under "Needs review"; \
request changes unless each one is necessary for the fix.

Check the author's acceptance criteria against the issue yourself: they are \
the author's reading, not ground truth. The author summary is the author's claim, \
not evidence. The automatic checks \
were run independently of the author.

Don't request changes for style preferences or optional improvements. Each \
problem must be specific and actionable: name the file and what to change.
"""

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "request_changes"]},
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "problems"],
    "additionalProperties": False,
}


@dataclass
class Review:
    status: str  # pass | fail | error (the review itself could not be completed)
    problems: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def approved(self) -> bool:
        return self.status == PASS

    def feedback(self) -> str:
        items = "\n".join(f"- {p}" for p in self.problems)
        return (f"A reviewer looked at your diff and requested changes:\n{items}\n\n"
                "Address these (or explain in your submission summary why one is wrong), then call `submit` again.")


def parse_review(out) -> Review:
    """Turn the reviewer's JSON into a Review. Anything unexpected is an error, never an approval."""
    if not isinstance(out, dict):
        return Review(ERROR, error=f"reviewer returned {type(out).__name__}, not an object")
    verdict, problems = out.get("verdict"), out.get("problems")
    if verdict not in ("approve", "request_changes"):
        return Review(ERROR, error=f"reviewer returned an unknown verdict: {verdict!r}")
    if not isinstance(problems, list) or not all(isinstance(p, str) for p in problems):
        return Review(ERROR, error="reviewer returned malformed problems (expected a list of strings)")
    problems = [p.strip() for p in problems if p.strip()]
    if verdict == "approve":
        return Review(PASS, problems)
    if not problems:
        return Review(ERROR, error="reviewer requested changes without naming a problem")
    return Review(FAIL, problems)


def review(llm, task: str, diff: str, submission: dict, evidence: str) -> Review:
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n[... diff truncated ...]"
    success = submission.get("success") or {}
    listed = lambda key: "\n".join(f"- {c}" for c in success.get(key, [])) or "(none)"  # noqa: E731
    prompt = (
        f"<task>\n{task}\n</task>\n\n"
        f"<diff>\n{diff}\n</diff>\n\n"
        f"<author_acceptance_criteria>\n{listed('acceptance_criteria')}\n</author_acceptance_criteria>\n\n"
        f"<author_assumptions>\n{listed('assumptions')}\n</author_assumptions>\n\n"
        f"<author_summary>\n{submission.get('summary', '')}\n</author_summary>\n\n"
        f"<automatic_checks>\n{evidence or '(none)'}\n</automatic_checks>\n\n"
        "Review this change."
    )
    return parse_review(llm.structured(REVIEW_SYSTEM, prompt, REVIEW_SCHEMA))
