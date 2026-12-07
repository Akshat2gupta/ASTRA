"""Establishing what success means before changing anything, or stopping to ask."""

from .base import Tool, ToolContext, ToolError, schema

_LIST = {"type": "array", "items": {"type": "string"}}


def _define(ctx: ToolContext, args: dict) -> str:
    clean = {key: [s.strip() for s in args.get(key, []) if s.strip()]
             for key in ("acceptance_criteria", "assumptions", "open_questions")}
    if not clean["acceptance_criteria"]:
        raise ToolError("List at least one acceptance criterion, as observable behavior the issue asks for.")
    ctx.state["success"] = clean
    return ("Recorded. Next: write a focused regression test for the reported behavior, run it with the "
            "project's test command and confirm it fails on the current code, then make the smallest fix. "
            "You can call define_success again if you learn something that changes the criteria.")


define_success = Tool(
    name="define_success",
    description=(
        "Record what success means for this task, before editing any file. Required: file edits and "
        "submit are refused until you call it. Base the criteria on the issue and its discussion, the "
        "existing implementation, tests and docs. Don't invent requirements the issue doesn't support; "
        "write those down as assumptions or open questions instead."
    ),
    input_schema=schema(
        {
            "acceptance_criteria": {**_LIST, "description": (
                "Each criterion as observable expected behavior, with where it comes from, e.g. "
                "'average([2, 4]) returns 3, not 2 (issue body)'. Include the reported bug and any edge "
                "cases the issue or existing behavior implies.")},
            "assumptions": {**_LIST, "description": "Decisions you made where the issue is ambiguous."},
            "open_questions": {**_LIST, "description": "Questions for maintainers; they go into the PR."},
        },
        ["acceptance_criteria", "assumptions"],
    ),
    run=_define,
)


def _clarify(ctx: ToolContext, args: dict) -> str:
    if not args["question"].strip():
        raise ToolError("Ask a specific question.")
    ctx.state["clarification"] = args["question"].strip()
    return "Recorded. The run stops here so a maintainer can answer; no fix will be submitted."


ask_for_clarification = Tool(
    name="ask_for_clarification",
    description=(
        "Stop without a fix because the issue can't be resolved without a maintainer's decision: any "
        "fix would have to invent product behavior, or the reports contradict each other. Use it rarely. "
        "If a reasonable reading exists, record it as an assumption with define_success and continue."
    ),
    input_schema=schema(
        {"question": {"type": "string", "description": "The specific question, and what the answer decides."}},
        ["question"],
    ),
    run=_clarify,
)
