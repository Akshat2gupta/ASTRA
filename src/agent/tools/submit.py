from .base import Tool, ToolContext, schema


def _submit(ctx: ToolContext, args: dict) -> str:
    # The criteria recorded with define_success travel with the submission, to the reviewer and the PR.
    ctx.submitted = {**args, "success": ctx.state.get("success")}
    return "Submitted."


submit = Tool(
    name="submit",
    description=(
        "Call when the task is done and you have verified it. Your submission is then "
        "checked independently, in a clean checkout of your exact changes, using the "
        "project's own test command (you can't choose the command): the tests you name "
        "must run and pass with your changes and fail when your non-test changes are "
        "removed, and the full test suite must not gain failures or lose tests. If a "
        "check fails, you get the details and can keep working."
    ),
    input_schema=schema(
        {
            "summary": {"type": "string", "description": "Root cause and fix, in a few sentences."},
            "verification": {"type": "string", "description": "Commands you ran and their results."},
            "tests": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Your regression test(s), as selectors for the project's test runner, e.g. "
                    "`tests/test_calc.py::test_average` for pytest. Not shell commands, and no options. "
                    "They must pass with your fix and fail without it."
                ),
            },
        },
        ["summary", "verification", "tests"],
    ),
    run=_submit,
    requires_success=True,
)
