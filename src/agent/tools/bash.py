from ..context import truncate
from .base import Tool, ToolContext, schema


def _run(ctx: ToolContext, args: dict) -> str:
    timeout = min(args.get("timeout", ctx.command_timeout_s), ctx.command_timeout_s * 5)
    res = ctx.sandbox.exec(args["command"], timeout=timeout)
    header = f"exit_code: {res.exit_code}"
    if res.timed_out:
        header += f" (timed out after {timeout}s)"
    body = truncate(res.output, ctx.output_chars) if res.output else "(no output)"
    return f"{header}\n{body}"


bash = Tool(
    name="bash",
    description=(
        "Run a bash command in the repository root inside the sandbox. Use it to run "
        "tests, install dependencies, inspect git state, and run scripts. Each call "
        "is a fresh shell: `cd` and environment variables do not persist. stdout and "
        "stderr are combined; long output keeps its beginning and end. Do not start "
        "long-running servers or interactive programs."
    ),
    input_schema=schema(
        {
            "command": {"type": "string", "description": "The bash command to run."},
            "timeout": {
                "type": "integer",
                "description": "Seconds before the command is killed. Defaults to the run's limit.",
            },
        },
        ["command"],
    ),
    run=_run,
)
