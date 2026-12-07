import shlex

from ..context import truncate
from .base import Tool, ToolContext, schema


def _search(ctx: ToolContext, args: dict) -> str:
    pattern = shlex.quote(args["pattern"])
    path = shlex.quote(args.get("path", "."))
    glob = args.get("glob")
    rg = f"rg --line-number --no-heading --color never --max-columns 300"
    if glob:
        rg += f" --glob {shlex.quote(glob)}"
    grep = "grep -rnI --exclude-dir=.git"
    if glob:
        grep += f" --include={shlex.quote(glob)}"
    command = (
        f"if command -v rg >/dev/null 2>&1; then {rg} -e {pattern} {path}; "
        f"else {grep} -E -e {pattern} {path}; fi"
    )
    res = ctx.sandbox.exec(command, timeout=ctx.command_timeout_s)
    if res.exit_code == 1 and not res.output.strip():
        return "No matches."
    return truncate(res.output, ctx.output_chars)


search = Tool(
    name="search",
    description=(
        "Search file contents with a regular expression (ripgrep, or grep -E if ripgrep "
        "is missing). Returns path:line:text matches. Use it to find definitions, "
        "callers, and error messages."
    ),
    input_schema=schema(
        {
            "pattern": {"type": "string", "description": "Regular expression."},
            "path": {"type": "string", "description": "Directory or file to search. Defaults to the repo root."},
            "glob": {"type": "string", "description": "Only search files matching this glob, e.g. '*.py'."},
        },
        ["pattern"],
    ),
    run=_search,
)
