from ..context import truncate
from .base import Tool, ToolContext, ToolError, schema


def _read_text(ctx: ToolContext, path: str) -> str:
    p = ctx.sandbox.resolve(path)
    if not p.is_file():
        raise ToolError(f"not a file: {path}")
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{path} is not UTF-8 text")


def _view(ctx: ToolContext, args: dict) -> str:
    p = ctx.sandbox.resolve(args["path"])
    if p.is_dir():
        entries = sorted(
            (e.name + ("/" if e.is_dir() else "")) for e in p.iterdir() if e.name != ".git"
        )
        return "\n".join(entries) or "(empty directory)"
    lines = _read_text(ctx, args["path"]).splitlines()
    start = max(args.get("start_line", 1), 1)
    end = min(args.get("end_line", len(lines)), len(lines))
    if start > max(len(lines), 1):
        raise ToolError(f"start_line {start} is past the end of the file ({len(lines)} lines)")
    numbered = "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(start, end + 1))
    return truncate(numbered or "(empty file)", ctx.output_chars)


def _str_replace(ctx: ToolContext, args: dict) -> str:
    path, old, new = args["path"], args["old_str"], args["new_str"]
    text = _read_text(ctx, path)
    count = text.count(old)
    if count == 0:
        raise ToolError("old_str was not found in the file. View the file and copy the text exactly.")
    if count > 1:
        raise ToolError(f"old_str appears {count} times. Include more surrounding lines so it is unique.")
    ctx.sandbox.resolve(path).write_text(text.replace(old, new, 1), encoding="utf-8", newline="")
    return f"Edited {path}."


def _create(ctx: ToolContext, args: dict) -> str:
    p = ctx.sandbox.resolve(args["path"])
    if p.exists():
        raise ToolError(f"{args['path']} already exists. Use str_replace to edit it.")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(args["content"], encoding="utf-8", newline="")
    return f"Created {args['path']}."


view_file = Tool(
    name="view_file",
    description=(
        "Show a file with line numbers, or list a directory. Paths are relative to the "
        "repository root. For large files, pass start_line and end_line."
    ),
    input_schema=schema(
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "description": "1-based first line to show."},
            "end_line": {"type": "integer", "description": "1-based last line to show (inclusive)."},
        },
        ["path"],
    ),
    run=_view,
)

str_replace = Tool(
    name="str_replace",
    description=(
        "Replace one exact occurrence of old_str with new_str in a file. old_str must "
        "match the file byte for byte, including indentation, and must be unique; "
        "otherwise the edit fails and nothing changes. Do not include line numbers "
        "from view_file in old_str."
    ),
    input_schema=schema(
        {
            "path": {"type": "string"},
            "old_str": {"type": "string"},
            "new_str": {"type": "string"},
        },
        ["path", "old_str", "new_str"],
    ),
    run=_str_replace,
    requires_success=True,
)

create_file = Tool(
    name="create_file",
    description="Create a new file with the given content. Fails if the file already exists.",
    input_schema=schema(
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    ),
    run=_create,
    requires_success=True,
)
