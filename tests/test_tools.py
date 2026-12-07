import pytest

from agent.context import truncate
from agent.tools import ToolContext, ToolError
from agent.tools.bash import bash
from agent.tools.files import create_file, str_replace, view_file
from agent.tools.search import search


@pytest.fixture
def ctx(sandbox):
    return ToolContext(sandbox, command_timeout_s=20, output_chars=2000)


def test_truncate_keeps_head_and_tail():
    text = "A" * 100 + "B" * 100
    out = truncate(text, 30)
    assert out.startswith("A" * 10) and out.endswith("B" * 20) and "truncated" in out
    assert truncate("short", 30) == "short"


def test_view_file_numbers_lines(ctx):
    out = view_file.run(ctx, {"path": "pkg/mod.py", "start_line": 2, "end_line": 2})
    assert out == "     2\t    return 1"


def test_view_directory(ctx):
    assert view_file.run(ctx, {"path": "."}) == "pkg/"


def test_path_escape_rejected(ctx):
    with pytest.raises(ValueError):
        view_file.run(ctx, {"path": "../outside.txt"})


def test_str_replace_requires_unique_match(ctx, repo):
    with pytest.raises(ToolError, match="2 times"):
        str_replace.run(ctx, {"path": "pkg/mod.py", "old_str": "return 1", "new_str": "return 2"})
    with pytest.raises(ToolError, match="not found"):
        str_replace.run(ctx, {"path": "pkg/mod.py", "old_str": "nope", "new_str": "x"})
    str_replace.run(ctx, {"path": "pkg/mod.py", "old_str": "def g():\n    return 1", "new_str": "def g():\n    return 2"})
    assert (repo / "pkg/mod.py").read_text(encoding="utf-8").endswith("return 2\n")


def test_create_file_refuses_overwrite(ctx, repo):
    create_file.run(ctx, {"path": "new/a.txt", "content": "hi"})
    assert (repo / "new/a.txt").read_text(encoding="utf-8") == "hi"
    with pytest.raises(ToolError):
        create_file.run(ctx, {"path": "new/a.txt", "content": "again"})


def test_bash_reports_exit_code(ctx):
    out = bash.run(ctx, {"command": "echo hello; exit 3"})
    assert out.startswith("exit_code: 3") and "hello" in out


def test_bash_timeout(ctx):
    out = bash.run(ctx, {"command": "sleep 5", "timeout": 1})
    assert "timed out" in out


def test_search(ctx):
    out = search.run(ctx, {"pattern": "def g", "glob": "*.py"})
    assert "mod.py:4:def g():" in out
    assert search.run(ctx, {"pattern": "zzz_nothing"}) == "No matches."


def test_validate_rejects_bad_input():
    with pytest.raises(ToolError, match="missing"):
        bash.validate({})
    with pytest.raises(ToolError, match="unknown"):
        bash.validate({"command": "ls", "extra": 1})
    with pytest.raises(ToolError, match="integer"):
        bash.validate({"command": "ls", "timeout": "5"})
