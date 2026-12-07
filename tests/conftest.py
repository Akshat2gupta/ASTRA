import sys
from pathlib import Path

import pytest

from agent.sandbox import LocalSandbox


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def f():\n    return 1\n\ndef g():\n    return 1\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def sandbox(repo: Path) -> LocalSandbox:
    return LocalSandbox(repo)
