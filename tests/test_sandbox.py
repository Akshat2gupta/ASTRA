"""Docker sandbox command lines (Docker itself isn't needed: `_run` is faked)."""

import pytest

from agent import sandbox as sandbox_mod
from agent.sandbox import DockerSandbox, ExecResult, LocalSandbox


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def fake_run(argv, timeout, cwd=None):
        recorded.append(argv)
        return ExecResult(0, "")
    monkeypatch.setattr(sandbox_mod, "_run", fake_run)
    return recorded


def test_verification_sandbox_uses_frozen_image_without_network(calls, tmp_path):
    agent = DockerSandbox(tmp_path / "repo", "python:3.12")
    agent.start()
    agent.freeze(["node_modules"])
    assert any(a[:2] == ["docker", "commit"] for a in calls)
    assert agent.frozen_image

    calls.clear()
    with agent.spawn(tmp_path / "verify", tmp_path / "reports") as v:
        assert v.results_path("suite.xml") == "/results/suite.xml"
    run = next(a for a in calls if a[:2] == ["docker", "run"])
    assert run[run.index("--network") + 1] == "none"
    assert agent.frozen_image in run
    mounts = [run[i + 1] for i, a in enumerate(run) if a == "-v"]
    assert mounts == [f"{(tmp_path / 'verify').resolve()}:/workspace", f"{tmp_path / 'reports'}:/results"]

    calls.clear()
    agent.stop()
    assert ["docker", "rmi", "-f", agent.frozen_image] in calls


def test_local_freeze_and_restore_copy_dependency_dirs(tmp_path):
    repo = tmp_path / "run" / "repo"
    (repo / "node_modules" / "dep").mkdir(parents=True)
    (repo / "node_modules" / "dep" / "index.js").write_text("ok", encoding="utf-8")
    agent = LocalSandbox(repo)
    agent.freeze(["node_modules", "missing_dir"])
    (repo / "node_modules" / "dep" / "index.js").write_text("tampered by the agent", encoding="utf-8")

    work = tmp_path / "run" / "verify" / "tree"
    work.mkdir(parents=True)
    spawned = agent.spawn(work, tmp_path / "reports")
    spawned.restore_env()
    assert (work / "node_modules" / "dep" / "index.js").read_text(encoding="utf-8") == "ok"
    assert spawned.results_path("x.xml").endswith("/reports/x.xml")
