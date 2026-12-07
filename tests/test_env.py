from agent.env import load_dotenv


def test_load_dotenv(tmp_path, monkeypatch):
    for k in ("A_KEY", "B_KEY", "EMPTY_KEY", "PRESET_KEY", "Q_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PRESET_KEY", "from-shell")
    env = tmp_path / ".env"
    env.write_text('# comment\nA_KEY=abc\nexport B_KEY = "x=y"\nEMPTY_KEY=\nPRESET_KEY=from-file\nQ_KEY=\'q\'\nnot a line\n',
                   encoding="utf-8")
    loaded = load_dotenv(env)
    import os
    assert sorted(loaded) == ["A_KEY", "B_KEY", "Q_KEY"]
    assert os.environ["A_KEY"] == "abc" and os.environ["B_KEY"] == "x=y" and os.environ["Q_KEY"] == "q"
    assert "EMPTY_KEY" not in os.environ
    assert os.environ["PRESET_KEY"] == "from-shell"
    assert load_dotenv(tmp_path / "missing.env") == []
