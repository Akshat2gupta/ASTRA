from agent import workspace


def test_diff_contains_only_agent_edits(repo, tmp_path_factory):
    (repo / "dirty.txt").write_text("uncommitted\n", encoding="utf-8")
    run_dir = tmp_path_factory.mktemp("run")
    copy = workspace.prepare_local(repo, run_dir)
    assert workspace.diff(copy) == ""
    (copy / "pkg/mod.py").write_text("changed\n", encoding="utf-8")
    patch = workspace.diff(copy)
    assert "pkg/mod.py" in patch and "dirty.txt" not in patch
    # The original is untouched.
    assert "def f" in (repo / "pkg/mod.py").read_text(encoding="utf-8")


def test_diff_leaves_index_unstaged(repo, tmp_path_factory):
    import subprocess
    copy = workspace.prepare_local(repo, tmp_path_factory.mktemp("run"))
    (copy / "pkg/mod.py").write_text("changed\n", encoding="utf-8")
    (copy / "new.py").write_text("x = 1\n", encoding="utf-8")
    assert "new.py" in workspace.diff(copy)
    assert workspace.changed_files(copy) == ["new.py", "pkg/mod.py"]
    status = subprocess.run(["git", "status", "--porcelain"], cwd=copy, capture_output=True, text=True).stdout
    # Nothing staged: the agent's own `git diff` still shows its edits.
    assert status.splitlines() == [" M pkg/mod.py", "?? new.py"]


def test_ignored_build_artifacts_are_snapshotted_and_overlaid(tmp_path):
    src = tmp_path / "src"
    (src / "pkg").mkdir(parents=True)
    (src / ".gitignore").write_text("*.so\n_version.py\nbuild/\n", encoding="utf-8")
    (src / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    copy = workspace.prepare_local(src, tmp_path / "run")
    # What an editable install leaves behind:
    (copy / "pkg" / "_speedups.so").write_bytes(b"\x7fELF")
    (copy / "pkg" / "_version.py").write_text("version = '1.0'\n", encoding="utf-8")
    (copy / "pkg.egg-info").mkdir()
    (copy / "pkg.egg-info" / "PKG-INFO").write_text("Name: pkg\n", encoding="utf-8")
    (copy / "build" / "temp").mkdir(parents=True)
    (copy / "build" / "temp" / "x.o").write_bytes(b"obj")
    (copy / "pkg" / "__pycache__").mkdir()
    (copy / "pkg" / "__pycache__" / "a.pyc").write_bytes(b"pyc")

    overlay = tmp_path / "overlay"
    copied = workspace.snapshot_ignored(copy, overlay)
    assert sorted(copied) == ["pkg.egg-info/", "pkg/_speedups.so", "pkg/_version.py"]
    assert not (overlay / "build").exists() and not (overlay / "pkg" / "__pycache__").exists()

    dest = tmp_path / "checkout"
    workspace.checkout(copy, workspace.baseline_tree(copy), dest)
    (dest / "pkg" / "_version.py").write_text("tracked in this tree\n", encoding="utf-8")
    workspace.apply_overlay(overlay, dest)
    assert (dest / "pkg" / "_speedups.so").read_bytes() == b"\x7fELF"
    assert (dest / "pkg.egg-info" / "PKG-INFO").exists()
    assert (dest / "pkg" / "_version.py").read_text(encoding="utf-8") == "tracked in this tree\n"  # not replaced
