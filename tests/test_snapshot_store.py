"""Tests for the shadow-git snapshot store."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat

from runtime.snapshot_store import SnapshotStore


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_baseline_diff_restore_and_new_file_deletion(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write(workspace / "app.py", "print('one')\n")
    _write(workspace / "old.txt", "keep me\n")

    store = SnapshotStore(workspace, run_id="run1", base_dir=tmp_path / "snaps")
    baseline = store.start()
    assert baseline

    # A tool-like edit plus a shell-like edit and a new file.
    _write(workspace / "app.py", "print('two')\n")
    _write(workspace / "new.txt", "created\n")
    after = store.capture()
    assert after

    changes = store.changed(baseline, after)
    statuses = {change.path: change.status for change in changes}
    assert statuses == {"app.py": "M", "new.txt": "A"}

    summary = store.restore(baseline)
    assert (workspace / "app.py").read_text(encoding="utf-8") == "print('one')\n"
    assert not (workspace / "new.txt").exists()
    assert (workspace / "old.txt").read_text(encoding="utf-8") == "keep me\n"
    assert "app.py" in summary.restored
    assert "new.txt" in summary.deleted


def test_restore_step_paths_only(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write(workspace / "a.txt", "a0\n")
    _write(workspace / "b.txt", "b0\n")

    store = SnapshotStore(workspace, run_id="run2", base_dir=tmp_path / "snaps")
    before = store.start()
    _write(workspace / "a.txt", "a1\n")
    _write(workspace / "b.txt", "b1\n")
    after = store.capture()
    step = store.record_step(0, before, after)
    assert {item["path"] for item in step.changed} == {"a.txt", "b.txt"}

    _write(workspace / "a.txt", "a2\n")
    summary = store.restore(before, paths=["a.txt"])
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "a0\n"
    # b.txt was outside the requested path set and keeps its later value.
    assert (workspace / "b.txt").read_text(encoding="utf-8") == "b1\n"
    assert summary.restored == ("a.txt",)


def test_mode_preservation_and_manifest_reopen(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    secret = workspace / "secret.txt"
    _write(secret, "original\n")
    os.chmod(secret, 0o600)

    store = SnapshotStore(workspace, run_id="run3", base_dir=tmp_path / "snaps")
    baseline = store.start()
    assert baseline

    secret.write_text("changed\n", encoding="utf-8")
    os.chmod(secret, 0o644)
    store.capture()
    store.restore(baseline)

    assert secret.read_text(encoding="utf-8") == "original\n"
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600

    reopened = SnapshotStore.open_manifest(store.manifest_path)
    assert reopened.run_id == "run3"
    assert reopened.baseline == baseline
    data = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    assert data["workspace"] == str(workspace)


def test_gitignored_files_are_not_touched(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write(workspace / ".gitignore", "ignored.txt\n")
    _write(workspace / "tracked.txt", "v1\n")
    _write(workspace / "ignored.txt", "private\n")

    store = SnapshotStore(workspace, run_id="run4", base_dir=tmp_path / "snaps")
    baseline = store.start()
    assert baseline

    _write(workspace / "tracked.txt", "v2\n")
    _write(workspace / "ignored.txt", "changed privately\n")
    store.capture()
    store.restore(baseline)

    assert (workspace / "tracked.txt").read_text(encoding="utf-8") == "v1\n"
    assert (workspace / "ignored.txt").read_text(encoding="utf-8") == "changed privately\n"


def test_dry_run_does_not_modify_files(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write(workspace / "f.txt", "v1\n")

    store = SnapshotStore(workspace, run_id="run5", base_dir=tmp_path / "snaps")
    baseline = store.start()
    _write(workspace / "f.txt", "v2\n")
    store.capture()

    summary = store.restore(baseline, dry_run=True)
    assert (workspace / "f.txt").read_text(encoding="utf-8") == "v2\n"
    assert summary.restored == ("f.txt",)
