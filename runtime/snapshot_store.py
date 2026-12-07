"""Shadow-git workspace snapshots for step-level rollback.

The store keeps a private Git object database *outside* the workspace, points
``--work-tree`` at the workspace, and records snapshots as bare tree hashes
(``git write-tree``).  It never creates commits, never touches the user's
``.git`` directory, index, branches, or HEAD.

This mirrors the approach used by OpenCode: capture the worktree before and
after a model step, remember which paths changed, and restore a tree on demand.
Unlike a tool-level checkpoint, shell-driven edits (``sed -i``, formatters,
code generators) are captured too, because the snapshot is taken from disk.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time
from typing import Iterator, Sequence

DEFAULT_SNAPSHOT_BASE = Path(__file__).resolve().parent.parent / "data" / "snapshots"
ENV_SNAPSHOT_DIR = "GEMMA_SNAPSHOT_DIR"
DEFAULT_MAX_UNTRACKED_BYTES = 2 * 1024 * 1024
DEFAULT_RETENTION_DAYS = 7
GIT_TIMEOUT_SECONDS = 120.0
_LOCK_TIMEOUT_SECONDS = 60.0

_TREE_RE = re.compile(r"^[0-9a-f]{40,64}$")

# Paths that are workspace runtime noise or secrets.  This is data hygiene for
# snapshots, not a security boundary.
_EXCLUDE_PATTERNS = (
    ".git/",
    ".venv/",
    "venv/",
    "node_modules/",
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "dist/",
    "build/",
    "target/",
    ".idea/",
    ".DS_Store",
    "data/snapshots/",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
)

_UNUSUAL_MODES = frozenset({0o600, 0o640, 0o664, 0o660, 0o700, 0o750, 0o770})


class SnapshotError(RuntimeError):
    """Raised when the shadow repository cannot capture or restore a snapshot."""


@dataclass(frozen=True, slots=True)
class PathChange:
    """Single worktree-relative path difference between two snapshots."""

    path: str
    status: str  # "A" (added), "M" (modified), "D" (deleted), "T" (type change)

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "status": self.status}


@dataclass(slots=True)
class SnapshotStep:
    """Snapshot pair recorded around one orchestrator step."""

    index: int
    before: str | None
    after: str | None
    changed: list[dict[str, str]] = field(default_factory=list)
    verified: bool = False
    timestamp: str = ""

    def changed_paths(self) -> list[str]:
        return [item["path"] for item in self.changed]


@dataclass(frozen=True, slots=True)
class RestoreSummary:
    """Paths touched by :meth:`SnapshotStore.restore`."""

    restored: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()

    @property
    def changed(self) -> tuple[str, ...]:
        return self.restored + self.deleted


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _workspace_key(workspace_root: Path) -> str:
    return hashlib.sha1(str(workspace_root).encode("utf-8")).hexdigest()[:12]


def _default_base_dir() -> Path:
    override = os.environ.get(ENV_SNAPSHOT_DIR)
    return Path(override).expanduser().resolve() if override else DEFAULT_SNAPSHOT_BASE


class SnapshotStore:
    """Per-run shadow-git snapshot store with an on-disk manifest."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        run_id: str | None = None,
        base_dir: str | Path | None = None,
        max_untracked_bytes: int = DEFAULT_MAX_UNTRACKED_BYTES,
        retention_days: int = DEFAULT_RETENTION_DAYS,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_dir = Path(base_dir).expanduser().resolve() if base_dir else _default_base_dir()
        self.workspace_key = _workspace_key(self.workspace_root)
        self.run_dir = self.base_dir / self.workspace_key / self.run_id
        self.git_dir = self.run_dir / "git"
        self.manifest_path = self.run_dir / "manifest.json"
        self.max_untracked_bytes = max(0, int(max_untracked_bytes))
        self.retention_days = max(0, int(retention_days))
        self.created_at = _now_iso()

        self.baseline: str | None = None
        self.last_verified: str | None = None
        self.steps: list[SnapshotStep] = []

        self._available: bool | None = None
        self._ready = False
        self._last_error = ""
        self._lock_handle: object | None = None

    # ------------------------------------------------------------------
    # Availability / lifecycle
    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        """Whether snapshots can be used at all in this environment."""
        if self._available is None:
            self._available = (
                self.workspace_root.is_dir()
                and shutil.which("git") is not None
            )
        return self._available

    @property
    def last_error(self) -> str:
        return self._last_error

    def _disable(self, message: str) -> None:
        self._last_error = message
        self._available = False

    def disable(self, message: str) -> None:
        """Mark snapshots unavailable after an unrecoverable git error."""
        self._disable(message)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize snapshot operations across processes for this run."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.run_dir / ".snapshot.lock"
        handle = lock_path.open("a+b")
        try:
            try:
                import fcntl
            except ImportError:  # pragma: no cover - non-POSIX fallback
                yield
                return

            deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise SnapshotError("Timed out waiting for the snapshot lock.")
                    time.sleep(0.05)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.mkdir(parents=True, exist_ok=True)
            self._git(["init", "--quiet"], check=True)
            self._git(["config", "core.autocrlf", "false"], check=False)
            self._git(["config", "core.symlinks", "true"], check=False)
            self._git(["config", "core.fsmonitor", "false"], check=False)
            self._git(["config", "core.untrackedCache", "true"], check=False)
        self._write_exclude()
        self._ready = True

    def _write_exclude(self) -> None:
        info_dir = self.git_dir / "info"
        info_dir.mkdir(parents=True, exist_ok=True)
        patterns = list(_EXCLUDE_PATTERNS)
        # Never snapshot our own object store if it happens to sit in the workspace.
        try:
            rel = self.base_dir.relative_to(self.workspace_root).as_posix()
            if rel and rel != ".":
                patterns.append(f"{rel}/")
        except ValueError:
            pass
        (info_dir / "exclude").write_text(
            "# gemma-agent shadow snapshots\n" + "\n".join(patterns) + "\n",
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Git plumbing
    # ------------------------------------------------------------------
    def _git(
        self,
        args: Sequence[str],
        *,
        input_bytes: bytes | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        command = [
            "git",
            f"--git-dir={self.git_dir}",
            f"--work-tree={self.workspace_root}",
            *args,
        ]
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_PAGER"] = "cat"
        env["LC_ALL"] = "C"
        try:
            proc = subprocess.run(
                command,
                cwd=str(self.workspace_root),
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=GIT_TIMEOUT_SECONDS,
                env=env,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SnapshotError(f"git failed to start: {exc}") from exc
        if check and proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SnapshotError(
                f"git {' '.join(args)} failed with exit code {proc.returncode}: {stderr[:500]}"
            )
        return proc

    @staticmethod
    def _split_z(raw: bytes) -> list[str]:
        return [item.decode("utf-8", errors="surrogateescape") for item in raw.split(b"\0") if item]

    def _candidate_paths(self) -> list[str]:
        """Files to stage: new untracked (size-capped) and modified tracked paths."""
        untracked = self._split_z(
            self._git(
                ["ls-files", "--others", "--exclude-standard", "-z"],
                check=True,
            ).stdout
        )
        modified = self._split_z(
            self._git(["diff-files", "--name-only", "-z"], check=True).stdout
        )

        selected: list[str] = []
        for rel in modified:
            selected.append(rel)

        for rel in untracked:
            absolute = self._safe_join(rel)
            if absolute is None:
                continue
            try:
                info = absolute.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size > self.max_untracked_bytes:
                continue
            selected.append(rel)

        # De-duplicate while preserving order.
        return list(dict.fromkeys(selected))

    def _safe_join(self, relative: str) -> Path | None:
        """Resolve a git-relative path and keep it inside the workspace."""
        candidate = (self.workspace_root / relative).resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError:
            return None
        return candidate

    def _stage(self, paths: Sequence[str]) -> None:
        if not paths:
            return
        payload = b"".join(path.encode("utf-8", errors="surrogateescape") + b"\0" for path in paths)
        self._git(
            [
                "add",
                "-A",
                "--pathspec-from-file=-",
                "--pathspec-file-nul",
            ],
            input_bytes=payload,
            check=True,
        )

    def _capture_locked(self) -> str:
        self._ensure_ready()
        paths = self._candidate_paths()
        self._stage(paths)
        tree = self._git(["write-tree"], check=True).stdout.decode().strip()
        if not _TREE_RE.match(tree):
            raise SnapshotError(f"git write-tree returned an invalid tree id: {tree!r}")
        self._record_modes(tree, paths)
        return tree

    def capture(self) -> str | None:
        """Capture the current worktree and return its tree hash."""
        if not self.available:
            return None
        try:
            with self._locked():
                return self._capture_locked()
        except SnapshotError as exc:
            self._disable(f"Snapshot capture disabled: {exc}")
            return None
        except OSError as exc:
            self._disable(f"Snapshot capture disabled: {exc}")
            return None

    # ------------------------------------------------------------------
    # Diff / restore
    # ------------------------------------------------------------------
    def changed(self, before: str, after: str) -> list[PathChange]:
        """Return path statuses between two trees."""
        if not before or not after:
            return []
        if not self.available:
            return []
        raw = self._git(
            ["diff", "--name-status", "--no-renames", "-z", before, after],
            check=False,
        ).stdout
        parts = self._split_z(raw)
        changes: list[PathChange] = []
        for index in range(0, len(parts) - 1, 2):
            status = parts[index][:1]
            path = parts[index + 1]
            if status and path:
                changes.append(PathChange(path=path, status=status))
        return changes

    def _tree_files(self, tree: str) -> set[str]:
        raw = self._git(["ls-tree", "-r", "-z", "--name-only", tree], check=True).stdout
        return set(self._split_z(raw))

    def _mode_map(self, tree: str) -> dict[str, int]:
        path = self.run_dir / "modes" / f"{tree}.json"
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return {str(k): int(v) for k, v in data.items()} if isinstance(data, dict) else {}

    def _record_modes(self, tree: str, paths: Sequence[str]) -> None:
        modes: dict[str, int] = {}
        for rel in paths:
            absolute = self._safe_join(rel)
            if absolute is None:
                continue
            try:
                info = absolute.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            mode = stat.S_IMODE(info.st_mode)
            if mode not in {0o644, 0o755}:
                modes[rel] = mode
        if not modes:
            return
        modes_dir = self.run_dir / "modes"
        modes_dir.mkdir(parents=True, exist_ok=True)
        target = modes_dir / f"{tree}.json"
        target.write_text(json.dumps(modes, sort_keys=True), encoding="utf-8")

    def _apply_modes(self, tree: str, paths: Sequence[str]) -> None:
        modes = self._mode_map(tree)
        if not modes:
            return
        allowed = set(paths)
        for rel, mode in modes.items():
            if allowed and rel not in allowed:
                continue
            absolute = self._safe_join(rel)
            if absolute is None or not absolute.is_file():
                continue
            try:
                os.chmod(absolute, mode)
            except OSError:
                continue

    def preview(self, tree: str) -> list[PathChange]:
        """Return what restoring ``tree`` would change, without touching files."""
        if not self.available:
            return []
        try:
            with self._locked():
                current = self._capture_locked()
                return self.changed(tree, current)
        except (SnapshotError, OSError) as exc:
            self._disable(f"Snapshot preview disabled: {exc}")
            return []

    def restore(
        self,
        tree: str,
        *,
        paths: Sequence[str] | None = None,
        dry_run: bool = False,
    ) -> RestoreSummary:
        """Restore a snapshot tree, optionally limited to ``paths``."""
        if not _TREE_RE.match(tree or ""):
            raise SnapshotError(f"Invalid snapshot tree id: {tree!r}")
        if not self.available:
            raise SnapshotError("Snapshots are unavailable; cannot restore.")

        with self._locked():
            current = self._capture_locked()
            changes = self.changed(tree, current)
            if paths is not None:
                allowed = {str(item).replace(os.sep, "/") for item in paths}
                changes = [change for change in changes if change.path in allowed]

            if not changes:
                self.last_verified = tree
                self._safe_save_manifest()
                return RestoreSummary()

            if dry_run:
                return RestoreSummary(
                    restored=tuple(c.path for c in changes if c.status != "A"),
                    deleted=tuple(c.path for c in changes if c.status == "A"),
                )

            target_files = self._tree_files(tree)
            restored: list[str] = []
            deleted: list[str] = []

            if paths is None:
                self._git(["read-tree", tree], check=True)
                self._git(["checkout-index", "-a", "-f"], check=True)
                restored.extend(sorted(target_files))
            else:
                relative = [
                    change.path
                    for change in changes
                    if change.path in target_files
                ]
                if relative:
                    self._git(["checkout", tree, "--", *relative], check=True)
                    restored.extend(relative)

                # ``read-tree`` keeps the index in sync with the target tree, so
                # a later capture does not see the restored files as modified.
                self._git(["read-tree", tree], check=True)

            for change in changes:
                if change.status != "A":
                    continue
                if change.path in target_files:
                    continue
                absolute = self._safe_join(change.path)
                if absolute is None:
                    continue
                if absolute.is_file() or absolute.is_symlink():
                    absolute.unlink()
                    deleted.append(change.path)
                elif absolute.is_dir():
                    try:
                        absolute.rmdir()
                        deleted.append(change.path)
                    except OSError:
                        pass

            self._apply_modes(tree, sorted(target_files))
            self.last_verified = tree
            self._safe_save_manifest()
            return RestoreSummary(
                restored=tuple(restored),
                deleted=tuple(deleted),
            )

    def _safe_save_manifest(self) -> None:
        try:
            self.save_manifest()
        except OSError as exc:
            self._disable(f"Snapshot manifest write disabled: {exc}")

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------
    def start(self) -> str | None:
        """Capture the run baseline (the real, possibly dirty, worktree)."""
        self.baseline = self.capture()
        self.last_verified = self.baseline
        self._safe_save_manifest()
        return self.baseline

    def record_step(self, index: int, before: str | None, after: str | None) -> SnapshotStep:
        changed = self.changed(before, after) if before and after else []
        step = SnapshotStep(
            index=index,
            before=before,
            after=after,
            changed=[change.to_dict() for change in changed],
            timestamp=_now_iso(),
        )
        self.steps.append(step)
        self._safe_save_manifest()
        return step

    def mark_verified(self, tree: str | None) -> None:
        self.last_verified = tree
        for step in reversed(self.steps):
            if step.after == tree:
                step.verified = True
                break
        self._safe_save_manifest()

    def save_manifest(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": self.run_id,
            "workspace": str(self.workspace_root),
            "created_at": self.created_at,
            "baseline": self.baseline,
            "last_verified": self.last_verified,
            "steps": [
                {
                    "index": step.index,
                    "before": step.before,
                    "after": step.after,
                    "changed": step.changed,
                    "verified": step.verified,
                    "timestamp": step.timestamp,
                }
                for step in self.steps
            ],
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.manifest_path)

    @classmethod
    def open_manifest(cls, manifest_path: str | Path) -> SnapshotStore:
        """Re-open a persisted run for undo after the agent process has exited."""
        path = Path(manifest_path).expanduser().resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        base_dir = path.parents[2]
        store = cls(
            data["workspace"],
            run_id=str(data.get("run_id") or path.parent.name),
            base_dir=base_dir,
        )
        store.created_at = str(data.get("created_at") or store.created_at)
        store.baseline = data.get("baseline")
        store.last_verified = data.get("last_verified")
        store.steps = [
            SnapshotStep(
                index=int(item.get("index", 0)),
                before=item.get("before"),
                after=item.get("after"),
                changed=list(item.get("changed") or []),
                verified=bool(item.get("verified")),
                timestamp=str(item.get("timestamp") or ""),
            )
            for item in data.get("steps", [])
        ]
        return store

    @staticmethod
    def list_manifests(base_dir: str | Path | None = None) -> list[Path]:
        root = Path(base_dir).expanduser().resolve() if base_dir else _default_base_dir()
        if not root.is_dir():
            return []
        return sorted(root.glob("*/*/manifest.json"))

    @staticmethod
    def prune(base_dir: str | Path | None = None, *, retention_days: int = DEFAULT_RETENTION_DAYS) -> list[str]:
        """Delete snapshot runs older than ``retention_days``."""
        if retention_days <= 0:
            return []
        root = Path(base_dir).expanduser().resolve() if base_dir else _default_base_dir()
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        removed: list[str] = []
        for manifest in SnapshotStore.list_manifests(root):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                created = datetime.fromisoformat(str(data.get("created_at")))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if created >= cutoff:
                continue
            try:
                shutil.rmtree(manifest.parent)
                removed.append(str(manifest.parent))
            except OSError:
                continue
        return removed
