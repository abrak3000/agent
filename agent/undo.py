"""Manual workspace undo CLI backed by shadow-git snapshots.

Usage examples::

    python -m agent.undo --list
    python -m agent.undo --run 20261125_101500 --list
    python -m agent.undo --run 20261125_101500 --dry-run
    python -m agent.undo --run 20261125_101500 --step 3 --yes
    python -m agent.undo --run 20261125_101500 --all --yes

By default the latest verified snapshot is restored.  ``--step N`` reverts the
paths changed by that step, while ``--all`` restores the run baseline (the real
worktree state captured before the agent started, including pre-existing
uncommitted changes).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from runtime.snapshot_store import (
    DEFAULT_SNAPSHOT_BASE,
    ENV_SNAPSHOT_DIR,
    SnapshotError,
    SnapshotStore,
)


def _resolve_base_dir(raw: str | None) -> Path:
    if raw:
        return Path(raw).expanduser().resolve()
    override = os.environ.get(ENV_SNAPSHOT_DIR)
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_SNAPSHOT_BASE


def _load_manifest_data(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read manifest {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _select_manifests(base_dir: Path, workspace: str) -> list[Path]:
    manifests = SnapshotStore.list_manifests(base_dir)
    if not workspace:
        return manifests
    wanted = str(Path(workspace).expanduser().resolve())
    selected: list[Path] = []
    for path in manifests:
        data = _load_manifest_data(path)
        if str(data.get("workspace", "")) == wanted:
            selected.append(path)
    return selected


def _print_runs(manifests: list[Path]) -> None:
    if not manifests:
        print("No snapshot runs found.")
        return
    print(f"{'RUN ID':<20} {'CREATED':<22} {'STEPS':>5}  WORKSPACE")
    for path in manifests:
        data = _load_manifest_data(path)
        run_id = str(data.get("run_id") or path.parent.name)
        created = str(data.get("created_at") or "")
        steps = len(data.get("steps") or [])
        print(f"{run_id:<20} {created:<22} {steps:>5}  {data.get('workspace', '')}")


def _print_steps(manifest_path: Path) -> None:
    data = _load_manifest_data(manifest_path)
    run_id = str(data.get("run_id") or manifest_path.parent.name)
    steps = data.get("steps") or []
    print(f"Run {run_id}: {len(steps)} step(s)")
    if not steps:
        return
    print(f"{'STEP':>4} {'CHANGED':>7}  VERIFIED  PATHS")
    for item in steps:
        changed = item.get("changed") or []
        paths = ", ".join(str(change.get("path", "")) for change in changed)
        if len(paths) > 100:
            paths = paths[:97] + "..."
        print(
            f"{int(item.get('index', 0)):>4} {len(changed):>7}  "
            f"{'yes' if item.get('verified') else 'no':<8}  {paths}"
        )


def _pick_manifest(
    manifests: list[Path],
    *,
    run_id: str,
    manifest_path: str,
) -> Path:
    if manifest_path:
        path = Path(manifest_path).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Manifest does not exist: {path}")
        return path
    if run_id:
        matches = [p for p in manifests if p.parent.name == run_id]
        if not matches:
            raise SystemExit(f"No snapshot run named {run_id!r} found.")
        return matches[0]
    if not manifests:
        raise SystemExit("No snapshot runs found for this workspace.")
    # Prefer the most recent run by manifest mtime.
    return max(manifests, key=lambda p: p.stat().st_mtime)


def _confirm(prompt: str) -> bool:
    try:
        answer = input(f"{prompt} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes"}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore workspace files from Gemma agent shadow-git snapshots.",
    )
    parser.add_argument("--base-dir", default="", help="Snapshot base directory override.")
    parser.add_argument(
        "--workspace",
        "-w",
        default="",
        help="Only consider runs for this workspace directory.",
    )
    parser.add_argument("--list", action="store_true", help="List snapshot runs.")
    parser.add_argument(
        "--run",
        default="",
        help="Run id to operate on (default: latest run for the workspace).",
    )
    parser.add_argument(
        "--manifest",
        default="",
        help="Path to a specific manifest.json (overrides --run).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Revert the paths changed by this step index.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Restore the run baseline (undo every agent change in this run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be restored without touching files.",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Do not ask for confirmation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    base_dir = _resolve_base_dir(args.base_dir or None)
    manifests = _select_manifests(base_dir, args.workspace)

    if args.list and not args.run and not args.manifest:
        _print_runs(manifests)
        return 0

    manifest_path = _pick_manifest(
        manifests,
        run_id=args.run,
        manifest_path=args.manifest,
    )

    if args.list:
        _print_steps(manifest_path)
        return 0

    if args.step is not None and args.all:
        raise SystemExit("Use either --step or --all, not both.")

    store = SnapshotStore.open_manifest(manifest_path)
    if not store.available:
        raise SystemExit("git is unavailable; cannot restore snapshots.")

    paths: list[str] | None = None
    if args.step is not None:
        step = next((item for item in store.steps if item.index == args.step), None)
        if step is None:
            available = ", ".join(str(item.index) for item in store.steps) or "(none)"
            raise SystemExit(f"Step {args.step} not found. Available steps: {available}.")
        if not step.before:
            raise SystemExit(f"Step {args.step} has no before-snapshot to restore.")
        tree = step.before
        paths = step.changed_paths()
        if not paths:
            print(f"Step {args.step} changed no files.")
            return 0
        target = f"step {args.step} ({len(paths)} path(s))"
    elif args.all:
        if not store.baseline:
            raise SystemExit("This run has no baseline snapshot.")
        tree = store.baseline
        target = "the run baseline (all agent changes)"
    else:
        tree = store.last_verified or store.baseline
        if not tree:
            raise SystemExit("This run has no verified snapshot to restore.")
        target = "the last verified snapshot"

    try:
        if args.dry_run:
            summary = store.restore(tree, paths=paths, dry_run=True)
            print(f"Would restore {target}:")
        else:
            if not args.yes and not _confirm(f"Restore {target}?"):
                print("Aborted.")
                return 1
            summary = store.restore(tree, paths=paths)
            print(f"Restored {target}:")

        print(f"  restored: {len(summary.restored)}")
        for path in summary.restored:
            print(f"    {path}")
        print(f"  deleted : {len(summary.deleted)}")
        for path in summary.deleted:
            print(f"    {path}")
    except SnapshotError as exc:
        print(f"Restore failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
