"""The git commands boost sessions run."""

from __future__ import annotations

import subprocess
from pathlib import Path


def git(cwd: Path, *args: str) -> str:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8"
        )
    except FileNotFoundError:
        raise ValueError("git isn't installed; boost sessions need it") from None
    if proc.returncode != 0:
        error = (proc.stderr or proc.stdout).strip()
        raise ValueError(f"git {args[0]} failed: {error}")
    return proc.stdout


def repo_top(root: Path) -> Path:
    try:
        top = git(root, "rev-parse", "--show-toplevel").strip()
    except ValueError:
        raise ValueError(
            f"{root} isn't in a git repository: boost keeps every version as a commit"
        ) from None
    return Path(top).resolve()


def main_root(root: Path) -> Path:
    """The harness folder in the main checkout, also when `root` is in a worktree."""
    top = repo_top(root)
    first = git(root, "worktree", "list", "--porcelain").splitlines()[0]
    main_top = Path(first.removeprefix("worktree ")).resolve()
    return main_top / root.relative_to(top)


def changed_files(top: Path) -> list[str]:
    """Modified, added, deleted and untracked files (relative to `top`), without
    Python's bytecode caches."""
    entries = git(top, "status", "--porcelain", "-z", "--untracked-files=all")
    files = []
    parts = iter(entries.split("\0"))
    for entry in parts:
        if not entry:
            continue
        files.append(entry[3:])
        if entry[0] in "RC":  # renamed or copied: the original path comes next
            files.append(next(parts))
    return [f for f in files if not is_bytecode(f)]


def is_bytecode(path: str) -> bool:
    """Python's bytecode caches: never a change to the agent."""
    return "__pycache__" in path.split("/") or path.endswith((".pyc", ".pyo"))
