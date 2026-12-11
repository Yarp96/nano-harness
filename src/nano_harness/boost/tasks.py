"""Load the evals: tasks (tasks.jsonl) and code checks (checks.py)."""

from __future__ import annotations

import importlib.util
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

Check = Callable[[dict, Any], "bool | float | None"]


def load_tasks(path: Path) -> list[dict]:
    """One JSON object per line, each with a unique `id` and a string `input`.

    Other fields (expected, metadata) are kept and passed to the judge and checks.
    """
    tasks: list[dict] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            task = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: invalid JSON ({exc.msg})") from None
        if not isinstance(task, dict):
            raise ValueError(f"{where}: expected a JSON object")
        if not isinstance(task.get("id"), str) or not task["id"]:
            raise ValueError(f"{where}: missing `id`")
        if not isinstance(task.get("input"), str):
            raise ValueError(f"{where}: `input` must be a string")
        if task["id"] in seen:
            raise ValueError(f"{where}: duplicate id {task['id']!r}")
        seen.add(task["id"])
        tasks.append(task)
    if not tasks:
        raise ValueError(f"{path.name}: no tasks")
    return tasks


def load_checks(path: Path) -> dict[str, Check]:
    """Every `check_*` function in the file, in the order they are defined."""
    spec = importlib.util.spec_from_file_location(f"_nh_checks_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Can't load checks from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = {
        name.removeprefix("check_"): fn
        for name, fn in vars(module).items()
        if name.startswith("check_") and inspect.isfunction(fn)
    }
    if not checks:
        raise ValueError(f"{path.name}: no `check_*` functions found")
    return checks
