"""Adapters: bench the agent on something other than tasks.jsonl, e.g. an external
benchmark with its own simulated users and grading.

`[evals] adapter = "my_bench.py"` in harness.toml points at a module with:

    def tasks() -> list[dict]
        The tasks to bench, each a dict with a unique string "id". An "expected"
        entry, if any, is shown in reports.
    async def run(agent: Agent, task: dict) -> Run
        Run the agent on one task and score it (`from nano_harness.evals import Run`).
    def holdout() -> list[dict]            (optional)
        Hidden tasks, same shape: they count in the score but are never shown.

Everything else works as with tasks.jsonl: repeats, reports, the gate, versions.
The adapter is part of the evals, so it's locked like them.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from types import ModuleType

from nano_harness.evals.config import Config
from nano_harness.messages import Usage


@dataclass
class Run:
    """One run of a task, scored by the adapter."""

    score: float | None  # from 0 (failed) to 1; None: the run couldn't be graded
    transcript: str = ""  # the whole run, as shown in reports
    answer: str = ""  # the agent's last message
    details: dict = field(default_factory=dict)  # e.g. a reward breakdown
    usage: Usage = field(default_factory=Usage)  # the agent's tokens
    eval_usage: Usage = field(default_factory=Usage)  # simulated users', judges'
    stop_reason: str | None = None
    turns: int = 0
    error: str | None = None  # why the run failed, if it did


def load_adapter(config: Config) -> ModuleType:
    """Import the adapter as a module of the project (after `load_agent`, which
    puts the project folder on sys.path)."""
    assert config.adapter is not None
    path = config.adapter.relative_to(config.root).with_suffix("")
    module = importlib.import_module(".".join(path.parts))
    missing = [name for name in ("tasks", "run") if not hasattr(module, name)]
    if missing:
        raise ValueError(
            f"adapter {config.adapter.name} has no {' or '.join(missing)}():"
            " see nano_harness.evals.adapter"
        )
    return module
