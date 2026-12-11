"""`harness.toml`: where the agent and evals are, the judge model, the budget."""

from __future__ import annotations

import importlib
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from nano_harness.loop import Agent

CONFIG_FILE = "harness.toml"


@dataclass
class Config:
    root: Path  # the folder holding harness.toml; other paths are relative to it
    agent: str  # import path of the Agent, e.g. "my_agent.agent:agent"
    tasks: Path
    rubric: Path | None = None
    checks: Path | None = None
    judge_model: str | None = None
    repeats: int = 1  # runs per task
    concurrency: int = 4  # runs at the same time


def load_config(path: str | Path = CONFIG_FILE) -> Config:
    """Read harness.toml. Raises ValueError with a readable message if invalid."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"No config found at {path}")
    with path.open("rb") as f:
        data = tomllib.load(f)
    root = path.parent
    evals = data.get("evals", {})
    judge = data.get("judge", {})
    boost = data.get("boost", {})

    if "agent" not in data:
        raise ValueError(f'{path.name}: missing `agent = "module:attribute"`')
    if "tasks" not in evals:
        raise ValueError(f"{path.name}: missing `tasks` in [evals]")

    config = Config(
        root=root,
        agent=data["agent"],
        tasks=root / evals["tasks"],
        rubric=root / evals["rubric"] if "rubric" in evals else None,
        checks=root / evals["checks"] if "checks" in evals else None,
        judge_model=judge.get("model"),
        repeats=int(boost.get("repeats", 1)),
        concurrency=int(boost.get("concurrency", 4)),
    )

    if config.rubric is None and config.checks is None:
        raise ValueError(f"{path.name}: [evals] needs a `rubric`, `checks`, or both")
    if config.rubric is not None and config.judge_model is None:
        raise ValueError(f'{path.name}: a rubric needs [judge] model = "provider:..."')
    for file in (config.tasks, config.rubric, config.checks):
        if file is not None and not file.is_file():
            raise ValueError(f"{path.name}: file not found: {file}")
    if config.repeats < 1 or config.concurrency < 1:
        raise ValueError(f"{path.name}: repeats and concurrency must be at least 1")
    return config


def load_agent(config: Config) -> Agent:
    """Import the Agent named in the config, with the config's folder on sys.path."""
    module_name, _, attr = config.agent.partition(":")
    if not attr:
        raise ValueError(f'agent must be "module:attribute", got {config.agent!r}')
    if str(config.root) not in sys.path:
        sys.path.insert(0, str(config.root))
    agent = getattr(importlib.import_module(module_name), attr)
    if not isinstance(agent, Agent):
        raise ValueError(f"{config.agent} is a {type(agent).__name__}, not an Agent")
    return agent
