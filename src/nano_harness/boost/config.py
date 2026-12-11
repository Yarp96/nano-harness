"""`harness.toml`: where the agent and evals are, the judge model, the budget."""

from __future__ import annotations

import importlib
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from nano_harness.loop import Agent

CONFIG_FILE = "harness.toml"


@dataclass
class Config:
    root: Path  # the folder holding harness.toml; other paths are relative to it
    agent: str  # file defining `agent`, e.g. "my_agent/agent.py" (or "...py:name")
    tasks: Path
    rubric: Path | None = None
    checks: Path | None = None
    required: list[str] = field(default_factory=list)  # zero a run if failed
    judge_model: str | None = None
    repeats: int = 1  # runs per task
    concurrency: int = 4  # runs at the same time
    threshold: float = 0.05  # score gain needed to keep a version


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
        raise ValueError(f'{path.name}: missing `agent = "path/to/agent.py"`')
    if "tasks" not in evals:
        raise ValueError(f"{path.name}: missing `tasks` in [evals]")

    config = Config(
        root=root,
        agent=data["agent"],
        tasks=root / evals["tasks"],
        rubric=root / evals["rubric"] if "rubric" in evals else None,
        checks=root / evals["checks"] if "checks" in evals else None,
        required=list(evals.get("required", [])),
        judge_model=judge.get("model"),
        repeats=int(boost.get("repeats", 1)),
        concurrency=int(boost.get("concurrency", 4)),
        threshold=float(boost.get("threshold", 0.05)),
    )

    if config.rubric is None and config.checks is None:
        raise ValueError(f"{path.name}: [evals] needs a `rubric`, `checks`, or both")
    if config.required and config.checks is None:
        raise ValueError(f"{path.name}: `required` checks need a `checks` file")
    if config.rubric is not None and config.judge_model is None:
        raise ValueError(f'{path.name}: a rubric needs [judge] model = "provider:..."')
    for file in (config.tasks, config.rubric, config.checks):
        if file is not None and not file.is_file():
            raise ValueError(f"{path.name}: file not found: {file}")
    if config.repeats < 1 or config.concurrency < 1:
        raise ValueError(f"{path.name}: repeats and concurrency must be at least 1")
    return config


def load_agent(config: Config) -> Agent:
    """Import the Agent from the file named in the config.

    `agent = "my_agent/agent.py"` uses the variable named `agent` in that file;
    `agent = "my_agent/agent.py:support"` uses the variable `support`.
    """
    path_text, colon, name = config.agent.rpartition(":")
    if not (colon and name.isidentifier()):  # no ":name" (or a Windows drive colon)
        path_text, name = config.agent, "agent"
    path = (config.root / path_text).resolve()
    if path.suffix != ".py" or not path.is_file():
        raise ValueError(f"agent: no Python file at {path}")
    if not path.is_relative_to(config.root):
        raise ValueError(f"agent: {path} is outside the project folder {config.root}")

    # Import it as a module of the project (my_agent/agent.py -> my_agent.agent), so
    # its own imports like `from my_agent.tools import ...` resolve from the project
    # folder. That folder isn't on sys.path when `nh` runs, hence the insert.
    module_name = ".".join(path.relative_to(config.root).with_suffix("").parts)
    if str(config.root) not in sys.path:
        sys.path.insert(0, str(config.root))
    module = importlib.import_module(module_name)
    if not hasattr(module, name):
        raise ValueError(f"agent: {path_text} has no variable `{name}`")
    agent = getattr(module, name)
    if not isinstance(agent, Agent):
        kind = type(agent).__name__
        raise ValueError(f"agent: `{name}` in {path_text} is a {kind}, not an Agent")
    return agent
