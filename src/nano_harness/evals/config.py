"""`harness.toml`: where the agent and evals are, the judge model, the budget."""

from __future__ import annotations

import importlib
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from nano_harness.loop import Agent

CONFIG_FILE = "harness.toml"

# Project folders load_agent has imported from (the main folder, worktrees)
_project_roots: set[Path] = set()


@dataclass
class Config:
    root: Path  # the folder holding harness.toml; other paths are relative to it
    agent: str  # file defining `agent`, e.g. "my_agent/agent.py" (or "...py:name")
    tasks: Path | None = None  # tasks.jsonl, or else an adapter runs the tasks
    adapter: Path | None = None  # a module that lists, runs and scores tasks
    checks: Path | None = None
    holdout: Path | None = None  # hidden tasks: count in the score, never shown
    required: list[str] = field(default_factory=list)  # zero a run if failed
    timeout: float | None = 300.0  # seconds one run may take (None: no limit)
    judge_model: str | None = None
    judge_prompt: Path | None = None  # how the judge grades a run
    judge_cases: Path | None = None  # runs graded by the user, to check the judge
    judge_holdout: Path | None = None  # more of them, never shown
    repeats: int = 1  # runs per task
    concurrency: int = 4  # runs at the same time
    threshold: float = 0.05  # score gain needed to keep a version
    clear_win: float = 0.10  # a gain this big is kept even if luck isn't ruled out
    hidden_margin: float = 0.01  # a hidden-task dip this small is noise, not a fail
    confirm_runs: int = 2  # extra runs of changed tasks when luck is unclear (0: off)
    versions: int = 3  # changes a boost session may try
    token_budget: int | None = None  # tokens a session may use (agent + judge)
    patience: int | None = None  # stop after this many rejections in a row
    editable: list[str] = field(default_factory=list)  # paths /boost-agent may change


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
    if "tasks" not in evals and "adapter" not in evals:
        raise ValueError(f"{path.name}: missing `tasks` (or an `adapter`) in [evals]")
    if "rubric" in evals:
        raise ValueError(f"{path.name}: `rubric` in [evals] is now `prompt` in [judge]")
    if "adapter" in evals and (
        evals.keys() & {"tasks", "checks", "holdout"} or "prompt" in judge
    ):
        raise ValueError(
            f"{path.name}: with an `adapter`, it runs and scores the tasks: remove"
            " tasks, checks and holdout from [evals], and prompt from [judge]"
        )

    config = Config(
        root=root,
        agent=data["agent"],
        tasks=root / evals["tasks"] if "tasks" in evals else None,
        adapter=root / evals["adapter"] if "adapter" in evals else None,
        checks=root / evals["checks"] if "checks" in evals else None,
        holdout=root / evals["holdout"] if "holdout" in evals else None,
        required=list(evals.get("required", [])),
        timeout=float(evals["timeout"]) if "timeout" in evals else 300.0,
        judge_model=judge.get("model"),
        judge_prompt=root / judge["prompt"] if "prompt" in judge else None,
        judge_cases=root / judge["cases"] if "cases" in judge else None,
        judge_holdout=root / judge["holdout"] if "holdout" in judge else None,
        # Run settings belong in [evals]; [boost] is still read for older files
        repeats=int(evals.get("repeats", boost.get("repeats", 1))),
        concurrency=int(evals.get("concurrency", boost.get("concurrency", 4))),
        threshold=float(boost.get("threshold", 0.05)),
        clear_win=float(boost.get("clear_win", 0.10)),
        hidden_margin=float(boost.get("hidden_margin", 0.01)),
        confirm_runs=int(boost.get("confirm_runs", 2)),
        versions=int(boost.get("versions", 3)),
        token_budget=int(boost["token_budget"]) if "token_budget" in boost else None,
        patience=int(boost["patience"]) if "patience" in boost else None,
        editable=list(boost.get("editable", [])),
    )

    if config.adapter is None and config.judge_prompt is None and config.checks is None:
        raise ValueError(
            f"{path.name}: needs a judge prompt ([judge] prompt), checks, or both"
        )
    if config.timeout is not None and config.timeout <= 0:
        raise ValueError(f"{path.name}: timeout must be more than 0 seconds")
    if config.required and config.checks is None:
        raise ValueError(f"{path.name}: `required` checks need a `checks` file")
    if config.judge_prompt is not None and config.judge_model is None:
        raise ValueError(
            f'{path.name}: a judge prompt needs [judge] model = "provider:..."'
        )
    evals_files = [config.tasks, config.adapter, config.judge_prompt, config.checks]
    # The cases file may not exist yet: `nh judge accept` creates it
    for file in (*evals_files, config.holdout, config.judge_holdout):
        if file is not None and not file.is_file():
            raise ValueError(f"{path.name}: file not found: {file}")
    counts = [config.repeats, config.concurrency, config.versions, config.patience]
    if any(n is not None and n < 1 for n in counts):
        raise ValueError(
            f"{path.name}: repeats, concurrency, versions and patience must be"
            " at least 1"
        )
    if config.token_budget is not None and config.token_budget < 1:
        raise ValueError(f"{path.name}: token_budget must be at least 1")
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
    # folder. That folder isn't on sys.path when `nh` runs, hence the insert. It goes
    # first, and every module from a project copy is imported fresh, so this copy wins
    # over another one loaded earlier (a boost worktree vs an earlier version).
    module_name = ".".join(path.relative_to(config.root).with_suffix("").parts)
    root = str(config.root)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    _project_roots.add(config.root)
    _forget_project_modules()
    importlib.invalidate_caches()  # files may have changed since the last import
    module = importlib.import_module(module_name)
    if not hasattr(module, name):
        raise ValueError(f"agent: {path_text} has no variable `{name}`")
    agent = getattr(module, name)
    if not isinstance(agent, Agent):
        kind = type(agent).__name__
        raise ValueError(f"agent: `{name}` in {path_text} is a {kind}, not an Agent")
    return agent


# --- Helpers ---


def _forget_project_modules() -> None:
    """Unload every module imported from a project folder (the agent's package, and
    any other file it imports there), so the next import reads the copy being loaded.
    Installed packages and nano-harness itself stay loaded."""
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] == "nano_harness":
            continue
        file = getattr(module, "__file__", None)
        # A package without __init__.py has no file, only folders
        places = [file] if file else list(getattr(module, "__path__", None) or [])
        for place in places:
            path = Path(place)
            if "site-packages" not in path.parts and any(
                path.is_relative_to(r) for r in _project_roots
            ):
                del sys.modules[name]
                break
