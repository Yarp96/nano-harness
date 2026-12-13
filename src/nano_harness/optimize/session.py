"""A boost session's record: its versions, kept in `.nh/runs/<session>/session.json`,
the budget left, and the history table shown in reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from nano_harness.evals.config import Config
from nano_harness.optimize.git import main_root

RUNS_DIR = Path(".nh") / "runs"
SESSION_FILE = "session.json"


@dataclass
class Version:
    n: int
    commit: str
    message: str  # what changed and why
    status: str  # "baseline", "pending" (not decided yet), "kept" or "rejected"
    score: float | None = None  # on the visible tasks
    error: str | None = None  # why it couldn't be benched (e.g. the agent didn't load)
    tokens: int = 0  # used to bench it (agent + judge, confirmation runs included)
    agent_tokens: int | None = None  # the agent's tokens per run, in its bench


@dataclass
class Session:
    id: str
    branch: str
    worktree: Path  # the worktree's top folder
    harness: str  # harness.toml's folder, relative to the repository top ("." if same)
    runs: Path  # the main project's .nh/runs/<id>/
    started: str
    finished: str | None = None
    best: int = 0  # the best version so far
    versions: list[Version] = field(default_factory=list)

    @property
    def root(self) -> Path:
        """The harness.toml folder inside the worktree."""
        return self.worktree / self.harness

    def tag(self, n: int) -> str:
        return f"{self.branch}/v{n}"


def save(session: Session) -> None:
    session.runs.mkdir(parents=True, exist_ok=True)
    data = json.dumps(asdict(session), indent=1, default=str, ensure_ascii=False)
    (session.runs / SESSION_FILE).write_text(data, encoding="utf-8")


def all_sessions(root: Path) -> list[Session]:
    """Every session of the project, oldest first."""
    files = (main_root(root) / RUNS_DIR).glob(f"*/{SESSION_FILE}")
    return sorted((_load(f) for f in files), key=lambda s: s.started)


def open_session(root: Path) -> Session | None:
    open_sessions = [s for s in all_sessions(root) if s.finished is None]
    return open_sessions[-1] if open_sessions else None


def require_open(config: Config) -> Session:
    session = open_session(config.root)
    if session is None:
        raise ValueError("No open boost session: start one with `nh boost start`")
    return session


def why_stop(session: Session, config: Config) -> str | None:
    """Why the session can't try another version (a budget is used), or None."""
    tried = len(session.versions) - 1
    if tried >= config.versions:
        return f"all {config.versions} versions of the budget are used"
    used = sum(v.tokens for v in session.versions)
    if config.token_budget is not None and used >= config.token_budget:
        return f"the token budget is used ({used:,} of {config.token_budget:,})"
    streak = 0  # rejections in a row, newest first
    for v in reversed(session.versions[1:]):
        if v.status != "rejected":
            break
        streak += 1
    if config.patience is not None and streak >= config.patience:
        return f"{streak} rejected in a row (patience: {config.patience})"
    return None


def history(session: Session) -> str:
    lines = [
        "## History",
        "",
        "| Version | Score | Status | Tokens | Agent tokens/run | Change |",
        "|---|---|---|---|---|---|",
    ]
    for v in session.versions:
        status = v.status + (" (best)" if v.n == session.best else "")
        change = v.message.splitlines()[0] if v.message else ""
        if v.error:
            change += f" ({v.error})"
        change = change.replace("|", "\\|")
        agent = "-" if v.agent_tokens is None else f"{v.agent_tokens:,}"
        row = (
            f"| v{v.n} | {score_text(v.score)} | {status} | {v.tokens:,}"
            f" | {agent} | {change} |"
        )
        lines.append(row)
    return "\n".join(lines)


def score_text(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _load(path: Path) -> Session:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["worktree"] = Path(data["worktree"])
    data["runs"] = path.parent
    data["versions"] = [Version(**v) for v in data["versions"]]
    return Session(**data)
