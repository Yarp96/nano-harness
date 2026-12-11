"""`nh boost`: each version of the agent is a git commit, kept only if it scores better.

A session works on the branch `boost/<session>`, checked out in a worktree next to the
project (`../<repo>.boost-<session>/`), so the main folder stays free. Every version
is a commit tagged `boost/<session>/vN`; v0 is the starting point.

- `start`: branch, worktree and tag v0, then a baseline bench.
- `commit`: refuses changes outside the `editable` paths, then commits and tags.
- `decide`: benches the new version and runs the gate against the best one so far.
  Kept: the branch stays. Rejected: the branch moves back to the best version, and
  the rejected commit stays reachable by its tag.
- `finish`: writes summary.md and closes the session; can remove the worktree.

Results live in the main project's `.nh/runs/<session>/vN/`, so removing the worktree
keeps them. Benches run in this process, on the worktree's copy of the agent.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from nano_harness.boost.config import CONFIG_FILE, Config, load_agent, load_config
from nano_harness.boost.gate import Comparison, compare, format_comparison, load_runs
from nano_harness.boost.runner import BenchResult, CheckError, RunRecord, bench
from nano_harness.errors import AuthError

RUNS_DIR = Path(".nh") / "runs"
SESSION_FILE = "session.json"

OnRun = Callable[[RunRecord], None]


@dataclass
class Version:
    n: int
    commit: str
    message: str  # what changed and why
    status: str  # "baseline", "pending" (not decided yet), "kept" or "rejected"
    score: float | None = None
    error: str | None = None  # why it couldn't be benched (e.g. the agent didn't load)
    tokens: int = 0  # used to bench it (agent + judge, confirmation runs included)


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


@dataclass
class Decision:
    version: Version
    best: Version  # the best version after deciding
    comparison: Comparison | None = None  # None if the version couldn't be benched
    result: BenchResult | None = None


async def start(
    config: Config, name: str | None = None, on_run: OnRun | None = None
) -> tuple[Session, BenchResult]:
    """Create the branch, the worktree and tag v0, then bench the baseline."""
    _check_editable(config)
    if _main_root(config.root) != config.root:
        raise ValueError("Start a boost session from the main project, not a worktree")
    open_session = _open_session(config.root)
    if open_session is not None:
        raise ValueError(
            f"Boost session {open_session.id} is still open: finish it first"
            " (nh boost finish)"
        )
    session_id = name or datetime.now().strftime("%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[\w.-]+", session_id):
        raise ValueError(f"Session names may use letters, digits, - _ . only: {name!r}")
    runs = config.root / RUNS_DIR / session_id
    if runs.exists():
        raise ValueError(f"A boost session named {session_id} already exists")

    top = _repo_top(config.root)
    branch = f"boost/{session_id}"
    worktree = top.parent / f"{top.name}.boost-{session_id}"
    undo: list[tuple[str, ...]] = []  # git commands undoing what's done so far
    try:
        _git(top, "worktree", "add", "-q", "-b", branch, str(worktree), "HEAD")
        undo.append(("branch", "-D", branch))
        undo.append(("worktree", "remove", "--force", str(worktree)))
        commit = _git(worktree, "rev-parse", "HEAD").strip()
        _git(top, "tag", f"{branch}/v0", commit)
        undo.append(("tag", "-d", f"{branch}/v0"))
        session = Session(
            id=session_id,
            branch=branch,
            worktree=worktree,
            harness=config.root.relative_to(top).as_posix(),
            runs=runs,
            started=_now(),
            versions=[Version(0, commit, "baseline", "baseline")],
        )
        _save(session)
        if not (session.root / CONFIG_FILE).is_file():
            raise ValueError(
                f"{CONFIG_FILE} isn't committed, and the worktree only gets committed"
                " files: commit it and the evals first"
            )
        result = await bench(_worktree_config(session), runs / "v0", on_run=on_run)
    except BaseException:  # no baseline, no session: undo what this start did
        for args in reversed(undo):
            with contextlib.suppress(ValueError):
                _git(top, *args)
        shutil.rmtree(runs, ignore_errors=True)
        raise
    session.versions[0].score = result.score
    session.versions[0].tokens = _tokens(result)
    _save(session)
    _append(result.out_dir / "report.md", _history(session))
    return session, result


def commit(config: Config, message: str) -> Version:
    """Commit the worktree's changes as the next version, and tag it.

    Refuses changes outside the `editable` paths, an empty message, a new version
    while the last one isn't decided, and going over the `versions` budget.
    """
    _check_editable(config)
    session = _require_open(config)
    last = session.versions[-1]
    if last.status == "pending":
        raise ValueError(f"v{last.n} isn't decided yet: run `nh boost decide` first")
    stop = _why_stop(session, config)
    if stop is not None:
        raise ValueError(f"{stop[0].upper()}{stop[1:]}: run `nh boost finish`")
    if not message.strip():
        raise ValueError('Say what changed and why: nh boost commit "<message>"')
    _check_head(session, session.versions[session.best])
    changed = _changed_files(session.worktree)
    if not changed:
        raise ValueError(f"Nothing to commit: edit the agent in {session.root} first")
    locked = [p for p in changed if not _is_editable(p, session.harness, config)]
    if locked:
        raise ValueError(
            f"Only {', '.join(config.editable)} may change; these files are locked:\n  "
            + "\n  ".join(locked)
            + f'\nUndo them, e.g. git -C "{session.worktree}" checkout -- <file>'
        )
    _git(session.worktree, "add", "-A", "--", *changed)
    _git(session.worktree, "commit", "-q", "-m", message.strip())
    sha = _git(session.worktree, "rev-parse", "HEAD").strip()
    version = Version(len(session.versions), sha, message.strip(), "pending")
    _git(session.worktree, "tag", session.tag(version.n), sha)
    session.versions.append(version)
    _save(session)
    return version


async def decide(config: Config, on_run: OnRun | None = None) -> Decision:
    """Bench the newest version and keep it only if the gate says it's better than
    the best so far; otherwise move the branch back to the best version."""
    session = _require_open(config)
    version = session.versions[-1]
    if version.status != "pending":
        raise ValueError("Nothing to decide: commit a version first (nh boost commit)")
    _check_head(session, version)
    if _changed_files(session.worktree):
        raise ValueError(
            f"The worktree has changes that aren't in v{version.n}: undo them"
            f' (git -C "{session.worktree}" stash), then decide'
        )
    out = session.runs / f"v{version.n}"
    worktree_config = _worktree_config(session)
    try:
        load_agent(worktree_config)
    except Exception as exc:  # the new code doesn't even import: reject it
        error = f"the agent doesn't load: {type(exc).__name__}: {exc}"
        return _reject_unbenched(session, version, out, error)
    try:
        result = await bench(worktree_config, out, on_run=on_run)
    except (AuthError, ImportError, CheckError):
        raise  # setup problems (API key, missing SDK, evals): the version stays pending
    except Exception as exc:  # the new code crashes while running: reject it
        error = f"the agent crashes: {type(exc).__name__}: {exc}"
        return _reject_unbenched(session, version, out, error)
    before, hidden_before = load_runs(session.runs / f"v{session.best}")
    after, hidden_after = load_runs(out)
    gate = {
        "threshold": config.threshold,
        "clear_win": config.clear_win,
        "hidden": hidden_before | hidden_after,
    }
    comparison = compare(before, after, **gate)
    version.tokens = _tokens(result)
    tasks = comparison.to_confirm
    if tasks and comparison.gain >= config.threshold and config.confirm_runs > 0:
        # Luck can't be measured from one run: run the changed tasks again, on the
        # best version (checked out on the side) and on this one, then decide
        n = config.confirm_runs
        confirm_best = await _bench_version(
            session, session.best, out / f"confirm-v{session.best}", tasks, n, on_run
        )
        confirm = await bench(
            worktree_config, out / "confirm", task_ids=tasks, repeats=n, on_run=on_run
        )
        version.tokens += _tokens(confirm_best) + _tokens(confirm)
        for runs, folder in (
            (before, out / f"confirm-v{session.best}"),
            (after, out / "confirm"),
        ):
            for task_id, scores in load_runs(folder)[0].items():
                runs[task_id] = runs[task_id] + scores
        comparison = compare(before, after, **gate)
        comparison.notes.append(
            f"ran the {len(tasks)} changed tasks {n} more times on"
            f" v{session.best} and v{version.n}"
        )
    version.score = result.score
    best_before = session.best
    if comparison.keep:
        version.status = "kept"
        session.best = version.n
        _save(session)
        outcome = f"Kept: v{version.n} is the new best."
    else:
        _reject(session, version)
        outcome = (
            f"Rejected: the branch is back at v{best_before};"
            f" this version stays at tag {session.tag(version.n)}."
        )
    _append(
        out / "report.md",
        f"## Versus v{best_before}, the best so far\n\n"
        f"```text\n{format_comparison(comparison)}\n```\n\n{outcome}",
        _history(session),
    )
    return Decision(version, session.versions[session.best], comparison, result)


def finish(config: Config, remove_worktree: bool = False) -> Path:
    """Write summary.md and close the session. Returns the summary's path."""
    session = _require_open(config)
    last = session.versions[-1]
    if last.status == "pending":
        raise ValueError(f"v{last.n} isn't decided yet: run `nh boost decide` first")
    if remove_worktree and _changed_files(session.worktree):
        raise ValueError(
            f"The worktree has uncommitted changes that removing it would lose: undo"
            f' them (git -C "{session.worktree}" stash) or keep the worktree'
        )
    # Git commands run from the main checkout: git can't remove a worktree from inside
    top = _repo_top(_main_root(config.root))
    best = session.versions[session.best]
    if _git(top, "rev-parse", session.branch).strip() != best.commit:
        raise ValueError(
            f"The branch {session.branch} has commits that didn't go through"
            f" `nh boost commit`: move it back to v{best.n} before finishing"
            f' (git -C "{session.worktree}" reset --hard {session.tag(best.n)})'
        )
    baseline = session.versions[0]
    tried = len(session.versions) - 1
    kept = sum(v.status == "kept" for v in session.versions)
    tokens = sum(v.tokens for v in session.versions)
    lines = [
        f"# Boost session {session.id}",
        "",
        f"**v0 {_score(baseline.score)} → v{best.n} {_score(best.score)}**"
        f" · {tried} {'version' if tried == 1 else 'versions'} tried, {kept} kept"
        f" · {tokens:,} tokens",
        "",
        _history(session),
        "",
    ]
    if best.n == 0:
        lines.append("No version beat the baseline; the branch is unchanged.")
    else:
        stat = _git(top, "diff", "--stat", session.tag(0), session.tag(best.n))
        lines += [
            f"## Changes from v0 to v{best.n}",
            "",
            f"```text\n{stat.rstrip()}\n```",
            "",
            f"Review: `git diff {session.tag(0)} {session.branch}`",
            f"Merge: `git merge {session.branch}`",
        ]
    path = session.runs / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    session.finished = _now()
    _save(session)
    if remove_worktree:  # --force: only caches like __pycache__ are left in it
        _git(top, "worktree", "remove", "--force", str(session.worktree))
    return path


def report_path(config: Config, n: int | None = None) -> Path:
    """A version's report.md, from the open session or else the latest one."""
    sessions = _sessions(_main_root(config.root))
    if not sessions:
        raise ValueError("No boost session yet: start one with `nh boost start`")
    session = sessions[-1]
    if n is None:
        reported = [
            v.n
            for v in session.versions
            if (session.runs / f"v{v.n}" / "report.md").is_file()
        ]
        n = reported[-1] if reported else 0
    path = session.runs / f"v{n}" / "report.md"
    if not path.is_file():
        raise ValueError(f"No report for v{n} in boost session {session.id}")
    return path


def status(config: Config) -> str:
    """Where the open session stands, and the next step."""
    session = _open_session(config.root)
    if session is None:
        sessions = _sessions(_main_root(config.root))
        if not sessions:
            return "No boost session yet: start one with `nh boost start`"
        last_session = sessions[-1]
        return (
            f"No open boost session. The last one, {last_session.id}, is summarized"
            f" in {last_session.runs / 'summary.md'}"
        )
    last = session.versions[-1]
    used = len(session.versions) - 1
    best = session.versions[session.best]
    stop = _why_stop(session, config)
    if last.status == "pending":
        next_step = "nh boost decide"
    elif stop is not None:
        next_step = f"nh boost finish ({stop})"
    else:
        next_step = 'edit the agent in the worktree, then nh boost commit "<message>"'
    editable = ", ".join(str(session.root / e) for e in config.editable)
    tokens = f"{sum(v.tokens for v in session.versions):,}"
    if config.token_budget is not None:
        tokens += f" of {config.token_budget:,}"
    return "\n".join(
        [
            f"boost session {session.id} · branch {session.branch}",
            f"worktree: {session.worktree}",
            f"editable: {editable}",
            f"versions: {used} of {config.versions} used"
            f" · tokens: {tokens} · best v{best.n} ({_score(best.score)})",
            "",
            _history(session),
            "",
            f"next: {next_step}",
        ]
    )


def session_config(config: Config) -> Config:
    """The open session's config (paths in its worktree), else `config` itself."""
    try:
        _repo_top(config.root)
    except ValueError:
        return config  # not a git repository: no sessions
    session = _open_session(config.root)
    return _worktree_config(session) if session is not None else config


def uncommitted_files(config: Config) -> list[str]:
    """Changed files in the main folder: they aren't part of a new session."""
    return _changed_files(_repo_top(config.root))


# --- Session state ---


def _save(session: Session) -> None:
    session.runs.mkdir(parents=True, exist_ok=True)
    data = json.dumps(asdict(session), indent=1, default=str, ensure_ascii=False)
    (session.runs / SESSION_FILE).write_text(data, encoding="utf-8")


def _load(path: Path) -> Session:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["worktree"] = Path(data["worktree"])
    data["runs"] = path.parent
    data["versions"] = [Version(**v) for v in data["versions"]]
    return Session(**data)


def _sessions(main_root: Path) -> list[Session]:
    """Every session of the project, oldest first."""
    files = (main_root / RUNS_DIR).glob(f"*/{SESSION_FILE}")
    return sorted((_load(f) for f in files), key=lambda s: s.started)


def _open_session(root: Path) -> Session | None:
    open_sessions = [s for s in _sessions(_main_root(root)) if s.finished is None]
    return open_sessions[-1] if open_sessions else None


def _require_open(config: Config) -> Session:
    session = _open_session(config.root)
    if session is None:
        raise ValueError("No open boost session: start one with `nh boost start`")
    return session


def _why_stop(session: Session, config: Config) -> str | None:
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


def _tokens(result: BenchResult) -> int:
    a, j = result.usage, result.judge_usage
    return a.input_tokens + a.output_tokens + j.input_tokens + j.output_tokens


def _worktree_config(session: Session) -> Config:
    """harness.toml as checked out in the worktree: the same settings (it's locked),
    with every path pointing into the worktree."""
    return load_config(session.root / CONFIG_FILE)


def _check_head(session: Session, expected: Version) -> None:
    """Every commit must go through `nh boost commit`, which checks the locked paths:
    one made with plain git would move the worktree away from the expected version."""
    head = _git(session.worktree, "rev-parse", "HEAD").strip()
    if head != expected.commit:
        raise ValueError(
            f"The worktree should be at v{expected.n} but has moved: commits must go"
            " through `nh boost commit`, which checks them. To redo them that way,"
            f' keep the changes and move back: git -C "{session.worktree}" reset'
            f" --soft {session.tag(expected.n)}"
        )


async def _bench_version(
    session: Session,
    n: int,
    out: Path,
    task_ids: list[str],
    repeats: int,
    on_run: OnRun | None,
) -> BenchResult:
    """Bench an earlier version on some tasks, checked out in a temporary worktree."""
    folder = Path(tempfile.mkdtemp(prefix="nh-"))
    checkout = folder / f"v{n}"
    tag = session.tag(n)
    _git(session.worktree, "worktree", "add", "-q", "--detach", str(checkout), tag)
    try:
        config = load_config(checkout / session.harness / CONFIG_FILE)
        return await bench(
            config, out, task_ids=task_ids, repeats=repeats, on_run=on_run
        )
    finally:
        _git(session.worktree, "worktree", "remove", "--force", str(checkout))
        shutil.rmtree(folder, ignore_errors=True)


def _reject(session: Session, version: Version) -> None:
    version.status = "rejected"
    _git(session.worktree, "reset", "-q", "--hard", session.tag(session.best))
    _save(session)


def _reject_unbenched(
    session: Session, version: Version, out: Path, error: str
) -> Decision:
    """Reject a version that couldn't be benched, and say why in its report."""
    version.error = error
    _reject(session, version)
    out.mkdir(parents=True, exist_ok=True)
    heading = f"# v{version.n} wasn't benched\n\n{error}"
    (out / "report.md").write_text(heading + "\n", encoding="utf-8")
    _append(out / "report.md", _history(session))
    return Decision(version, session.versions[session.best])


# --- Locked paths ---


def _check_editable(config: Config) -> None:
    if not config.editable:
        raise ValueError(
            f"{CONFIG_FILE}: set [boost] editable = [...], the paths /boost-agent may"
            ' change (e.g. ["my_agent/"])'
        )
    locked = [config.root / CONFIG_FILE, config.tasks, config.rubric, config.checks]
    locked += [config.holdout, config.adapter]
    for entry in config.editable:
        path = (config.root / entry).resolve()
        if not path.is_relative_to(config.root):
            raise ValueError(f"{CONFIG_FILE}: editable path {entry!r} is outside")
        for file in locked:
            if file is not None and file.resolve().is_relative_to(path):
                raise ValueError(
                    f"{CONFIG_FILE}: editable path {entry!r} includes {file.name},"
                    " which must stay locked"
                )


def _is_editable(path: str, harness: str, config: Config) -> bool:
    """Is `path` (relative to the repository top) inside an editable path?"""
    prefix = "" if harness == "." else harness + "/"
    for entry in config.editable:
        allowed = prefix + Path(entry).as_posix().strip("/")
        if path == allowed or path.startswith(allowed + "/"):
            return True
    return False


# --- Git ---


def _git(cwd: Path, *args: str) -> str:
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


def _repo_top(root: Path) -> Path:
    try:
        top = _git(root, "rev-parse", "--show-toplevel").strip()
    except ValueError:
        raise ValueError(
            f"{root} isn't in a git repository: boost keeps every version as a commit"
        ) from None
    return Path(top).resolve()


def _main_root(root: Path) -> Path:
    """The harness folder in the main checkout, also when `root` is in a worktree."""
    top = _repo_top(root)
    first = _git(root, "worktree", "list", "--porcelain").splitlines()[0]
    main_top = Path(first.removeprefix("worktree ")).resolve()
    return main_top / root.relative_to(top)


def _changed_files(top: Path) -> list[str]:
    """Modified, added, deleted and untracked files (relative to `top`), without
    Python's bytecode caches."""
    entries = _git(top, "status", "--porcelain", "-z", "--untracked-files=all")
    files = []
    parts = iter(entries.split("\0"))
    for entry in parts:
        if not entry:
            continue
        files.append(entry[3:])
        if entry[0] in "RC":  # renamed or copied: the original path comes next
            files.append(next(parts))
    return [
        f
        for f in files
        if "__pycache__" not in f.split("/") and not f.endswith((".pyc", ".pyo"))
    ]


# --- Report sections ---


def _history(session: Session) -> str:
    lines = [
        "## History",
        "",
        "| Version | Score | Status | Tokens | Change |",
        "|---|---|---|---|---|",
    ]
    for v in session.versions:
        status = v.status + (" (best)" if v.n == session.best else "")
        change = v.message.splitlines()[0] if v.message else ""
        if v.error:
            change += f" ({v.error})"
        change = change.replace("|", "\\|")
        row = f"| v{v.n} | {_score(v.score)} | {status} | {v.tokens:,} | {change} |"
        lines.append(row)
    return "\n".join(lines)


def _append(path: Path, *sections: str) -> None:
    existing = (
        path.read_text(encoding="utf-8").rstrip() + "\n\n" if path.exists() else ""
    )
    path.write_text(existing + "\n\n".join(sections) + "\n", encoding="utf-8")


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
