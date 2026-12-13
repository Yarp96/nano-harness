"""`nh boost`: each version of the agent is a git commit, kept only if it scores better.

A session works on the branch `boost/<session>`, checked out in a worktree next to the
project (`../<repo>.boost-<session>/`), so the main folder stays free. Every version
is tagged `boost/<session>/vN`; v0 is the starting point.

- `start`: branch, worktree and tag v0, then a baseline bench.
- The coding agent edits the agent in the worktree and commits with plain git.
- `decide`: takes the commits since the best version as the next version, refuses
  them if they touch locked paths, benches it and runs the gate against the best one.
  The hidden tasks run only once the visible ones pass, into `vN/holdout/`.
  Kept: the branch stays. Rejected: the branch moves back to the best version, and
  the rejected commit stays reachable by its tag.
- `finish`: writes summary.md and closes the session; can remove the worktree.

Results live in the main project's `.nh/runs/<session>/vN/`, so removing the worktree
keeps them. Benches run in this process, on the worktree's copy of the agent.
"""

from __future__ import annotations

import contextlib
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from nano_harness.errors import AuthError
from nano_harness.evals.config import CONFIG_FILE, Config, load_agent, load_config
from nano_harness.evals.gate import (
    HOLDOUT_DIR,
    Comparison,
    compare,
    format_comparison,
    load_runs,
)
from nano_harness.evals.runner import BenchResult, CheckError, RunRecord, bench
from nano_harness.optimize.git import (
    changed_files,
    git,
    is_bytecode,
    main_root,
    repo_top,
)
from nano_harness.optimize.session import (
    RUNS_DIR,
    Session,
    Version,
    all_sessions,
    history,
    now,
    open_session,
    require_open,
    save,
    score_text,
    why_stop,
)

OnRun = Callable[[RunRecord], None]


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
    if main_root(config.root) != config.root:
        raise ValueError("Start a boost session from the main project, not a worktree")
    already_open = open_session(config.root)
    if already_open is not None:
        raise ValueError(
            f"Boost session {already_open.id} is still open: finish it first"
            " (nh boost finish)"
        )
    session_id = name or datetime.now().strftime("%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[\w.-]+", session_id):
        raise ValueError(f"Session names may use letters, digits, - _ . only: {name!r}")
    runs = config.root / RUNS_DIR / session_id
    if runs.exists():
        raise ValueError(f"A boost session named {session_id} already exists")

    top = repo_top(config.root)
    branch = f"boost/{session_id}"
    worktree = top.parent / f"{top.name}.boost-{session_id}"
    undo: list[tuple[str, ...]] = []  # git commands undoing what's done so far
    try:
        git(top, "worktree", "add", "-q", "-b", branch, str(worktree), "HEAD")
        undo.append(("branch", "-D", branch))
        undo.append(("worktree", "remove", "--force", str(worktree)))
        commit = git(worktree, "rev-parse", "HEAD").strip()
        git(top, "tag", f"{branch}/v0", commit)
        undo.append(("tag", "-d", f"{branch}/v0"))
        session = Session(
            id=session_id,
            branch=branch,
            worktree=worktree,
            harness=config.root.relative_to(top).as_posix(),
            runs=runs,
            started=now(),
            versions=[Version(0, commit, "baseline", "baseline")],
        )
        save(session)
        if not (session.root / CONFIG_FILE).is_file():
            raise ValueError(
                f"{CONFIG_FILE} isn't committed, and the worktree only gets committed"
                " files: commit it and the evals first"
            )
        result = await bench(_worktree_config(session), runs / "v0", on_run=on_run)
    except BaseException:  # no baseline, no session: undo what this start did
        for args in reversed(undo):
            with contextlib.suppress(ValueError):
                git(top, *args)
        shutil.rmtree(runs, ignore_errors=True)
        raise
    session.versions[0].score = _visible_score(result)
    session.versions[0].tokens = _tokens(result)
    session.versions[0].agent_tokens = result.agent_tokens_per_run
    save(session)
    _append(result.out_dir / "report.md", history(session))
    return session, result


async def decide(config: Config, on_run: OnRun | None = None) -> Decision:
    """Take the commits made since the best version as the next version, bench it,
    and keep it only if the gate says it's better than the best so far; otherwise
    move the branch back to the best version."""
    session = require_open(config)
    if changed_files(session.worktree):
        raise ValueError(
            f"The worktree has uncommitted changes: commit them (git -C"
            f' "{session.worktree}" add -A, then commit) or undo them, then decide'
        )
    last = session.versions[-1]
    if last.status == "pending":  # an earlier decide stopped on a setup problem
        version = last
        _check_head(session, version)
    else:
        version = _new_version(session, config)
    out = session.runs / f"v{version.n}"
    worktree_config = _worktree_config(session)
    try:
        load_agent(worktree_config)
    except Exception as exc:  # the new code doesn't even import: reject it
        error = f"the agent doesn't load: {type(exc).__name__}: {exc}"
        return _reject_unbenched(session, version, out, error)
    # The visible tasks first; the hidden ones only if they pass (see below)
    best_runs, hidden = _best_runs(session)
    before = {t: scores for t, scores in best_runs.items() if t not in hidden}
    try:
        result = await bench(
            worktree_config,
            out,
            task_ids=list(before) if hidden else None,
            on_run=on_run,
        )
    except (AuthError, ImportError, CheckError):
        raise  # setup problems (API key, missing SDK, evals): the version stays pending
    except Exception as exc:  # the new code crashes while running: reject it
        error = f"the agent crashes: {type(exc).__name__}: {exc}"
        return _reject_unbenched(session, version, out, error)
    after, _ = load_runs(out)
    gate = {"threshold": config.threshold, "clear_win": config.clear_win}
    comparison = compare(before, after, **gate)
    version.tokens = _tokens(result)
    version.agent_tokens = result.agent_tokens_per_run
    notes = []
    tasks = _to_rerun(comparison)
    if tasks and comparison.gain >= config.threshold and config.confirm_runs > 0:
        # Luck is unclear (or can't be measured from one run): run the changed tasks
        # again, on the best version (checked out on the side) and on this one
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
        notes.append(
            f"ran the {len(tasks)} changed tasks {n} more times on"
            f" v{session.best} and v{version.n}"
        )
    if comparison.keep and hidden:
        # Better on the visible tasks: now check it isn't worse on the hidden ones.
        # A version rejected on the visible tasks never pays for them.
        try:
            hidden_result = await bench(
                worktree_config,
                out / HOLDOUT_DIR,
                task_ids=sorted(hidden),
                on_run=on_run,
            )
        except (AuthError, ImportError, CheckError):
            raise
        except Exception as exc:
            error = f"the agent crashes on the hidden tasks: {type(exc).__name__}"
            return _reject_unbenched(session, version, out, error)
        version.tokens += _tokens(hidden_result)
        hidden_after, _ = load_runs(out / HOLDOUT_DIR)
        hidden_before = {t: best_runs[t] for t in hidden}
        comparison = compare(
            before | hidden_before,
            after | hidden_after,
            hidden=hidden,
            hidden_margin=config.hidden_margin,
            hidden_start=load_runs(session.runs / "v0")[0],
            **gate,
        )
    elif hidden:
        rule = next(r for r in comparison.rules if r.name == "hidden")
        rule.detail = (
            f"hidden tasks ({len(hidden)}) didn't run: the visible ones aren't better"
        )
    comparison.notes += notes
    version.score = _visible_score(result)
    best_before = session.best
    if comparison.keep:
        version.status = "kept"
        session.best = version.n
        save(session)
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
        history(session),
    )
    return Decision(version, session.versions[session.best], comparison, result)


def finish(config: Config, remove_worktree: bool = False) -> Path:
    """Write summary.md and close the session. Returns the summary's path."""
    session = require_open(config)
    last = session.versions[-1]
    if last.status == "pending":
        raise ValueError(f"v{last.n} isn't decided yet: run `nh boost decide` first")
    if remove_worktree and changed_files(session.worktree):
        raise ValueError(
            f"The worktree has uncommitted changes that removing it would lose: undo"
            f' them (git -C "{session.worktree}" stash) or keep the worktree'
        )
    # Git commands run from the main checkout: git can't remove a worktree from inside
    top = repo_top(main_root(config.root))
    best = session.versions[session.best]
    if git(top, "rev-parse", session.branch).strip() != best.commit:
        raise ValueError(
            f"The branch {session.branch} has commits that weren't decided: decide"
            f" them (nh boost decide) or move it back to v{best.n}"
            f' (git -C "{session.worktree}" reset --hard {session.tag(best.n)})'
        )
    baseline = session.versions[0]
    tried = len(session.versions) - 1
    kept = sum(v.status == "kept" for v in session.versions)
    tokens = sum(v.tokens for v in session.versions)
    lines = [
        f"# Boost session {session.id}",
        "",
        f"**v0 {score_text(baseline.score)} → v{best.n} {score_text(best.score)}**"
        f" · {tried} {'version' if tried == 1 else 'versions'} tried, {kept} kept"
        f" · {tokens:,} tokens",
        "",
        history(session),
        "",
    ]
    if best.n == 0:
        lines.append("No version beat the baseline; the branch is unchanged.")
    else:
        stat = git(top, "diff", "--stat", session.tag(0), session.tag(best.n))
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
    session.finished = now()
    save(session)
    if remove_worktree:  # --force: only caches like __pycache__ are left in it
        git(top, "worktree", "remove", "--force", str(session.worktree))
    return path


def report_path(config: Config, n: int | None = None) -> Path:
    """A version's report.md, from the open session or else the latest one."""
    sessions = all_sessions(config.root)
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
    session = open_session(config.root)
    if session is None:
        sessions = all_sessions(config.root)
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
    stop = why_stop(session, config)
    if last.status == "pending":
        next_step = "nh boost decide"
    elif stop is not None:
        next_step = f"nh boost finish ({stop})"
    else:
        next_step = "edit the agent in the worktree, commit, then nh boost decide"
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
            f" · tokens: {tokens} · best v{best.n} ({score_text(best.score)})",
            "",
            history(session),
            "",
            f"next: {next_step}",
        ]
    )


def session_config(config: Config) -> Config:
    """The open session's config (paths in its worktree), else `config` itself."""
    try:
        repo_top(config.root)
    except ValueError:
        return config  # not a git repository: no sessions
    session = open_session(config.root)
    return _worktree_config(session) if session is not None else config


def uncommitted_files(config: Config) -> list[str]:
    """Changed files in the main folder: they aren't part of a new session."""
    return changed_files(repo_top(config.root))


# --- Versions ---


def _to_rerun(comparison: Comparison) -> list[str]:
    """The changed tasks to run again before deciding: those that ran once, or else
    every changed task when the luck rule failed (more runs may settle it)."""
    if comparison.to_confirm:
        return comparison.to_confirm
    luck = next(r for r in comparison.rules if r.name == "luck")
    if luck.passed is False:
        return [t for t, (before, after) in comparison.tasks.items() if after != before]
    return []


def _best_runs(session: Session) -> tuple[dict[str, list[float]], set[str]]:
    """The best version's runs, and the hidden task ids: its bench plus every
    confirmation run of it so far, from the decide that kept it (`vN/confirm/`) and
    from later ones (`v*/confirm-vN/`). Its bench is one run per task that won the
    gate, so likely lucky; the extra runs bring each task's score back to normal."""
    n = session.best
    runs, hidden = load_runs(session.runs / f"v{n}")
    extra = [session.runs / f"v{n}" / "confirm"]
    extra += sorted(session.runs.glob(f"v*/confirm-v{n}"))
    for folder in extra:
        if (folder / "results.json").is_file():
            for task_id, scores in load_runs(folder)[0].items():
                runs[task_id] = runs.get(task_id, []) + scores
    return runs, hidden


def _new_version(session: Session, config: Config) -> Version:
    """The commits since the best version, as the next version: checks the budget
    and the locked paths, then tags it."""
    stop = why_stop(session, config)
    if stop is not None:
        raise ValueError(f"{stop[0].upper()}{stop[1:]}: run `nh boost finish`")
    best = session.versions[session.best]
    best_tag = session.tag(best.n)
    head = git(session.worktree, "rev-parse", "HEAD").strip()
    if head == best.commit:
        raise ValueError(
            f"Nothing to decide: edit the agent in {session.root} and commit first"
        )
    try:
        git(session.worktree, "merge-base", "--is-ancestor", best_tag, "HEAD")
    except ValueError:
        raise ValueError(
            f"The worktree isn't built on v{best.n}, the best version: move back,"
            f' keeping your changes (git -C "{session.worktree}" reset --soft'
            f" {best_tag}), then commit again"
        ) from None
    changed = git(
        session.worktree, "diff", "--name-only", "--no-renames", "-z", best_tag, "HEAD"
    )
    changed_paths = [p for p in changed.split("\0") if p and not is_bytecode(p)]
    locked = [p for p in changed_paths if not _is_editable(p, session.harness, config)]
    if locked:
        raise ValueError(
            f"Only {', '.join(config.editable)} may change; these files are locked:\n  "
            + "\n  ".join(locked)
            + "\nMove back, keeping your changes, undo the locked ones and commit"
            f' again: git -C "{session.worktree}" reset --soft {best_tag}, then'
            f' git -C "{session.worktree}" checkout {best_tag} -- <file>'
        )
    message = git(
        session.worktree, "log", "--reverse", "--format=%B", f"{best_tag}..HEAD"
    ).strip()
    version = Version(len(session.versions), head, message, "pending")
    git(session.worktree, "tag", session.tag(version.n), head)
    session.versions.append(version)
    save(session)
    return version


def _check_head(session: Session, pending: Version) -> None:
    """A version left pending by a setup problem is decided as it was committed."""
    head = git(session.worktree, "rev-parse", "HEAD").strip()
    if head != pending.commit:
        tag = session.tag(pending.n)
        raise ValueError(
            f"v{pending.n} isn't decided yet, but the worktree has moved since: set"
            f' the new commits aside (git -C "{session.worktree}" reset --soft {tag},'
            " then git stash), decide, then bring them back (git stash pop) and commit"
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
    git(session.worktree, "worktree", "add", "-q", "--detach", str(checkout), tag)
    try:
        config = load_config(checkout / session.harness / CONFIG_FILE)
        return await bench(
            config, out, task_ids=task_ids, repeats=repeats, on_run=on_run
        )
    finally:
        git(session.worktree, "worktree", "remove", "--force", str(checkout))
        shutil.rmtree(folder, ignore_errors=True)


def _reject(session: Session, version: Version) -> None:
    version.status = "rejected"
    git(session.worktree, "reset", "-q", "--hard", session.tag(session.best))
    save(session)


def _reject_unbenched(
    session: Session, version: Version, out: Path, error: str
) -> Decision:
    """Reject a version that couldn't be benched, and say why in its report."""
    version.error = error
    _reject(session, version)
    out.mkdir(parents=True, exist_ok=True)
    heading = f"# v{version.n} wasn't benched\n\n{error}"
    (out / "report.md").write_text(heading + "\n", encoding="utf-8")
    _append(out / "report.md", history(session))
    return Decision(version, session.versions[session.best])


def _visible_score(result: BenchResult) -> float | None:
    """The score on the visible tasks: what every version of a session is shown
    with, since a version rejected on them never runs the hidden ones."""
    hidden = set(result.hidden)
    scores = [
        s for t, s in result.task_scores.items() if t not in hidden and s is not None
    ]
    return round(sum(scores) / len(scores), 4) if scores else None


def _tokens(result: BenchResult) -> int:
    a, j = result.usage, result.judge_usage
    return a.input_tokens + a.output_tokens + j.input_tokens + j.output_tokens


def _worktree_config(session: Session) -> Config:
    """harness.toml as checked out in the worktree: the same settings (it's locked),
    with every path pointing into the worktree."""
    return load_config(session.root / CONFIG_FILE)


def _append(path: Path, *sections: str) -> None:
    existing = (
        path.read_text(encoding="utf-8").rstrip() + "\n\n" if path.exists() else ""
    )
    path.write_text(existing + "\n\n".join(sections) + "\n", encoding="utf-8")


# --- Locked paths ---


def _check_editable(config: Config) -> None:
    if not config.editable:
        raise ValueError(
            f"{CONFIG_FILE}: set [boost] editable = [...], the paths /boost-agent may"
            ' change (e.g. ["my_agent/"])'
        )
    locked = [config.root / CONFIG_FILE, config.tasks, config.judge_prompt]
    locked += [config.checks]
    locked += [config.holdout, config.adapter, config.judge_cases, config.judge_holdout]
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
