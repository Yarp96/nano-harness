"""The `nh` command line: init, check, bench, compare, report, and boost sessions."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import re
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from nano_harness import providers
from nano_harness.errors import AuthError
from nano_harness.evals import judge_cases
from nano_harness.evals.check import check_agent
from nano_harness.evals.config import CONFIG_FILE, Config, load_config
from nano_harness.evals.gate import compare, format_comparison, load_runs
from nano_harness.evals.runner import BenchResult, RunRecord, bench
from nano_harness.optimize import starter, versions

MIN_HIDDEN = 5  # fewer hidden tasks than this: their check means little


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nh", description="nano-harness")
    commands = parser.add_subparsers(dest="command", required=True)
    config = argparse.ArgumentParser(add_help=False)
    config.add_argument(
        "-c", "--config", default=CONFIG_FILE, help="path to harness.toml"
    )

    i = commands.add_parser(
        "init", help="starter harness.toml and evals, and install /boost-agent"
    )
    i.add_argument("folder", nargs="?", default=".", help="the project (default: .)")
    i.add_argument("--agent", help="the file that defines `agent`, e.g. bot/agent.py")
    i.set_defaults(run=_init)

    k = commands.add_parser(
        "check", parents=[config], help="does the agent load, are its tools valid?"
    )
    k.set_defaults(run=_check)

    b = commands.add_parser(
        "bench", parents=[config], help="run the evals and score the agent"
    )
    b.add_argument("-r", "--repeats", type=int, help="runs per task (overrides config)")
    b.add_argument("-t", "--task", action="append", help="only this task (repeatable)")
    b.add_argument("-n", "--limit", type=int, help="only the first N tasks")
    b.add_argument("--concurrency", type=int, help="runs at the same time")
    b.add_argument("-o", "--out", help="output folder (default: .nh/bench/<time>)")
    b.set_defaults(run=_bench)

    c = commands.add_parser(
        "compare", parents=[config], help="the gate: keep `after` only if it's better"
    )
    c.add_argument("before", help="baseline bench folder (or its results.json)")
    c.add_argument("after", help="candidate bench folder (or its results.json)")
    c.add_argument("--threshold", type=float, help="gain needed (overrides config)")
    c.add_argument(
        "--clear-win", type=float, help="gain kept even if luck isn't ruled out"
    )
    c.add_argument("--json", action="store_true", help="print the result as JSON")
    c.set_defaults(run=_compare)

    r = commands.add_parser(
        "report", parents=[config], help="print a bench's or a boost version's report"
    )
    r.add_argument(
        "which",
        nargs="?",
        help="a bench folder, or a boost version like v2 (default: the latest version)",
    )
    r.set_defaults(run=_report)

    j = commands.add_parser("judge", help="check the judge against runs you graded")
    judge_steps = j.add_subparsers(dest="step", required=True)
    jd = judge_steps.add_parser(
        "dispute", parents=[config], help="say a run's judge score looks wrong"
    )
    jd.add_argument("bench", help="a bench folder, or a boost version like v2")
    jd.add_argument("task", help="the task id")
    jd.add_argument(  # not `run`: that's the command's handler
        "--run", dest="run_number", type=int, default=1, help="which run (default: 1)"
    )
    jd.add_argument("--score", type=float, required=True, help="what it should be")
    jd.add_argument("--why", required=True, help="why the judge's score is wrong")
    jd.set_defaults(run=_judge_dispute)
    jl = judge_steps.add_parser(
        "list", parents=[config], help="the open disputes, to settle"
    )
    jl.set_defaults(run=_judge_list)
    ja = judge_steps.add_parser(
        "accept", parents=[config], help="(you) make dispute N a judge case"
    )
    ja.add_argument("n", type=int, help="the dispute's number (nh judge list)")
    ja.add_argument("--score", type=float, help="your score, if not the disputed one")
    ja.set_defaults(run=_judge_accept)
    jr = judge_steps.add_parser("reject", parents=[config], help="(you) drop dispute N")
    jr.add_argument("n", type=int, help="the dispute's number (nh judge list)")
    jr.set_defaults(run=_judge_reject)
    jc = judge_steps.add_parser(
        "check", parents=[config], help="grade the judge cases again: does it agree?"
    )
    jc.add_argument("--rubric", help="a rubric to try, compared with the current one")
    jc.add_argument("--runs", type=int, default=3, help="judge runs per case")
    jc.set_defaults(run=_judge_check)

    boost = commands.add_parser(
        "boost", help="improve the agent, one version at a time"
    )
    steps = boost.add_subparsers(dest="step", required=True)
    s = steps.add_parser(
        "start", parents=[config], help="branch + worktree, then bench the baseline"
    )
    s.add_argument("--name", help="session name (default: the date and time)")
    s.set_defaults(run=_boost_start)
    t = steps.add_parser(
        "status", parents=[config], help="where the session stands, and what's next"
    )
    t.set_defaults(run=_boost_status)
    d = steps.add_parser(
        "decide", parents=[config], help="bench the new version; keep it if better"
    )
    d.set_defaults(run=_boost_decide)
    f = steps.add_parser(
        "finish", parents=[config], help="write the summary and close the session"
    )
    f.add_argument("--remove-worktree", action="store_true", help="delete its folder")
    f.set_defaults(run=_boost_finish)

    args = parser.parse_args(argv)
    # Task text may contain any character, even when the output is piped
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    try:
        code = args.run(args)
        return asyncio.run(code) if asyncio.iscoroutine(code) else code
    except (ValueError, ImportError, AuthError) as exc:  # setup problems
        print(f"error: {exc}", file=sys.stderr)
        return 2


# --- Commands ---


def _init(args: argparse.Namespace) -> int:
    for path, action in starter.init(Path(args.folder), agent=args.agent):
        print(f"  {action:<28} {path}")
    print(
        "\nnext:"
        "\n  1. harness.toml: set the agent, the judge model and what's editable"
        "\n  2. evals/: write real tasks, the rubric, and checks if you like"
        " (or run /boost-agent to draft them with you)"
        "\n  3. nh check, then nh bench to see the baseline"
        "\n  4. commit, then run /boost-agent in your coding agent"
    )
    return 0


async def _check(args: argparse.Namespace) -> int:
    """Exit code 0: fine, 1: problems found."""
    config = versions.session_config(load_config(args.config))
    print(f"checking {config.root / config.agent}")
    try:
        problems = check_agent(config)
    finally:
        await providers.aclose()
    for problem in problems:
        print(f"  ✗ {problem}")
    if not problems:
        print("  ✓ the agent loads and its tools are valid")
    return 1 if problems else 0


async def _bench(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.concurrency is not None:
        config.concurrency = args.concurrency
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else config.root / ".nh" / "bench" / stamp
    try:
        result = await bench(
            config,
            out,
            task_ids=args.task,
            limit=args.limit,
            repeats=args.repeats,
            on_run=_print_run,
        )
    finally:
        await providers.aclose()
    _print_summary(result)
    return 0


def _compare(args: argparse.Namespace) -> int:
    """Exit code 0: keep, 1: reject."""
    threshold, clear_win = args.threshold, args.clear_win
    if threshold is None or clear_win is None:
        config = load_config(args.config)
        threshold = config.threshold if threshold is None else threshold
        clear_win = config.clear_win if clear_win is None else clear_win
    before, hidden_before = load_runs(args.before)
    after, hidden_after = load_runs(args.after)
    result = compare(
        before,
        after,
        threshold=threshold,
        clear_win=clear_win,
        hidden=hidden_before | hidden_after,
    )
    if args.json:
        print(json.dumps(asdict(result), indent=1))
    else:
        print(format_comparison(result))
    return 0 if result.keep else 1


def _report(args: argparse.Namespace) -> int:
    folder = _bench_folder(load_config(args.config), args.which)
    path = folder / "report.md"
    if not path.is_file():
        raise ValueError(f"No report.md in {folder}")
    print(path.read_text(encoding="utf-8"))
    return 0


def _judge_dispute(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    folder = _bench_folder(config, args.bench)
    case = judge_cases.dispute(
        config, folder, args.task, args.score, args.why, repeat=args.run_number
    )
    n = len(judge_cases.load_disputes(config))
    print(
        f"dispute {n}: {case['id']}, judge {case['judge_score']:.2f},"
        f" should be {case['should_be']:.2f}"
    )
    return 0


def _judge_list(args: argparse.Namespace) -> int:
    disputes = judge_cases.load_disputes(load_config(args.config))
    if not disputes:
        print("No open disputes.")
    for n, d in enumerate(disputes, 1):
        print(
            f"{n}. {d['id']}: judge {d['judge_score']:.2f}, should be"
            f" {d['should_be']:.2f}\n   why: {d['why']}"
            f"\n   judge's reasoning: {d.get('judge_reasoning') or '-'}"
        )
    if disputes:
        print("\nsettle each: nh judge accept N [--score S], or nh judge reject N")
    return 0


def _judge_accept(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    path = judge_cases.accept(config, args.n, args.score)
    print(f"dispute {args.n} is now a judge case in {path}")
    if config.judge_cases is None:
        cases = path.relative_to(config.root).as_posix()
        print(f'add it to {CONFIG_FILE}, under [judge]: cases = "{cases}"')
    return 0


def _judge_reject(args: argparse.Namespace) -> int:
    case = judge_cases.reject(load_config(args.config), args.n)
    print(f"dropped dispute {args.n} ({case['id']})")
    return 0


async def _judge_check(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    rubrics = [config.rubric] + ([Path(args.rubric)] if args.rubric else [])
    checks = []
    try:
        for rubric in rubrics:
            print(f"rubric {rubric}")
            check = await judge_cases.check_judge(
                config, rubric, args.runs, on_case=_print_case
            )
            checks.append(check)
    finally:
        await providers.aclose()
    for check in checks:
        print(f"\n{check.rubric}")
        print(f"  visible: {judge_cases.summary(check, hidden=False)}")
        if any(r.hidden for r in check.results):
            print(f"  hidden:  {judge_cases.summary(check, hidden=True)}")
    if len(checks) == 2:
        now, new = checks
        better = judge_cases.agreement(new, False) > judge_cases.agreement(now, False)
        held = judge_cases.agreement(new, True) >= judge_cases.agreement(now, True)
        verdict = "agrees with you more" if better and held else "is no better"
        print(f"\nthe new rubric {verdict}")
    return 0


async def _boost_start(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    uncommitted = versions.uncommitted_files(config)
    if uncommitted:
        shown = ", ".join(uncommitted[:5]) + (" …" if len(uncommitted) > 5 else "")
        print(f"warning: uncommitted changes aren't part of the session: {shown}\n")
    try:
        session, result = await versions.start(config, args.name, on_run=_print_run)
    finally:
        await providers.aclose()
    _print_summary(result)
    editable = ", ".join(str(session.root / e) for e in config.editable)
    print(
        f"\nboost session {session.id}: branch {session.branch}, baseline v0"
        f"\nworktree: {session.worktree}"
        f"\n\nnext: edit {editable}"
        "\nthen: commit it in the worktree (git add -A, git commit) and nh boost decide"
    )
    return 0


def _boost_status(args: argparse.Namespace) -> int:
    print(versions.status(load_config(args.config)))
    return 0


async def _boost_decide(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    try:
        decision = await versions.decide(config, on_run=_print_run)
    finally:
        await providers.aclose()
    v, best = decision.version, decision.best
    if decision.comparison is None:
        print(f"rejected v{v.n}: {v.error}\nthe branch is back at v{best.n}")
        return 0
    assert decision.result is not None
    _print_summary(decision.result)
    print(f"\n{format_comparison(decision.comparison)}\n")
    if v.status == "kept":
        print(f"kept v{v.n}: the new best")
    else:
        print(f"rejected v{v.n}: the branch is back at v{best.n}")
    return 0


def _boost_finish(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    path = versions.finish(config, remove_worktree=args.remove_worktree)
    print(path.read_text(encoding="utf-8"))
    print(f"summary: {path}")
    return 0


# --- Output ---


def _bench_folder(config: Config, which: str | None) -> Path:
    """A bench folder given as a path, or a boost version like v2 (default: the
    latest version)."""
    if which and Path(which).is_dir():
        return Path(which)
    n = None
    if which:
        if not re.fullmatch(r"v?\d+", which):
            raise ValueError(f"Not a bench folder or a version: {which}")
        n = int(which.lstrip("v"))
    return versions.report_path(config, n).parent


def _print_case(r: judge_cases.CaseResult) -> None:
    if r.hidden:  # its id could reveal the task
        return
    mark = "✓" if r.agrees else "✗"
    scores = " ".join(f"{s:.2f}" for s in r.scores) or "-"
    print(f"  {mark} {r.id}  you {r.should_be:.2f}  judge {scores}")


def _print_run(r: RunRecord) -> None:
    score = "  -  " if r.score is None else f"{r.score:.2f}"
    mark = "✗" if r.error else "✓"
    if r.hidden:  # neither its id nor its error: they could reveal the task
        print(f"  {mark} (hidden task) #{r.repeat}  {score}  {r.duration:.1f}s")
        return
    note = f"  {r.error[:80]}" if r.error else ""
    print(f"  {mark} {r.task_id} #{r.repeat}  {score}  {r.duration:.1f}s{note}")


def _print_summary(result: BenchResult) -> None:
    runs = len(result.runs)
    tasks = len(result.task_scores)
    failed = sum(r.error is not None for r in result.runs)
    score = "n/a" if result.score is None else f"{result.score:.2f}"
    print(f"\nscore {score}  ({tasks} tasks, {runs} runs, {failed} with errors)\n")
    hidden = set(result.hidden)
    visible = {t: s for t, s in result.task_scores.items() if t not in hidden}
    width = max((len(t) for t in visible), default=0)
    ranked = sorted(visible.items(), key=lambda kv: (kv[1] is None, kv[1]))
    for task_id, task_score in ranked:  # worst first
        shown = "  -" if task_score is None else f"{task_score:.2f}"
        print(f"  {task_id:<{width}}  {shown}")
    if hidden:
        scores = [
            s for t, s in result.task_scores.items() if t in hidden and s is not None
        ]
        mean = f"{sum(scores) / len(scores):.2f}" if scores else "-"
        print(f"  hidden tasks ({len(hidden)})  {mean}")
        if len(hidden) < MIN_HIDDEN:
            print(
                f"  note: with fewer than {MIN_HIDDEN} hidden tasks, the check that"
                " they don't get worse is weak"
            )
    a, j = result.usage, result.judge_usage
    print(
        f"\nagent {a.input_tokens:,} in / {a.output_tokens:,} out tokens"
        f" · judge {j.input_tokens:,} in / {j.output_tokens:,} out"
        f" · {result.duration:.0f}s"
    )
    print(f"results: {result.out_dir / 'results.json'}")
    print(f"report:  {result.out_dir / 'report.md'}")


if __name__ == "__main__":
    sys.exit(main())
