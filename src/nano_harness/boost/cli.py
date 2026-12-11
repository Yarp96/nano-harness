"""The `nh` command line: `nh bench` and `nh compare` for now."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from nano_harness import providers
from nano_harness.boost.config import CONFIG_FILE, load_config
from nano_harness.boost.gate import Comparison, compare, load_runs
from nano_harness.boost.runner import BenchResult, RunRecord, bench
from nano_harness.errors import AuthError

CHANGES_SHOWN = 10  # tasks listed under "biggest changes" by `nh compare`


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nh", description="nano-harness")
    commands = parser.add_subparsers(dest="command", required=True)

    b = commands.add_parser("bench", help="run the evals and score the agent")
    b.add_argument("-c", "--config", default=CONFIG_FILE, help="path to harness.toml")
    b.add_argument("-r", "--repeats", type=int, help="runs per task (overrides config)")
    b.add_argument("-t", "--task", action="append", help="only this task (repeatable)")
    b.add_argument("-n", "--limit", type=int, help="only the first N tasks")
    b.add_argument("--concurrency", type=int, help="runs at the same time")
    b.add_argument("-o", "--out", help="output folder (default: .nh/bench/<time>)")

    c = commands.add_parser(
        "compare", help="the gate: keep `after` only if it's clearly better"
    )
    c.add_argument("before", help="baseline bench folder (or its results.json)")
    c.add_argument("after", help="candidate bench folder (or its results.json)")
    c.add_argument("-c", "--config", default=CONFIG_FILE, help="path to harness.toml")
    c.add_argument("--threshold", type=float, help="gain needed (overrides config)")
    c.add_argument("--json", action="store_true", help="print the result as JSON")

    args = parser.parse_args(argv)
    # Task text may contain any character, even when the output is piped
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    try:
        if args.command == "compare":
            return _compare(args)  # exit code 0: keep, 1: reject
        return asyncio.run(_bench(args))
    except (ValueError, ImportError, AuthError) as exc:  # setup problems
        print(f"error: {exc}", file=sys.stderr)
        return 2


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
    threshold = args.threshold
    if threshold is None:
        threshold = load_config(args.config).threshold
    before, hidden_before = load_runs(args.before)
    after, hidden_after = load_runs(args.after)
    result = compare(
        before, after, threshold=threshold, hidden=hidden_before | hidden_after
    )
    if args.json:
        print(json.dumps(asdict(result), indent=1))
    else:
        _print_comparison(result)
    return 0 if result.keep else 1


# --- Output ---


def _print_run(r: RunRecord) -> None:
    score = "  -  " if r.score is None else f"{r.score:.2f}"
    mark = "✗" if r.error else "✓"
    note = f"  {r.error[:80]}" if r.error else ""
    print(f"  {mark} {r.task_id} #{r.repeat}  {score}  {r.duration:.1f}s{note}")


def _print_summary(result: BenchResult) -> None:
    runs = len(result.runs)
    tasks = len(result.task_scores)
    failed = sum(r.error is not None for r in result.runs)
    score = "n/a" if result.score is None else f"{result.score:.2f}"
    print(f"\nscore {score}  ({tasks} tasks, {runs} runs, {failed} with errors)\n")
    width = max(len(t) for t in result.task_scores)
    ranked = sorted(result.task_scores.items(), key=lambda kv: (kv[1] is None, kv[1]))
    for task_id, task_score in ranked:  # worst first
        shown = "  -" if task_score is None else f"{task_score:.2f}"
        print(f"  {task_id:<{width}}  {shown}")
    a, j = result.usage, result.judge_usage
    print(
        f"\nagent {a.input_tokens:,} in / {a.output_tokens:,} out tokens"
        f" · judge {j.input_tokens:,} in / {j.output_tokens:,} out"
        f" · {result.duration:.0f}s"
    )
    print(f"results: {result.out_dir / 'results.json'}")
    print(f"report:  {result.out_dir / 'report.md'}")


def _print_comparison(c: Comparison) -> None:
    verdict = "keep" if c.keep else "reject"
    print(f"{verdict} · score {c.before:.2f} → {c.after:.2f} ({c.gain:+.2f})\n")
    for rule in c.rules:
        mark = {True: "✓", False: "✗", None: "-"}[rule.passed]
        print(f"  {mark} {rule.detail}")
    for note in c.notes:
        print(f"  note: {note}")
    changed = [(t, b, a) for t, (b, a) in c.tasks.items() if a != b]
    if changed:
        changed.sort(key=lambda x: -abs(x[2] - x[1]))
        width = max(len(t) for t, _, _ in changed[:CHANGES_SHOWN])
        print("\nbiggest changes:")
        for t, b, a in changed[:CHANGES_SHOWN]:
            print(f"  {t:<{width}}  {b:.2f} → {a:.2f}  {a - b:+.2f}")


if __name__ == "__main__":
    sys.exit(main())
