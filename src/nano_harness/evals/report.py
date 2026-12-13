"""report.md: what Claude Code reads after a bench to decide what to change.

The score, each visible task's score, problems across runs, and the worst tasks in
detail (expected outcome, checks, judge reasoning, full transcript). It stays
compact by showing few tasks, never by cutting their content.
Hidden tasks count in the score but appear only as a total, never their content.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nano_harness.evals.runner import BenchResult, RunRecord

WORST_TASKS = 5  # tasks shown in detail


def write_report(result: BenchResult, tasks: list[dict], required: list[str]) -> Path:
    """Write report.md next to results.json and return its path."""
    path = result.out_dir / "report.md"
    path.write_text(render_report(result, tasks, required), encoding="utf-8")
    return path


def render_report(result: BenchResult, tasks: list[dict], required: list[str]) -> str:
    hidden = set(result.hidden)
    visible = [r for r in result.runs if r.task_id not in hidden]
    sections = [
        _summary(result),
        _task_table(result, hidden),
        _across_runs(visible, required),
        _worst_tasks(result, hidden, tasks, required),
    ]
    return "\n\n".join(sections) + "\n"


# --- Sections ---


def _summary(result: BenchResult) -> str:
    runs = result.runs
    repeats = max((r.repeat for r in runs), default=0)
    errors = sum(r.error is not None for r in runs)
    per_run = sum(r.duration for r in runs) / len(runs) if runs else 0.0
    a, j = result.usage, result.judge_usage
    agent_per_run = result.agent_tokens_per_run
    agent_text = f" ({agent_per_run:,} per run)" if agent_per_run is not None else ""
    return (
        "# Bench report\n\n"
        f"**Score {_score(result.score)}** · {len(result.task_scores)} tasks"
        f", {_count(repeats, 'run')} each · {_count(errors, 'run')} with errors\n\n"
        f"- Tokens: agent {a.input_tokens:,} in / {a.output_tokens:,} out{agent_text}"
        f" · judge {j.input_tokens:,} in / {j.output_tokens:,} out\n"
        f"- Time: {result.duration:.0f}s in total, {per_run:.1f}s per run"
    )


def _task_table(result: BenchResult, hidden: set[str]) -> str:
    scores = {t: s for t, s in result.task_scores.items() if t not in hidden}
    repeats = any(r.repeat > 1 for r in result.runs)
    lines = [
        "## Tasks, worst first",
        "",
        "| Task | Score |" + (" Runs |" if repeats else ""),
        "|---|---|" + ("---|" if repeats else ""),
    ]
    for task_id, score in _ranked(scores):
        row = f"| {task_id} | {_score(score)} |"
        if repeats:
            runs = " ".join(
                _score(r.score) for r in result.runs if r.task_id == task_id
            )
            row += f" {runs} |"
        lines.append(row)
    if hidden:
        found = [
            s for t, s in result.task_scores.items() if t in hidden and s is not None
        ]
        mean = sum(found) / len(found) if found else None
        lines += ["", f"Hidden tasks: {len(hidden)}, score {_score(mean)} (not shown)."]
    return "\n".join(lines)


def _across_runs(runs: list[RunRecord], required: list[str]) -> str:
    lines = ["## Across runs", ""]
    stops = Counter(r.stop_reason for r in runs if r.stop_reason)
    lines.append(f"- Stop reasons: {_counts(stops) or 'none'}")
    errors = [r.error for r in runs if r.error]
    agent_errors = Counter(
        e.partition(":")[0] for e in errors if not e.startswith("judge:")
    )
    if agent_errors:
        lines.append(f"- Agent errors: {_counts(agent_errors)}")
    ungraded = sum(e.startswith("judge:") for e in errors)
    if ungraded:
        lines.append(f"- Runs the judge couldn't grade: {ungraded}")
    failed = Counter(n for r in runs for n in required if r.checks.get(n, 1.0) < 1.0)
    if failed:
        lines.append(f"- Required checks failed: {_counts(failed)}")
    tool_errors = [e.partition(": ") for r in runs for e in r.tool_errors]
    if tool_errors:
        lines.append(f"- Tool errors: {len(tool_errors)}")
        examples: dict[str, str] = {}
        for tool, _, message in tool_errors:
            examples.setdefault(tool, message)
        for tool, n in Counter(t for t, _, _ in tool_errors).most_common():
            lines.append(f"  - {tool} ({n}), e.g. {_one_line(examples[tool])!r}")
    return "\n".join(lines)


def _worst_tasks(
    result: BenchResult, hidden: set[str], tasks: list[dict], required: list[str]
) -> str:
    scores = {t: s for t, s in result.task_scores.items() if t not in hidden}
    failing = [(t, s) for t, s in _ranked(scores) if s is not None and s < 1.0]
    if not failing:
        return "## Worst tasks\n\nEvery visible task scored 1.00."
    by_id = {t["id"]: t for t in tasks}
    sections = ["## Worst tasks"]
    for task_id, score in failing[:WORST_TASKS]:
        runs = [r for r in result.runs if r.task_id == task_id]
        sections.append(_task_detail(by_id[task_id], score, runs, required))
    if len(failing) > WORST_TASKS:
        more = len(failing) - WORST_TASKS
        sections.append(f"{more} more tasks scored below 1.00 (see the table).")
    return "\n\n".join(sections)


def _task_detail(
    task: dict, score: float, runs: list[RunRecord], required: list[str]
) -> str:
    run = min(runs, key=lambda r: (r.score is None, r.score))  # the worst graded run
    lines = [f"### {task['id']} · {_score(score)}", ""]
    if "expected" in task:
        lines.append(f"- **Expected:** {_one_line(str(task['expected']))}")
    if len(runs) > 1:
        shown = " ".join(_score(r.score) for r in runs)
        lines.append(f"- **Runs:** {shown}; run {run.repeat} is shown")
    if run.checks:
        checks = " · ".join(
            f"{name} {value:.2f}" + (" (required)" if name in required else "")
            for name, value in run.checks.items()
        )
        lines.append(f"- **Checks:** {checks}")
    if run.details:
        lines.append("- **Details:**")
        lines += [f"  - {k}: {_one_line(str(v))}" for k, v in run.details.items()]
    if run.judge_score is not None:
        reasoning = _one_line(run.judge_reasoning or "")
        lines.append(f"- **Judge {run.judge_score:.2f}:** {reasoning}")
    lines.append(f"- **Ended:** {run.stop_reason} after {_count(run.turns, 'turn')}")
    if run.error:
        lines.append(f"- **Error:** {_one_line(run.error)}")
    text = run.transcript
    fence = "````" if "```" in text else "```"
    lines += ["", f"{fence}text", text, fence]
    return "\n".join(lines)


# --- Helpers ---


def _ranked(scores: dict[str, float | None]) -> list[tuple[str, float | None]]:
    """Worst first; tasks without a score last."""
    return sorted(scores.items(), key=lambda kv: (kv[1] is None, kv[1]))


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _counts(counter: Counter) -> str:
    return ", ".join(f"{key} ({n})" for key, n in counter.most_common())


def _one_line(text: str) -> str:
    """Fit text in one Markdown bullet: no line breaks."""
    return " ".join(text.split())
