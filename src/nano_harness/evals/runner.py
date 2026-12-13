"""`nh bench`: run every task `repeats` times, score each run, save the results.

A run's score is the mean of its checks (that apply) and the judge's score, or 0
if a `required` check fails. A task's score is the mean over its repeats; the
overall score is the mean over tasks.
A run where the agent fails (rate limits after retries, a provider error, a timeout)
scores 0: it didn't do the task. A run that can't be scored (the judge's reply is
unusable) has no score. Setup problems (a missing SDK, a rejected API key, a bug
outside the agent's tools) stop the whole bench instead of scoring every run 0.
Tasks in the `holdout` file are hidden: they count in the score, but their details
go to a `hidden/` folder (results and traces) and the report shows only their total.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from types import ModuleType

from nano_harness import tracing
from nano_harness.errors import AuthError, HarnessError
from nano_harness.evals.adapter import load_adapter
from nano_harness.evals.config import Config, load_agent
from nano_harness.evals.judge import judge
from nano_harness.evals.report import write_report
from nano_harness.evals.tasks import Check, load_checks, load_tasks
from nano_harness.loop import Agent
from nano_harness.messages import RunResult, Usage, transcript
from nano_harness.providers import resolve
from nano_harness.tracing import span

HIDDEN_DIR = "hidden"  # the holdout tasks' results and traces, inside a bench folder


class CheckError(RuntimeError):
    """A check crashed: a bug in the evals, not in the agent."""


@dataclass
class RunRecord:
    task_id: str
    repeat: int
    score: float | None = None
    checks: dict[str, float] = field(default_factory=dict)
    judge_score: float | None = None
    judge_reasoning: str | None = None
    answer: str = ""
    transcript: str = ""
    tool_errors: list[str] = field(default_factory=list)  # "tool: message"
    stop_reason: str | None = None
    turns: int = 0
    duration: float = 0.0
    usage: Usage = field(default_factory=Usage)
    judge_usage: Usage = field(default_factory=Usage)
    error: str | None = None
    hidden: bool = False  # a holdout task: never shown
    details: dict = field(default_factory=dict)  # from an adapter: a reward breakdown


@dataclass
class BenchResult:
    score: float | None
    task_scores: dict[str, float | None]
    runs: list[RunRecord]
    usage: Usage  # the agent's tokens
    judge_usage: Usage
    duration: float
    out_dir: Path
    hidden: list[str] = field(default_factory=list)  # ids of the hidden tasks

    @property
    def agent_tokens_per_run(self) -> int | None:
        """The agent's tokens (in + out) per run: what one use of it costs."""
        if not self.runs:
            return None
        return round(
            (self.usage.input_tokens + self.usage.output_tokens) / len(self.runs)
        )


async def bench(
    config: Config,
    out_dir: Path,
    *,
    task_ids: list[str] | None = None,
    limit: int | None = None,
    repeats: int | None = None,
    on_run: Callable[[RunRecord], None] | None = None,
) -> BenchResult:
    """Run the benchmark and write results.json and traces.jsonl to `out_dir`."""
    agent = load_agent(config)
    run_limit = config.timeout
    if run_limit is not None and (agent.timeout is None or agent.timeout > run_limit):
        # A run that hangs (a stuck tool, a slow provider) fails instead of blocking
        # the bench; its partial transcript is kept
        agent = replace(agent, timeout=run_limit)
    for model in (agent.model, config.judge_model):
        if isinstance(model, str):
            resolve(model)  # fail now on a missing SDK, before any output
    adapter = load_adapter(config) if config.adapter is not None else None
    if adapter is not None:
        tasks = _checked(adapter.tasks(), "tasks()")
        holdout = _checked(getattr(adapter, "holdout", list)(), "holdout()")
        sources = "the adapter's tasks() and holdout()"
    else:
        assert config.tasks is not None
        tasks = load_tasks(config.tasks)
        holdout = load_tasks(config.holdout) if config.holdout is not None else []
        sources = f"{config.tasks.name} and {getattr(config.holdout, 'name', '')}"
    both = {t["id"] for t in tasks} & {t["id"] for t in holdout}
    if both:
        raise ValueError(f"These ids are in both {sources}: {', '.join(sorted(both))}")
    tasks += holdout
    hidden_ids = {t["id"] for t in holdout}
    if task_ids:
        unknown = set(task_ids) - {t["id"] for t in tasks}
        if unknown:
            raise ValueError(f"Unknown task ids: {', '.join(sorted(unknown))}")
        tasks = [t for t in tasks if t["id"] in task_ids]
    if limit is not None:
        tasks = tasks[:limit]
    checks = load_checks(config.checks) if config.checks else {}
    missing = [name for name in config.required if name not in checks]
    if missing:
        raise ValueError(
            f"required checks not found: {', '.join(missing)}"
            f" (checks: {', '.join(checks)})"
        )
    prompt = config.judge_prompt
    judge_prompt = prompt.read_text(encoding="utf-8") if prompt else None
    repeats = repeats or config.repeats

    out_dir.mkdir(parents=True, exist_ok=True)
    tracer = _Traces(out_dir, hidden_ids)
    caller_tracer = tracing.get_tracer()  # put back when the bench ends
    tracing.set_tracer(tracer)
    started = datetime.now().isoformat(timespec="seconds")
    start = time.monotonic()
    limiter = asyncio.Semaphore(config.concurrency)

    async def run(task: dict, repeat: int) -> RunRecord:
        async with limiter:
            if adapter is not None:
                record = await _run_adapter_task(adapter, agent, task, repeat, config)
            else:
                record = await _run_task(
                    agent, task, repeat, checks, config, judge_prompt
                )
        record.hidden = task["id"] in hidden_ids
        if on_run is not None:
            on_run(record)
        return record

    try:
        runs = list(
            await asyncio.gather(
                *(run(t, r) for t in tasks for r in range(1, repeats + 1))
            )
        )
    finally:
        tracing.set_tracer(caller_tracer)
        tracer.close()

    task_scores = {
        t["id"]: _mean([r.score for r in runs if r.task_id == t["id"]]) for t in tasks
    }
    result = BenchResult(
        score=_mean(list(task_scores.values())),
        task_scores=task_scores,
        runs=runs,
        usage=sum((r.usage for r in runs), Usage()),
        judge_usage=sum((r.judge_usage for r in runs), Usage()),
        duration=time.monotonic() - start,
        out_dir=out_dir,
        hidden=[t["id"] for t in tasks if t["id"] in hidden_ids],
    )
    _save(result, config, started, repeats)
    write_report(result, tasks, config.required)
    return result


async def _run_task(
    agent: Agent,
    task: dict,
    repeat: int,
    checks: dict[str, Check],
    config: Config,
    judge_prompt: str | None,
) -> RunRecord:
    record = RunRecord(task_id=task["id"], repeat=repeat)
    async with span("bench_run", task_id=task["id"], repeat=repeat):
        start = time.monotonic()
        result: RunResult | None = None
        try:
            result = await agent.run(task["input"])
        except AuthError:
            raise  # setup problem: stop the bench
        except HarnessError as exc:
            result = exc.result
            record.error = f"{type(exc).__name__}: {exc}"
        record.duration = round(time.monotonic() - start, 2)

        if result is not None:
            record.answer = result.text
            record.transcript = transcript(result.history)
            record.tool_errors = [
                f"{r.name}: {r.content}" for r in result.tool_results if r.is_error
            ]
            record.stop_reason = result.stop_reason
            record.turns = result.turns_used
            record.usage = result.usage
        if record.error is not None:
            record.score = 0.0  # the agent failed the task
            return record
        assert result is not None

        for name, check in checks.items():
            try:
                value = check(task, result)
            except Exception as exc:  # a bug in the evals, not the agent: stop
                raise CheckError(
                    f"check_{name} failed on task {task['id']!r}: {exc}"
                ) from exc
            if value is not None:
                record.checks[name] = min(1.0, max(0.0, float(value)))

        if judge_prompt is not None and config.judge_model is not None:
            try:
                async with span("judge"):
                    verdict, record.judge_usage = await judge(
                        config.judge_model, judge_prompt, task, record.transcript
                    )
            except (HarnessError, ValueError) as exc:
                record.error = f"judge: {type(exc).__name__}: {exc}"
                return record  # no score: the run couldn't be graded
            record.judge_score = verdict.score
            record.judge_reasoning = verdict.reasoning

        parts = [*record.checks.values()]
        if record.judge_score is not None:
            parts.append(record.judge_score)
        record.score = _mean(parts)
        if any(record.checks.get(name, 1.0) < 1.0 for name in config.required):
            record.score = 0.0  # a required check failed
    return record


async def _run_adapter_task(
    adapter: ModuleType, agent: Agent, task: dict, repeat: int, config: Config
) -> RunRecord:
    """One run through the adapter, which runs and scores it."""
    record = RunRecord(task_id=task["id"], repeat=repeat)
    async with span("bench_run", task_id=task["id"], repeat=repeat):
        start = time.monotonic()
        try:
            async with asyncio.timeout(config.timeout):
                run = await adapter.run(agent, task)
        except AuthError:
            raise  # setup problem: stop the bench
        except (HarnessError, TimeoutError) as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TimeoutError):
                record.error = f"the run took longer than {config.timeout}s"
            record.score = 0.0
            record.duration = round(time.monotonic() - start, 2)
            return record
        record.duration = round(time.monotonic() - start, 2)
    if run.score is not None:  # None: ungradable, left out like a failed judge
        record.score = min(1.0, max(0.0, float(run.score)))
    record.answer = run.answer
    record.transcript = run.transcript
    record.details = run.details
    record.usage = run.usage
    record.judge_usage = run.eval_usage
    record.stop_reason = run.stop_reason
    record.turns = run.turns
    record.error = run.error
    return record


# --- Helpers ---


def _checked(tasks: list[dict], where: str) -> list[dict]:
    """An adapter's tasks: dicts with unique string ids."""
    tasks = list(tasks)
    ids = [t.get("id") if isinstance(t, dict) else None for t in tasks]
    if not all(isinstance(i, str) and i for i in ids):
        raise ValueError(f"adapter {where}: every task needs a string `id`")
    if len(set(ids)) != len(ids):
        raise ValueError(f"adapter {where}: duplicate task ids")
    return tasks


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def _save(result: BenchResult, config: Config, started: str, repeats: int) -> None:
    hidden = set(result.hidden)
    data = {
        "score": result.score,
        "agent": config.agent,
        "judge_model": config.judge_model,
        "repeats": repeats,
        "hidden": result.hidden,
        "started": started,
        "duration": round(result.duration, 1),
        "usage": {"agent": asdict(result.usage), "judge": asdict(result.judge_usage)},
        "tasks": {
            task_id: {
                "score": score,
                "runs": _runs(result, task_id, full=task_id not in hidden),
            }
            for task_id, score in result.task_scores.items()
        },
    }
    path = result.out_dir / "results.json"
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    if hidden:  # their details, kept apart from what the optimizer reads
        data = {
            "tasks": {
                task_id: {"score": score, "runs": _runs(result, task_id, full=True)}
                for task_id, score in result.task_scores.items()
                if task_id in hidden
            }
        }
        path = result.out_dir / HIDDEN_DIR / "results.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8"
        )


def _runs(result: BenchResult, task_id: str, full: bool) -> list[dict]:
    """A task's runs for results.json: everything, or only their scores."""
    runs = [r for r in result.runs if r.task_id == task_id]
    if full:
        return [asdict(r) for r in runs]
    return [{"repeat": r.repeat, "score": r.score} for r in runs]


class _Traces:
    """traces.jsonl, with the hidden tasks' events in hidden/traces.jsonl instead.

    Each bench starts fresh files: a retried bench doesn't mix with an earlier one.
    """

    def __init__(self, out_dir: Path, hidden_ids: set[str]):
        self.hidden_ids = hidden_ids
        visible, hidden = (
            out_dir / "traces.jsonl",
            out_dir / HIDDEN_DIR / "traces.jsonl",
        )
        for path in (visible, hidden):
            path.unlink(missing_ok=True)
        self.visible = tracing.JSONLTracer(str(visible))
        self.hidden = None
        if hidden_ids:
            hidden.parent.mkdir(exist_ok=True)
            self.hidden = tracing.JSONLTracer(str(hidden))

    def on_event(self, event: dict) -> None:
        if self.hidden is not None and event.get("task_id") in self.hidden_ids:
            self.hidden.on_event(event)
        else:
            self.visible.on_event(event)

    def close(self) -> None:
        self.visible.close()
        if self.hidden is not None:
            self.hidden.close()
