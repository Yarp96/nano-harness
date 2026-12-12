"""Checking the judge with runs the user has graded.

- A **dispute** says one run's judge score looks wrong: the run, the judge's score,
  the score it should have had, and why. `nh judge dispute` saves it in
  `.nh/disputes.jsonl`; anyone can file one (the coding agent does, during sessions).
- The user settles each: `nh judge accept` turns it into a **judge case** in the
  cases file (`[judge] cases`), `nh judge reject` drops it.
- `nh judge check` grades every case again and reports how often the judge agrees
  with the user. A judge prompt change is worth keeping when agreement goes up,
  never just because the agent's score does. Cases in `[judge] holdout` count but
  are never shown, so a prompt fitted to the visible cases shows up as no better on
  them.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from nano_harness.evals.config import Config
from nano_harness.evals.judge import judge
from nano_harness.evals.tasks import load_tasks
from nano_harness.messages import Usage

DISPUTES_FILE = Path(".nh") / "disputes.jsonl"
DEFAULT_CASES = Path("evals") / "judge_cases.jsonl"
AGREE_WITHIN = 0.25  # the judge agrees when its mean score is this close to the user's


@dataclass
class CaseResult:
    id: str
    should_be: float
    scores: list[float]  # one per judge run (failed runs left out)
    hidden: bool = False

    @property
    def mean(self) -> float | None:
        return sum(self.scores) / len(self.scores) if self.scores else None

    @property
    def agrees(self) -> bool:
        return self.mean is not None and abs(self.mean - self.should_be) <= AGREE_WITHIN


@dataclass
class JudgeCheck:
    model: str
    prompt: Path
    results: list[CaseResult]
    usage: Usage = field(default_factory=Usage)


def dispute(
    config: Config,
    bench_dir: Path,
    task_id: str,
    should_be: float,
    why: str,
    repeat: int = 1,
) -> dict:
    """Save a dispute about one run of a bench. Returns it."""
    if not 0 <= should_be <= 1:
        raise ValueError("The score it should have had must be from 0 to 1")
    if not why.strip():
        raise ValueError("Say why the judge's score is wrong (--why)")
    if config.tasks is None:
        raise ValueError("Disputes are about the judge: there is no judge prompt")
    results = bench_dir / "results.json"
    if not results.is_file():
        raise ValueError(f"No results.json in {bench_dir}")
    data = json.loads(results.read_text(encoding="utf-8"))
    runs = data["tasks"].get(task_id, {}).get("runs", [])
    run = next((r for r in runs if r.get("repeat") == repeat), None)
    if run is None or "transcript" not in run:
        raise ValueError(f"No visible run #{repeat} of task {task_id!r} in {bench_dir}")
    if run.get("judge_score") is None:
        raise ValueError(f"Run #{repeat} of task {task_id!r} has no judge score")
    task = next((t for t in load_tasks(config.tasks) if t["id"] == task_id), None)
    if task is None:
        raise ValueError(f"Task {task_id!r} isn't in {config.tasks.name}")

    where = bench_dir.name
    if re.fullmatch(r"v\d+", where):  # every boost session has a v1: name the session
        where = f"{bench_dir.parent.name}/{where}"
    case = {
        "id": f"{task_id}@{where}#{repeat}",
        "task": task,
        "transcript": run["transcript"],
        "judge_score": run["judge_score"],
        "judge_reasoning": run.get("judge_reasoning"),
        "should_be": should_be,
        "why": why.strip(),
    }
    known = {c["id"] for c in load_disputes(config) + _read(_cases_path(config))}
    if case["id"] in known:
        raise ValueError(f"{case['id']} is already disputed or a judge case")
    _write(config.root / DISPUTES_FILE, [*load_disputes(config), case])
    return case


def load_disputes(config: Config) -> list[dict]:
    """The open disputes, oldest first."""
    return _read(config.root / DISPUTES_FILE)


def accept(config: Config, n: int, should_be: float | None = None) -> Path:
    """Turn dispute `n` (from 1) into a judge case, with the user's score if given.
    Returns the cases file."""
    disputes = load_disputes(config)
    case = _pick(disputes, n)
    if should_be is not None:
        if not 0 <= should_be <= 1:
            raise ValueError("The score must be from 0 to 1")
        case["should_be"] = should_be
    path = _cases_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, [*_read(path), case])
    _write(config.root / DISPUTES_FILE, [d for d in disputes if d is not case])
    return path


def reject(config: Config, n: int) -> dict:
    """Drop dispute `n` (from 1). Returns it."""
    disputes = load_disputes(config)
    case = _pick(disputes, n)
    _write(config.root / DISPUTES_FILE, [d for d in disputes if d is not case])
    return case


async def check_judge(
    config: Config,
    prompt: Path | None = None,
    repeats: int = 3,
    on_case: Callable[[CaseResult], None] | None = None,
) -> JudgeCheck:
    """Grade every judge case `repeats` times with the judge prompt (the config's,
    or another one to try) and compare with the user's scores."""
    if config.judge_model is None:
        raise ValueError('No judge to check: set [judge] model = "provider:..."')
    prompt = prompt or config.judge_prompt
    if prompt is None:
        raise ValueError("No judge prompt to check: set [judge] prompt")
    cases = [(c, False) for c in _read(_cases_path(config))]
    if config.judge_holdout is not None:
        cases += [(c, True) for c in _read(config.judge_holdout)]
    if not cases:
        raise ValueError(
            "No judge cases yet: dispute wrong scores (nh judge dispute), then accept"
            " the ones you agree with (nh judge accept)"
        )
    prompt_text = prompt.read_text(encoding="utf-8")
    limiter = asyncio.Semaphore(config.concurrency)
    usage = Usage()

    async def grade(case: dict) -> float | None:
        nonlocal usage
        async with limiter:
            try:
                verdict, used = await judge(
                    config.judge_model, prompt_text, case["task"], case["transcript"]
                )
            except ValueError:  # an unusable reply: left out
                return None
        usage = usage + used
        return verdict.score

    async def check(case: dict, hidden: bool) -> CaseResult:
        scores = await asyncio.gather(*(grade(case) for _ in range(repeats)))
        result = CaseResult(
            case["id"],
            case["should_be"],
            [s for s in scores if s is not None],
            hidden,
        )
        if on_case is not None:
            on_case(result)
        return result

    results = await asyncio.gather(*(check(c, hidden) for c, hidden in cases))
    return JudgeCheck(config.judge_model, prompt, list(results), usage)


def summary(check: JudgeCheck, hidden: bool) -> str:
    """One line: agreement and spread, over the visible or the hidden cases."""
    results = [r for r in check.results if r.hidden == hidden]
    if not results:
        return "no cases"
    graded = [r for r in results if r.mean is not None]
    agree = sum(r.agrees for r in results)
    error = sum(abs(r.mean - r.should_be) for r in graded) / max(len(graded), 1)
    spread = sum(max(r.scores) - min(r.scores) for r in graded) / max(len(graded), 1)
    return (
        f"agrees on {agree} of {len(results)} · mean error {error:.2f}"
        f" · spread between runs {spread:.2f}"
    )


def agreement(check: JudgeCheck, hidden: bool) -> float:
    results = [r for r in check.results if r.hidden == hidden]
    return sum(r.agrees for r in results) / len(results) if results else 0.0


# --- Helpers ---


def _cases_path(config: Config) -> Path:
    return config.judge_cases or config.root / DEFAULT_CASES


def _pick(disputes: list[dict], n: int) -> dict:
    if not 1 <= n <= len(disputes):
        raise ValueError(f"No dispute {n}: there are {len(disputes)} (nh judge list)")
    return disputes[n - 1]


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _write(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
