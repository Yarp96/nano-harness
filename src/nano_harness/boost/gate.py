"""`nh compare`: the gate. A candidate version is kept only if it's clearly better.

Two benches are compared task by task, on the tasks both scored:
1. Gain: the mean per-task score change must reach the threshold.
2. Noise: the 95% bootstrap interval of that gain must be above 0. It resamples the
   tasks and each task's runs, so both kinds of noise count. With 1 task and 1 run
   there's nothing to resample: the rule is skipped and says so.
3. Hidden tasks: their mean change must not be negative, which catches a change
   that only fits the tasks the optimizer can see.
A rule that's skipped doesn't block; any rule that fails rejects.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

BOOTSTRAP_SAMPLES = 2000
CHANGES_SHOWN = 10  # tasks listed under "biggest changes"


@dataclass
class Rule:
    name: str  # "gain", "noise" or "hidden"
    passed: bool | None  # None: skipped, not enough data
    detail: str


@dataclass
class Comparison:
    keep: bool
    before: float  # mean score over the tasks compared
    after: float
    gain: float  # mean per-task change, after - before
    interval: tuple[float, float] | None  # 95% bootstrap interval of the gain
    hidden_gain: float | None  # mean change on the hidden tasks, if any
    rules: list[Rule]
    tasks: dict[str, tuple[float, float]]  # visible task -> (before, after)
    notes: list[str] = field(default_factory=list)


def compare(
    before: dict[str, list[float]],
    after: dict[str, list[float]],
    *,
    threshold: float,
    hidden: set[str] | frozenset[str] = frozenset(),
    seed: int = 0,
) -> Comparison:
    """Gate a candidate (`after`) against a baseline (`before`): run scores per task."""
    shared = [t for t in before if before[t] and after.get(t)]
    if not shared:
        raise ValueError("The two benches have no scored tasks in common")
    notes = []
    left_out = len(set(before) | set(after)) - len(shared)
    if left_out:
        notes.append(
            f"compared on the {len(shared)} tasks both benches scored;"
            f" {left_out} left out"
        )
    means = {t: (_mean(before[t]), _mean(after[t])) for t in shared}
    changes = {t: a - b for t, (b, a) in means.items()}
    gain = round(sum(changes.values()) / len(shared), 4)

    rules = [
        Rule(
            "gain",
            gain >= threshold,
            f"gain {gain:+.2f} "
            + ("reaches" if gain >= threshold else "is below")
            + f" the threshold {threshold:.2f}",
        )
    ]

    interval = None
    if len(shared) == 1 and len(before[shared[0]]) == len(after[shared[0]]) == 1:
        rules.append(
            Rule("noise", None, "1 task and 1 run: can't tell gain from noise")
        )
    else:
        interval = _bootstrap(before, after, shared, random.Random(seed))
        low, high = interval
        if low > 0:
            verdict = "is above 0"
        elif high < 0:
            verdict = "is below 0: clearly worse"
        else:
            verdict = "includes 0: could be noise"
        rules.append(
            Rule(
                "noise",
                low > 0,
                f"95% interval of the gain [{low:+.2f}, {high:+.2f}] {verdict}",
            )
        )

    hidden_gain = None
    hidden_shared = [t for t in shared if t in hidden]
    if hidden_shared:
        hidden_gain = round(
            sum(changes[t] for t in hidden_shared) / len(hidden_shared), 4
        )
        rules.append(
            Rule(
                "hidden",
                hidden_gain >= 0,
                f"hidden tasks ({len(hidden_shared)}) changed {hidden_gain:+.2f}"
                + (
                    ""
                    if hidden_gain >= 0
                    else ": the change may only fit visible tasks"
                ),
            )
        )
    else:
        rules.append(Rule("hidden", None, "no hidden tasks"))

    return Comparison(
        keep=all(r.passed is not False for r in rules),
        before=round(sum(b for b, _ in means.values()) / len(shared), 4),
        after=round(sum(a for _, a in means.values()) / len(shared), 4),
        gain=gain,
        interval=interval,
        hidden_gain=hidden_gain,
        rules=rules,
        tasks={
            t: (round(b, 4), round(a, 4))
            for t, (b, a) in means.items()
            if t not in hidden
        },
        notes=notes,
    )


def load_runs(path: str | Path) -> tuple[dict[str, list[float]], set[str]]:
    """Each task's run scores, and the hidden task ids, from a bench's results.json
    (or the folder holding it). Runs without a score are left out."""
    path = Path(path)
    if path.is_dir():
        path = path / "results.json"
    if not path.is_file():
        raise ValueError(f"No bench results at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = {
        task_id: [r["score"] for r in task["runs"] if r["score"] is not None]
        for task_id, task in data["tasks"].items()
    }
    return runs, set(data.get("hidden", []))


def format_comparison(c: Comparison) -> str:
    """The verdict, each rule, and the visible tasks that changed most."""
    verdict = "keep" if c.keep else "reject"
    lines = [f"{verdict} · score {c.before:.2f} → {c.after:.2f} ({c.gain:+.2f})", ""]
    for rule in c.rules:
        mark = {True: "✓", False: "✗", None: "-"}[rule.passed]
        lines.append(f"  {mark} {rule.detail}")
    lines += [f"  note: {note}" for note in c.notes]
    changed = [(t, b, a) for t, (b, a) in c.tasks.items() if a != b]
    if changed:
        changed.sort(key=lambda x: -abs(x[2] - x[1]))
        width = max(len(t) for t, _, _ in changed[:CHANGES_SHOWN])
        lines += ["", "biggest changes:"]
        for t, b, a in changed[:CHANGES_SHOWN]:
            lines.append(f"  {t:<{width}}  {b:.2f} → {a:.2f}  {a - b:+.2f}")
    return "\n".join(lines)


# --- Helpers ---


def _bootstrap(
    before: dict[str, list[float]],
    after: dict[str, list[float]],
    tasks: list[str],
    rng: random.Random,
) -> tuple[float, float]:
    """95% interval of the mean per-task gain: resample tasks, then each one's runs."""
    samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        total = 0.0
        for t in rng.choices(tasks, k=len(tasks)):
            b, a = before[t], after[t]
            total += _mean(rng.choices(a, k=len(a))) - _mean(rng.choices(b, k=len(b)))
        samples.append(total / len(tasks))
    samples.sort()
    low = samples[int(0.025 * BOOTSTRAP_SAMPLES)]
    high = samples[int(0.975 * BOOTSTRAP_SAMPLES) - 1]
    return round(low, 4), round(high, 4)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)
