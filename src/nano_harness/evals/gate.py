"""`nh compare`: the gate. A candidate version is kept only if it's clearly better.

Two benches are compared task by task, on the tasks both scored:
1. Gain: the mean per-task score change on the visible tasks must reach the
   threshold.
2. Luck: would the changed visible tasks change the same way if they ran again? The 95%
   bootstrap interval of the gain, drawing each task's runs again (the tasks stay
   the same), must be above 0. A gain of at least `clear_win` passes anyway: luck
   may be involved, but it's a candidate worth keeping. When a changed task ran
   only once on a side, luck can't be measured: the rule is skipped and lists those
   tasks (`to_confirm`), which `nh boost decide` runs again before deciding.
3. Hidden tasks: their mean change must not drop below -`hidden_margin`, which
   catches a change that only fits the tasks the optimizer can see. The margin
   lets a small dip from noise pass; given the starting version's runs, the
   change since the start must stay above it too, so dips can't add up.
A rule that's skipped doesn't block; any rule that fails rejects.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

BOOTSTRAP_SAMPLES = 2000
HOLDOUT_DIR = "holdout"  # a bench of the hidden tasks only, run after the visible ones
CHANGES_SHOWN = 10  # tasks listed under "biggest changes"


@dataclass
class Rule:
    name: str  # "gain", "luck" or "hidden"
    passed: bool | None  # None: skipped, not enough data
    detail: str


@dataclass
class Comparison:
    keep: bool
    before: float  # mean score over the visible tasks compared
    after: float
    gain: float  # mean per-task change on the visible tasks, after - before
    interval: tuple[float, float] | None  # 95% bootstrap interval of the gain
    hidden_gain: float | None  # mean change on the hidden tasks, if any
    rules: list[Rule]
    tasks: dict[str, tuple[float, float]]  # visible task -> (before, after)
    notes: list[str] = field(default_factory=list)
    to_confirm: list[str] = field(default_factory=list)  # changed, too few runs


def compare(
    before: dict[str, list[float]],
    after: dict[str, list[float]],
    *,
    threshold: float,
    clear_win: float | None = None,
    hidden: set[str] | frozenset[str] = frozenset(),
    hidden_margin: float = 0.0,
    hidden_start: dict[str, list[float]] | None = None,
    seed: int = 0,
) -> Comparison:
    """Gate a candidate (`after`) against a baseline (`before`): run scores per task.
    `hidden_start`: the starting version's runs, to check the hidden tasks since."""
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
    visible = [t for t in shared if t not in hidden]
    if not visible:
        raise ValueError("The two benches have no visible tasks in common")
    gain = round(sum(changes[t] for t in visible) / len(visible), 4)

    rules = [
        Rule(
            "gain",
            gain >= threshold,
            f"gain {gain:+.3f} "
            + ("reaches" if gain >= threshold else "is below")
            + f" the threshold {threshold:.3f}",
        )
    ]

    interval = None
    changed = [t for t in visible if round(changes[t], 4) != 0]
    to_confirm = [t for t in changed if min(len(before[t]), len(after[t])) < 2]
    if not changed:
        rules.append(Rule("luck", None, "no task changed"))
    elif to_confirm:
        rules.append(
            Rule(
                "luck",
                None,
                f"{len(to_confirm)} of the {len(changed)} changed tasks ran once on"
                " a side: can't tell luck from a real change",
            )
        )
    else:
        interval = _bootstrap(before, after, visible, random.Random(seed))
        low, high = interval
        passed = low > 0
        if low > 0:
            verdict = "is above 0: not luck"
        elif clear_win is not None and gain >= clear_win:
            passed = True
            verdict = (
                f"includes 0, but a gain of {gain:+.2f} is a clear win"
                f" (≥ {clear_win:.2f}): kept anyway"
            )
        elif high < 0:
            verdict = "is below 0: clearly worse"
        else:
            verdict = "includes 0: could be luck"
        rules.append(
            Rule(
                "luck",
                passed,
                f"95% interval of the gain when runs are redrawn"
                f" [{low:+.2f}, {high:+.2f}] {verdict}",
            )
        )

    hidden_gain = None
    hidden_shared = [t for t in shared if t in hidden]
    if hidden_shared:
        hidden_gain = round(
            sum(changes[t] for t in hidden_shared) / len(hidden_shared), 4
        )
        detail = f"hidden tasks ({len(hidden_shared)}) changed {hidden_gain:+.3f}"
        passed = hidden_gain >= -hidden_margin
        started = [t for t in hidden_shared if (hidden_start or {}).get(t)]
        if started:
            since = round(
                sum(means[t][1] - _mean(hidden_start[t]) for t in started)
                / len(started),
                4,
            )
            detail += f", {since:+.3f} since the start"
            passed = passed and since >= -hidden_margin
        if not passed:
            detail += ": the change may only fit visible tasks"
        elif hidden_margin and hidden_gain < 0:
            detail += f" (a dip within the margin {hidden_margin:.3f})"
        rules.append(Rule("hidden", passed, detail))
    else:
        rules.append(Rule("hidden", None, "no hidden tasks"))

    return Comparison(
        keep=all(r.passed is not False for r in rules),
        before=round(sum(means[t][0] for t in visible) / len(visible), 4),
        after=round(sum(means[t][1] for t in visible) / len(visible), 4),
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
        to_confirm=to_confirm,
    )


def load_runs(path: str | Path) -> tuple[dict[str, list[float]], set[str]]:
    """Each task's run scores, and the hidden task ids, from a bench's results.json
    (or the folder holding it). Runs without a score are left out. A version benched
    in two parts has its hidden tasks' bench in `holdout/`: both are read."""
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
    hidden = set(data.get("hidden", []))
    holdout = path.parent / HOLDOUT_DIR / "results.json"
    if holdout.is_file():
        holdout_runs, holdout_hidden = load_runs(holdout)
        runs |= holdout_runs
        hidden |= holdout_hidden
    return runs, hidden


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
    """95% interval of the mean per-task gain when each task's runs are drawn again.

    The tasks stay the same: this measures luck in the runs. Whether a gain holds
    on other tasks is the hidden tasks' job.
    """
    samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        total = 0.0
        for t in tasks:
            b, a = before[t], after[t]
            total += _mean(rng.choices(a, k=len(a))) - _mean(rng.choices(b, k=len(b)))
        samples.append(total / len(tasks))
    samples.sort()
    low = samples[int(0.025 * BOOTSTRAP_SAMPLES)]
    high = samples[int(0.975 * BOOTSTRAP_SAMPLES) - 1]
    return round(low, 4), round(high, 4)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)
