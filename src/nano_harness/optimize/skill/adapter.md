# Bench through an adapter

Use an adapter when the tasks and the grading come from somewhere else: an existing
benchmark with its own environment, simulated users or grader, or the user's own
test system. The adapter runs the agent on a task and returns a score; `nh` does the
rest as usual (repeats, reports, the gate, versions, hidden tasks). If plain tasks
and a judge prompt can express the evals, use [evals.md](evals.md) instead: it's simpler.

## The module

Write a Python file next to `harness.toml`, e.g. `my_bench.py`:

```python
from nano_harness import Agent
from nano_harness.evals import Run


def tasks() -> list[dict]:
    """The tasks to bench, each a dict with a unique string "id". An "expected"
    entry, if any, is shown in reports."""


async def run(agent: Agent, task: dict) -> Run:
    """Run the agent on one task and score it."""


def holdout() -> list[dict]:  # optional
    """Hidden tasks, same shape: they count in the score but are never shown."""
```

`Run` fields: `score` (0 to 1, or None when the run can't be graded), `transcript`
(the whole run, shown in reports), `answer` (the agent's last message), `details` (a
dict shown in reports, e.g. a reward breakdown), `usage` (the agent's tokens),
`eval_usage` (tokens of simulated users or judges), `stop_reason`, `turns` and
`error`.

In `harness.toml`, the adapter replaces the eval files:

```toml
[evals]
adapter = "my_bench.py"
```

## Guidelines

- **Score what the agent controls.** When the environment fails (a simulated user
  quits at once, a service errors), return `score=None`: the run is left out instead
  of counting against the agent.
- **Explain scores.** Put the parts of the score in `details` (what passed, what was
  missed): the improvement phase diagnoses failures from them.
- **Make the transcript complete**: every message and tool call, uncut. It's what
  the improvement phase reads to find causes.
- **Expect noise** when a simulated user or an LLM grades runs: the same agent can
  score several points apart between benches. Use `repeats = 2` or more.
- **Keep ids stable** across runs, and use a benchmark's own test split, if it has
  one, as `holdout()`.
- `nh` applies `[evals] timeout` to each run; don't add your own.
- The adapter is part of the evals: it's locked during improvement sessions.

## Check it

`nh check`, then `nh bench -n 3` on a few tasks. Read the report: the transcripts
and details should show why each run scored what it did. Then bench everything, show
the user the score and what drives it, and get their approval as in
[evals.md](evals.md) step 6.
