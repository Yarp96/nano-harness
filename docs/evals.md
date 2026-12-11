# Evals: measure an agent

`nh bench` runs your agent on a set of tasks, scores every run with an LLM judge and
code checks, and writes a report that shows why tasks fail. `nh compare` tells you
whether one version is really better than another. Everything is set in
`harness.toml`, next to your agent.

## Eval files

- **`evals/tasks.jsonl`**, one task per line: `id` and `input` (a message to the
  agent) are required; `expected` describes a good outcome; any other field is passed
  to the judge and the checks.
- **`evals/rubric.md`**: what a good answer is. An LLM judge reads it, the task and
  the whole conversation (tool calls included), and scores the run from 0 to 1.
- **`evals/checks.py`** (optional): every `check_*(task, result)` function returns
  True/False, a score from 0 to 1, or `None` when it doesn't apply. Checks listed in
  `required` score the run 0 when they fail (e.g. a refund that shouldn't happen).
- **`evals/holdout.jsonl`** (optional): hidden tasks. They count in the score, but
  `/boost-agent` never sees them, and a version that makes them worse is rejected.
  Worth it from about 30 tasks.

A run's score is the mean of the judge and the checks; a task's score is the mean of
its runs; the version's score is the mean of its tasks.

## `harness.toml`

| Setting | Default | |
|---|---|---|
| `agent` | | the file that defines `agent = Agent(...)` (`file.py:name` for another name) |
| `[evals]` `tasks`, `rubric`, `checks`, `holdout` | | the eval files; a rubric needs `[judge] model` |
| `[evals]` `adapter` | | instead of the eval files: a module that lists, runs and scores tasks, e.g. an external benchmark (see `nano_harness/evals/adapter.py`) |
| `[evals]` `required` | `[]` | checks that score a run 0 when they fail |
| `[evals]` `timeout` | 300 | seconds one run may take |
| `[evals]` `repeats` | 1 | runs per task; more runs, less noise |
| `[evals]` `concurrency` | 4 | runs at the same time |
| `[judge]` `model` | | any `"provider:model"` |

`[boost]` settings are in [optimize.md](optimize.md#harnesstoml-boost).

## Commands

| Command | Does |
|---|---|
| `nh check` | the agent loads and its tools are valid |
| `nh bench` | runs the evals: `results.json`, `report.md` and `traces.jsonl` in `.nh/bench/` |
| `nh compare A B` | the gate between two benches |
| `nh report [folder \| vN]` | print a bench folder's report, or a boost version's |

A bench folder holds `results.json` (every run), `report.md` (the score, every task,
the worst tasks with the judge's reasoning and full transcripts) and `traces.jsonl`
(every event). Hidden tasks' details go to its `hidden/` folder.

## From Python

The same steps are available as functions:

```python
from pathlib import Path
from nano_harness.evals import bench, compare, load_config, load_runs

config = load_config("harness.toml")
result = await bench(config, Path(".nh/bench/mine"))
print(result.score, result.task_scores)
```

To gate two benches, as `nh compare` does:

```python
before, hidden_before = load_runs(".nh/bench/old")
after, hidden_after = load_runs(".nh/bench/new")
result = compare(before, after, threshold=0.05, hidden=hidden_before | hidden_after)
print(result.keep)
```
