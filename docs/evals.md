# Evals: measure an agent

`nh bench` runs your agent on a set of tasks, scores every run with an LLM judge and
code checks, and writes a report that shows why tasks fail. `nh compare` tells you
whether one version is really better than another. Everything is set in
`harness.toml`, next to your agent.

## Eval files

- **`evals/tasks.jsonl`**, one task per line: `id` and `input` (a message to the
  agent) are required; `expected` describes a good outcome; any other field is passed
  to the judge and the checks.
- **`evals/judge_prompt.md`**: the judge's instructions, what a good answer is. An
  LLM judge reads it, the task and the whole conversation (tool calls included), and
  scores the run from 0 to 1.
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
| `[evals]` `tasks`, `checks`, `holdout` | | the eval files |
| `[evals]` `adapter` | | instead of the eval files: a module that lists, runs and scores tasks, e.g. an external benchmark (see `nano_harness/evals/adapter.py`) |
| `[evals]` `required` | `[]` | checks that score a run 0 when they fail |
| `[evals]` `timeout` | 300 | seconds one run may take |
| `[evals]` `repeats` | 1 | runs per task; more runs, less noise |
| `[evals]` `concurrency` | 4 | runs at the same time |
| `[judge]` `model` | | any `"provider:model"` |
| `[judge]` `prompt` | | the judge's instructions (needs `model`) |
| `[judge]` `cases` | `evals/judge_cases.jsonl` | runs you graded, to check the judge (`nh judge accept` writes them) |
| `[judge]` `holdout` | | more graded runs, never shown: they catch a judge prompt fitted to the visible cases |

`[boost]` settings are in [optimize.md](optimize.md#harnesstoml-boost).

## Commands

| Command | Does |
|---|---|
| `nh check` | the agent loads and its tools are valid |
| `nh bench` | runs the evals: `results.json`, `report.md` and `traces.jsonl` in `.nh/bench/` |
| `nh compare A B` | the gate between two benches |
| `nh report [folder \| vN]` | print a bench folder's report, or a boost version's |
| `nh judge dispute <folder \| vN> <task> --score S --why "..."` | say a run's judge score looks wrong |
| `nh judge list` / `accept N` / `reject N` | settle the disputes: accepted ones become judge cases |
| `nh judge check [--prompt other.md]` | grade the judge cases again: does the judge agree with you? |

A bench folder holds `results.json` (every run), `report.md` (the score, every task,
the worst tasks with the judge's reasoning and full transcripts) and `traces.jsonl`
(every event). Hidden tasks' details go to its `hidden/` folder.

## Checking the judge

The judge makes mistakes too: a correct answer scored 0 because the question was
ambiguous, reasoning that misreads the conversation. Fixing it must not depend on the
agent's score, because a looser judge prompt always raises the score. So:

1. Anyone who spots a wrong verdict files a **dispute** (`nh judge dispute`): the
   run, the judge's score, the score it should have had, and why. `/boost-agent`
   does this while it works, without changing anything.
2. You settle each dispute: `/boost-agent` shows you each one and asks accept, accept
   with your own score, or reject, then runs the command for you (or run
   `nh judge list`, then `accept` or `reject`, yourself). An accepted
   dispute becomes a **judge case**: a run with the score you say is right. The
   judge cases test the judge, as the tasks test the agent.
3. `nh judge check` grades every case again and shows how often the judge agrees with
   you and how much its scores vary. `--prompt candidate.md` compares a new judge
   prompt with the current one: keep it only if it agrees with you more, including on
   the hidden cases in `[judge] holdout`.

Change the judge between improvement sessions only: within a session it must stay the
same, or scores can't be compared.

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
