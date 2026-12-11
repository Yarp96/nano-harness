# nano-harness — Plan

> Direction set 2026-12-10. Brainstormed and agreed; not implemented yet.
> The agent library built so far (M0–M7) is the runtime this plan builds on; its
> design record is in [docs/runtime-design.md](docs/runtime-design.md).

## Vision

nano-harness is **a tool that improves an agent automatically**, not another agent
framework.

You build an agent with the nano-harness library, write a few tasks and describe what
"good" means. Then your own Claude Code runs the **`/boost-agent`** skill: it benchmarks the
agent, reads the traces and the judge's verdicts, changes the agent's code, and
benchmarks again. A version is kept only when it is measurably better. Every version is
saved, so nothing is lost.

```
  agent v0 ──► benchmark ──► traces + judge scores ──► Claude Code reads the report
     ▲                                                          │
     │                                              edits prompt, tool descriptions,
     │                                                     tool code
     │                                                          ▼
  keep v1 ◄── only if clearly better ◄── benchmark ◄──────── agent v1
```

The user is free to do whatever they want: any agent, any tasks, any judge model, any
budget. Ready-made cookbooks (support agent, coding agent, RAG agent…) come later.

## Principles

1. **The user decides.** Budget, judge model, threshold and what may be edited are all
   settings. No hidden opinions.
2. **Honest numbers.** The tool never forbids a small budget. It says what the data can
   and can't show (e.g. "1 run per task: can't separate improvement from noise").
3. **Nothing is lost.** Every version is a git commit with a tag, kept or not.
4. **Locked evals.** The optimizer can't see the hidden tasks, and can't edit tasks, the
   judge or the config. `nh` enforces this; it doesn't just ask.
5. **Numbers decide, Claude Code diagnoses.** The gate keeps or rejects a version from the
   judge's scores. Claude Code wrote the change, so it doesn't grade it; its job is to
   explain *why* things fail and to fix them.
6. **Deterministic steps in `nh`, judgment in Claude Code.** Committing, benchmarking,
   comparing and reverting are `nh` commands, so they behave the same every time. The
   skill decides *what* to change.
7. **Small and low-dependency.** Standard library only for the new parts (`tomllib`,
   `argparse`, `json`, `random`). The runtime library stays small.

## Decisions (2026-12-10)

| Topic | Decision |
|---|---|
| What `/boost-agent` may change | System prompt, tool descriptions **and tool code** (including adding tools). Settings matter less. |
| Agent contract | A nano-harness `Agent` only, for now. |
| Who runs the loop | The user's own Claude Code, through the `/boost-agent` skill. |
| Second judge | Claude Code: reviews traces and judge output, decides changes. Not the gate. |
| Autonomy | `/boost-agent` runs on its own until the budget is spent; no approval per change. |
| Budget | User-set: tasks × repeats × versions, minimum 1 × 1 × 1. |
| Judge model | User-set, any `"provider:model"` the library supports. |
| Versions | Git branch + worktree per boost session; every version tagged. |
| Eval format | Tasks as JSONL, a rubric in Markdown, optional Python checks. |
| Name | Keep **nano-harness**; the skill is **`/boost-agent`** (says what it acts on). The `nh boost …` commands and `boost/<session>` branches keep the short word. |
| On hold | Hooks (may return later as something `/boost-agent` can edit), `run()` function contract. |

## How it works — the user's view

```bash
uv tool install nano-harness        # gives the `nh` command (and the library)
cd my-project
nh init                             # harness.toml, evals/ starter, installs /boost-agent
# write evals/tasks.jsonl and evals/rubric.md
nh bench                            # optional: see the baseline score first
```
Then in Claude Code: **`/boost-agent`**. When it finishes, review the `boost/<session>`
branch like a pull request and merge it, or don't.

### The user's project

```
my-project/
  my_agent/
    agent.py            # exposes `agent = Agent(...)`    ← editable
    tools.py            # @tool functions                 ← editable
    system.md           # system prompt                   ← editable
  evals/                                                  ← locked
    tasks.jsonl
    rubric.md
    checks.py           # optional
  harness.toml                                            ← locked
  .claude/skills/boost-agent/SKILL.md                           ← installed by `nh init`
  .nh/                  # results, reports, traces (gitignored)
```

## `harness.toml`

```toml
agent = "my_agent.agent:agent"        # import path of the Agent object

[evals]
tasks  = "evals/tasks.jsonl"
rubric = "evals/rubric.md"
checks = "evals/checks.py"            # optional
holdout = 0.3                         # share of tasks hidden from /boost-agent (optional)

[judge]
model = "anthropic:claude-sonnet-5-5" # user's choice
# weights: how the rubric score and each check combine (default: equal)

[boost]
versions  = 5                         # how many changes to try (min 1)
repeats   = 1                         # runs per task (min 1)
concurrency = 4                       # runs at the same time
threshold = 0.05                      # score gain needed to keep a version
patience  = 3                         # stop after N rejections in a row (optional)
max_cost  = 10.0                      # stop when spent; see open questions (optional)
editable  = ["my_agent/"]             # everything else is locked
allow_dependencies = false            # may /boost-agent add packages?
copy = [".env"]                       # untracked files the worktree needs
```

## Evals

The standard shape of eval frameworks (e.g. Inspect AI's dataset → solver → scorer). The
agent is the solver; the user provides the other two.

**Tasks — `evals/tasks.jsonl`**, one JSON object per line:
```jsonl
{"id": "refund-1", "input": "I want a refund for order 123", "expected": "Refund issued for order 123"}
{"id": "vague-1",  "input": "it doesn't work"}
```
- `id` and `input` (a string) are required; `expected` is optional.
- Any other field is kept as metadata and passed to the judge and checks.
- `"split": "holdout"` on a task forces it into the hidden set.

**Rubric — `evals/rubric.md`**: free text describing a good answer. The judge model gets
the task, the agent's final answer and its tool calls, and returns structured output
`{score: 0–1, reasoning: str}` (uses `generate(..., response_format=...)`).

**Checks — `evals/checks.py`** (optional): every function named `check_*` is collected.
Each returns True/False or a score from 0 to 1, or `None` when it doesn't apply to a task.
```python
def check_calls_refund_tool(task, result) -> bool:     # or a float 0–1
    return any(c.name == "issue_refund" for c in result.tool_calls)
```
`result` gives the final text, tool calls and results, history, usage and stop reason.

**Scores:** each run's score = weighted mean of the rubric score and the checks →
each task's score = mean over its repeats → the version's score = mean over tasks.

## Versions: branch, worktree, tags

- `nh boost start` creates branch `boost/<session>` from `HEAD`, checked out in a
  worktree **next to** the project (`../my-project.boost-<session>/`), so tools like
  pytest don't scan it twice and the user can keep working in the main folder.
- Files listed in `copy` (e.g. `.env`) are copied in; uv builds the worktree's
  environment from its cache.
- Each version is a commit tagged `boost/<session>/vN`; `v0` is the baseline.
- **Rejected:** the tag stays (nothing lost), the branch moves back to the best version.
- **Kept:** the branch stays on the new version.
- Results live in the main project's `.nh/runs/<session>/vN/`, so removing the worktree
  keeps them.
- Uncommitted changes in the main folder are not included; `nh boost start` warns.
- A git repository is required.

## The gate (`nh compare`)

Compares the candidate with the best version so far, task by task:

1. **Score:** the mean per-task gain must be ≥ `threshold`.
2. **Noise:** with enough data (more than one task or repeat), a paired bootstrap 95%
   confidence interval of the gain must be above 0. With 1 task × 1 repeat this step is
   skipped and the verdict says so.
3. **Hidden tasks:** the gain is measured on all tasks, and the hidden ones must not get
   worse — this catches changes that only fit the tasks `/boost-agent` can see.
4. **Constraints (optional):** e.g. cost or latency must not rise more than X%.

Output: `keep` or `reject`, plus the numbers behind it, as text and JSON.

## The report (what Claude Code reads)

`.nh/runs/<session>/vN/report.md`, kept compact on purpose:
- overall score, gain vs the best version, cost, tokens, latency
- the worst visible tasks: input, final answer, judge reasoning, failed checks, and the
  run as a short trace in the `PrettyTracer` format (tool calls, errors, retries)
- tool errors and stop reasons (`max_turns`, `max_tokens`…) across all runs
- hidden tasks: totals only, never their content
- the history so far: each version, its hypothesis, kept or rejected

## The `/boost-agent` skill

Installed by `nh init` to `.claude/skills/boost-agent/SKILL.md`. Its description, shown in
Claude Code's slash menu: *"Improve your agent automatically: benchmark, change, keep only
what scores better."* Each round:

1. Read the latest report and the version history.
2. Form 1–3 hypotheses about why tasks fail.
3. Make focused changes inside `editable` paths only.
4. `nh check` — the agent loads, tool schemas are valid, the user's tool tests pass.
5. `nh boost commit "<hypothesis>"` — rejects edits to locked paths, commits, tags.
6. `nh boost decide` — benchmarks, runs the gate, keeps or reverts.
7. Repeat until `versions`, `patience` or `max_cost` is reached.

Rules in the skill: never edit evals or config; no new dependencies unless allowed; one
idea per version so results stay readable; explain each change in the commit message.
At the end, `nh boost finish` writes `summary.md`: every version's score, what was tried,
what worked, and the final diff against the baseline.

## The `nh` CLI

| Command | Does |
|---|---|
| `nh init` | create `harness.toml`, an `evals/` starter, install `/boost-agent`, gitignore `.nh/` |
| `nh check` | agent loads, schemas valid, tool tests pass |
| `nh bench` | run every task `repeats` times, score them, write results + report |
| `nh compare A B` | the gate between two versions |
| `nh report [vN]` | print a version's report |
| `nh boost start` | branch + worktree, baseline benchmark (`v0`) |
| `nh boost commit "msg"` | locked-path check, commit, tag |
| `nh boost decide` | bench + compare + keep or revert |
| `nh boost finish` | summary; optionally remove the worktree |

## Code layout (this repo)

```
src/nano_harness/          # runtime library — unchanged
  boost/
    config.py              # harness.toml
    tasks.py               # load tasks, holdout split
    runner.py              # run tasks × repeats, capture traces and usage
    judge.py               # rubric judge + checks → scores
    gate.py                # paired comparison, bootstrap
    report.py              # report.md
    versions.py            # worktree, commits, tags, locked paths
    cli.py                 # `nh` entry point
  boost/skill/SKILL.md     # copied into the user's project by `nh init`
examples/support/          # example agent + evals used to test the whole loop
```

## Milestones

Each has a "done" check; nothing is done without it.

- **B0 — Example target.** ✅ (2026-12-10) `examples/support/`: an Acme Gadgets support
  agent (`gpt-6-luna`, also the judge), 16 tasks, a rubric, two checks. Baseline judge mean 0.63;
  failures match its planned weak spots (loose order ids, refund policy unknown, no
  date, title-only FAQ search). Runtime gaps found while planning were fixed first:
  longer retry waits with retry-after, partial `error.result` on failed runs, the
  agent timeout applies to `Chat` too, `transcript()`, `RunResult.tool_calls` /
  `tool_results`.
- **B1 — Bench.** ✅ (2026-12-10) `nano_harness/boost/`: config, tasks + checks, judge,
  runner, `nh bench` (`-r` repeats, `-t` task, `-n` limit, `--concurrency`, `-o` out).
  Writes `results.json` (per run: scores, checks, judge reasoning, answer, transcript,
  tokens, time, error) and `traces.jsonl` (every event tagged with `task_id`).
  - Agent failures (rate limits after retries, provider errors, timeouts) score 0;
    a run the judge can't grade has no score; setup problems (missing SDK, rejected
    key, crashing check) stop the bench with a clear message.
  - Example: 16 tasks in ~30s; 3 repeats in ~90s. Scores 0.84 and 0.78 on two benches.
    Repeats mostly agree (same behavior, different wording); noise sits in a few
    tasks (`refund-eligible`, and `refund-too-late` through a wording check).
  - Fixed on the way: a bare `Provider` (not `BaseProvider`) didn't get
    `response_format` parsed; a missing SDK now says which extra to install.
- **B2 — Report + gate.** **Done:** unit tests for the gate on synthetic scores (clear
  gain, noise, hidden-task regression, 1×1 case); report snapshot test.
- **B3 — Versions.** Worktree session, commit/tag, locked paths, keep/revert.
  **Done:** integration test on a temporary git repo, including a rejected version that
  stays reachable by its tag.
- **B4 — `/boost-agent` + `nh init`.** **Done:** `/boost-agent` on the example runs 3 versions end to
  end on its own and leaves a branch, tags and a summary.
- **B5 — Polish.** README, cost limits, holdout, `nh init` starter text.

**Later:** per-task setup/teardown for tools with side effects, a plain `run()` agent
contract, cookbooks (`nh init --template ...`), trying several candidates in parallel,
hooks as something `/boost-agent` can edit, running in CI.

**After B5 — showcase on a public benchmark: τ²-bench retail.** The Acme example is the
dev benchmark (cheap, controlled); τ²-bench is the one to show off: the reference
benchmark for tool-using customer-service agents, graded on the final database state,
with pass^k reliability that matches our repeats. Its leaderboard takes custom
submissions.
- Plug our `Agent` into τ²-bench through an adapter (its own user simulator and
  environment run as-is), so `nh bench` can run an external benchmark, not only
  `tasks.jsonl`.
- Fair play: `/boost-agent` edits only our agent; environment, policy, grader and user
  simulator are untouched; report results on held-out tasks.
- Measure ease of use too: commands, files and time from install to a boosted result.
- First, a feasibility check: install (Python 3.12+), read its agent developer guide,
  run its built-in agent on ~10 tasks with cheap models for cost, time and baseline.
- Other candidates considered: AppWorld (state-based, single instruction, but built for
  code-writing agents), BFCL v3 multi-turn (state-based, scripted dialogues).

## Open questions

- **Cost limits:** USD needs per-model prices (the runtime only counts tokens). Options:
  prices in `harness.toml`, a built-in price table, or a token budget instead.
- **Holdout default:** 0.3, or none unless the user asks?
- **Benchmark concurrency:** how many tasks run at once, and handling rate limits.
- **Score weights:** equal weights let a trivial check hide a serious failure: in the
  example, a wrongful refund (judge 0, refund check 0) still scored 0.33 because
  "mentions 30" passed. Options: weights in `harness.toml`, or "required" checks that
  zero the run when they fail. Decide in B2.
- **Report size:** how much of each failing trace Claude Code sees.
- **Tools with side effects:** when to add setup/teardown (B5 or later).
