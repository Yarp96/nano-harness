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
| Scoring (2026-12-11) | Equal mean of judge and checks; `required` checks score the run 0 when they fail. No weights. |
| Other benchmarks (2026-12-11) | Running and scoring tasks becomes a swappable **adapter** (a template users or Claude Code adapt); the gate, report and versions stay fixed in `nh`. Drawn when the τ²-bench adapter is built, not before. See "After B5". |
| Name | Keep **nano-harness**; the skill is **`/boost-agent`** (says what it acts on). The `nh boost …` commands and `boost/<session>` branches keep the short word. |
| On hold | Hooks (may return later as something `/boost-agent` can edit), `run()` function contract. |

## How it works — the user's view

```bash
uv add nano-harness                 # the library and the `nh` command, in the project's
                                    # environment (nh imports the agent and its packages)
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
agent = "my_agent/agent.py"           # file defining `agent = Agent(...)` (or "...py:name")

[evals]
tasks  = "evals/tasks.jsonl"
rubric = "evals/rubric.md"
checks = "evals/checks.py"            # optional
required = ["refund_decision"]        # checks that score the run 0 when they fail (optional)
holdout = "evals/holdout.jsonl"       # hidden tasks, never shown to /boost-agent (optional)
timeout = 300                         # seconds one run may take

[judge]
model = "anthropic:claude-sonnet-5-5" # user's choice

[boost]
versions  = 5                         # how many changes to try (min 1)
repeats   = 1                         # runs per task (min 1)
concurrency = 4                       # runs at the same time
threshold = 0.05                      # score gain needed to keep a version
clear_win = 0.10                      # a gain this big is kept even if luck isn't ruled out
confirm_runs = 2                      # extra runs of changed tasks when luck is unclear
patience  = 3                         # stop after N rejections in a row (optional)
token_budget = 2_000_000              # tokens a session may use, agent + judge (optional)
editable  = ["my_agent/"]             # everything else is locked
allow_dependencies = false            # may /boost-agent add packages?
copy = ["data/"]                      # untracked files the worktree needs (not built yet)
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
- **Hidden tasks — `evals/holdout.jsonl`** (optional, same format): they count in the
  score but `nh` never shows them, and the skill says not to open them. The user picks
  them; worth it from about 30 tasks (`nh` warns below 5 hidden tasks).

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

**Scores:** each run's score = mean of the rubric score and the checks, or 0 when a
`required` check fails → each task's score = mean over its repeats → the version's
score = mean over tasks.

## Versions: branch, worktree, tags

- `nh boost start` creates branch `boost/<session>` from `HEAD`, checked out in a
  worktree **next to** the project (`../my-project.boost-<session>/`), so tools like
  pytest don't scan it twice and the user can keep working in the main folder.
- Benches run inside the `nh` process (the project's environment and API keys) on the
  worktree's copy of the agent, so the worktree needs no environment of its own.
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
2. **Luck:** would the changed tasks change the same way if they ran again? The 95%
   bootstrap interval of the gain, redrawing each task's runs (the tasks stay the
   same), must be above 0. A gain ≥ `clear_win` passes anyway: luck may be involved,
   but it's a candidate worth keeping. When a changed task ran once on a side, luck
   can't be measured: `nh boost decide` first runs the changed tasks `confirm_runs`
   more times on both versions (the best one checked out on the side); `nh compare`
   skips the rule and says so.
3. **Hidden tasks:** the gain is measured on all tasks, and the hidden ones must not get
   worse — this catches changes that only fit the tasks `/boost-agent` can see. (Luck
   is about runs; whether a gain carries over to other tasks is this rule's job.)
4. **Constraints (optional):** e.g. cost or latency must not rise more than X%.

Output: `keep` or `reject`, plus the numbers behind it, as text and JSON.

## The report (what Claude Code reads)

`.nh/runs/<session>/vN/report.md`, kept compact on purpose:
- overall score, gain vs the best version, cost, tokens, latency
- the worst visible tasks: expected outcome, checks, judge reasoning, and the worst
  run's transcript (input, tool calls, full tool results, final answer)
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
5. Commit in the worktree with plain git; the message says the hypothesis.
6. `nh boost decide` — rejects edits to locked paths, tags the version, benchmarks,
   runs the gate, keeps or reverts.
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
| `nh boost decide` | locked-path check, tag, bench + compare + keep or revert |
| `nh boost finish` | summary; optionally remove the worktree |

## Code layout (this repo)

```
src/nano_harness/          # runtime library — unchanged
  evals/                   # measure an agent
    config.py              # harness.toml
    tasks.py               # load tasks and checks
    adapter.py             # external benchmarks
    runner.py              # run tasks × repeats, capture traces and usage
    judge.py               # rubric judge + checks → scores
    gate.py                # paired comparison, bootstrap
    report.py              # report.md
    check.py               # `nh check`
  optimize/                # improve it
    versions.py            # start, decide, finish: worktree, tags, locked paths
    session.py             # session.json, budget, history table
    git.py                 # git commands
    starter.py             # `nh init`
    skill/SKILL.md         # copied into the user's project by `nh init`
  cli.py                   # `nh` entry point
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
- **B2 — Report + gate.** ✅ (2026-12-11) `nh bench` also writes `report.md`;
  `nh compare A B` is the gate (exit code 0 keep, 1 reject; `--json`).
  - Scoring: `[evals] required = [...]` lists checks that score a run 0 when they fail
    (chosen over weights). The example requires `refund_decision`.
  - Gate: gain ≥ `[boost] threshold`; the 95% bootstrap interval of the gain above 0
    (resamples tasks, then each task's runs; skipped for 1 task × 1 run); hidden tasks
    not worse. Tasks marked `"split": "holdout"` are hidden from the report (replaced
    in B5 by a holdout file).
  - Report: score, tokens, time; every visible task's score; stop reasons, agent
    errors, required-check failures and tool errors across runs; the 5 worst tasks
    with expected outcome, checks, judge reasoning and the worst run's full
    transcript. Example: 116 lines, 5 KB.
  - Traces hold everything: `run_start` (input, system prompt) and the reply's text
    and reasoning on `llm_end` were added; tool calls and results were already full.
    Only the terminal tree (`PrettyTracer`) shortens lines.
  - Example: two benches of the unchanged agent scored 0.56 and 0.53; the gate
    rejected the second (interval [-0.08, +0.00]).
  - Moved on: `nh report` to B3 (it needs versions), cost and latency limits in the
    gate to B5 (with cost limits); `nh bench`'s terminal output still lists hidden
    tasks (B5, with holdout).
- **B3 — Versions.** ✅ (2026-12-11) `nano_harness/boost/versions.py`; `nh boost
  start / commit / decide / finish` and `nh report [vN]`.
  - Session state in `.nh/runs/<session>/session.json`; one open session at a time;
    the commands work from the main folder or the worktree. The harness may sit in a
    subfolder of the repository (the example does).
  - `commit` refuses: changes outside `editable` (evals, config, other code such as
    the library), an undecided version, an empty message, a spent `versions` budget.
    Files aren't locked on disk; the check decides what can become a version.
    Commits made with plain git are refused too: `commit` and `decide` need the
    worktree exactly at the expected version, and `finish` checks the branch tip.
  - Open: the agent runs in the same process as the checks and judge, so a version
    could tamper with scoring in memory or read hidden tasks. Moved to later (run
    the agent in a separate process, or sandbox it); see the 2026-12-11 decision.
  - `decide` rejects a version whose agent doesn't load without benching it, and
    refuses uncommitted changes. Every version's report ends with the gate's verdict
    and the history table; `finish` writes `summary.md` (history, diff stat from v0
    to the best, review/merge commands).
  - Safety: `start` needs `harness.toml` committed and `editable` not covering the
    evals or config, and undoes branch, tag and worktree if the baseline bench fails;
    `finish --remove-worktree` refuses if it would lose uncommitted work.
  - `load_agent` puts the project folder first in `sys.path` and imports the agent's
    package fresh, so one process can bench the main folder and a worktree.
  - Example, run by hand on this repo: v0 0.55 → v1 0.75 kept (today's date and the
    refund policy in the prompt); v2 0.71 rejected (one-sentence answers), still at
    its tag; edits to the rubric and to nano-harness's own gate refused.
  - Not built: `copy` (untracked files for the worktree; not needed for API keys since
    benches run in-process), `patience`. Known limit: a src-layout project installed
    in editable mode may import the main folder's code instead of the worktree's.
- **B4 — `/boost-agent` + `nh init`.** ✅ (2026-12-11)
  - The skill: `nano_harness/optimize/skill/SKILL.md` (ships in the wheel). Agent-neutral:
    only shell commands and files, so any coding agent that reads skills can run it.
    Rules (editable paths only, no eval-specific code, no tampering, commit only
    through `nh`, no dependencies, one idea per version), setup, the round loop,
    finish, and what to do when something fails.
  - `nh init [folder] [--agent path]`: starter `harness.toml` and `evals/`, never
    overwriting the user's files; `.nh/` ignored (unless git already ignores it); the
    skill installed or updated at the repository top (`.claude/skills/boost-agent/`).
  - `nh check`: the agent loads, its model resolves, its tools are valid (names,
    descriptions, schemas). Checks the open session's worktree copy.
  - `nh boost status`: the session, worktree, editable paths, budget used, history,
    and the next step, so an agent can resume a session.
  - Done check, run in this repo with Claude Code following the installed skill (no
    stops between versions): v0 0.56 → v1 0.76 rejected (FAQ search fixed, but
    without the date the agent stopped refunding eligible orders) → v2 0.87 kept (the
    same fix plus today's date) → v3 1.00 rejected (loose order ids). Left the branch,
    tags v0–v3 and summary.md.
  - Found, and fixed: the gate couldn't keep a clean fix of few tasks. v3 fixed 3 of
    16 tasks and made none worse, but the noise rule resampled tasks: about 4% of
    resamples left out all 3, so the interval's lower bound was 0. Now the luck rule
    redraws runs only, `decide` re-runs changed tasks when there's one run, and a
    gain ≥ `clear_win` (0.10) is kept anyway (your "upper range"). On the real
    results, v2 → v3 is now kept.
  - Isolation (decided 2026-12-11): the optimizer may read the visible tasks; that's
    how it diagnoses, and the skill forbids hard-coding them. Overfitting is caught
    by holdout, which only needs the hidden tasks to stay unseen: `nh` never shows
    them and the skill says not to open them (a rule, not a lock). Running the agent
    in a separate process or a sandbox moves to later.
- **B5 — Polish.** ✅ (2026-12-11)
  - Cost in tokens (decided): each version records the tokens of its benches (agent +
    judge, confirmation runs included), shown in the history, `nh boost status` and
    the summary. `[boost] token_budget` stops the session, checked between versions.
  - `[boost] patience`: stop after N rejections in a row.
  - `[evals] timeout` (300 s): a run that hangs fails with its partial transcript
    instead of blocking the bench.
  - Holdout (decided: none by default; the user picks the tasks): `[evals] holdout =
    "evals/holdout.jsonl"`. Hidden tasks count in the score; `nh` prints "(hidden
    task)" with no id or error, `results.json` keeps only their scores, their details
    and traces go to a `hidden/` folder, the report shows their total, the skill
    says not to open them, and `nh` warns below 5. Replaces `"split": "holdout"`.
  - README: what nano-harness is now, how to boost an agent, evals, how a version is
    kept, every `harness.toml` setting, the `nh` commands.
  - `nh init`'s starter suggests a holdout from about 30 tasks.
  - Fixed the tracing test that left a closed tracer; the live tests pass (69, 3
    skipped by design) after all the changes since the trace update.

**Later:** per-task setup/teardown for tools with side effects, a plain `run()` agent
contract, cookbooks (`nh init --template ...`), trying several candidates in parallel,
hooks as something `/boost-agent` can edit, running in CI, agent isolation (run the
benchmarked agent in its own process or a sandbox, so its code can't touch scoring).

**After B5 — showcase on a public benchmark: τ²-bench retail.** The Acme example is the
dev benchmark (cheap, controlled); τ²-bench is the one to show off: the reference
benchmark for tool-using customer-service agents, graded on the final database state,
with pass^k reliability that matches our repeats. Its leaderboard takes custom
submissions.
- Plug our `Agent` into τ²-bench through an adapter (its own user simulator and
  environment run as-is), so `nh bench` can run an external benchmark, not only
  `tasks.jsonl`.
- **The adapter boundary (decided 2026-12-11):**
  ```
  swappable: the adapter                fixed: inside nh
  tasks → run the agent → score  ──►  results.json  ──►  gate · report · versions
  ```
  - Adapter: runs and scores each task and writes the standard `results.json` (per run:
    score 0–1, transcript, free-form `details`). Today's tasks.jsonl + rubric + checks
    becomes the default adapter; τ²-bench is the second. Offered as a template that
    users or Claude Code adapt, since each benchmark really differs.
  - Gate: stays fixed, tested code; it's the referee. Per-project copies would mean
    "kept" differs between projects, fixes wouldn't reach them, and it's more to read
    before a first boost. Benchmark differences are settings: threshold, and the
    metric (mean, or τ²-bench's pass^k).
  - Report: same general sections everywhere; each adapter's `details` (e.g. the
    database diff, missing actions) shown per run. Claude Code can still read
    `results.json` and `traces.jsonl` directly.
  - Why not now: with one benchmark the boundary would be a guess; B3 and B4 only
    call "bench" and "compare", so they don't depend on it.
- Fair play: `/boost-agent` edits only our agent; environment, policy, grader and user
  simulator are untouched; report results on held-out tasks.
- Measure ease of use too: commands, files and time from install to a boosted result.
- First, a feasibility check: install (Python 3.12+), read its agent developer guide,
  run its built-in agent on ~10 tasks with cheap models for cost, time and baseline.
- Other candidates considered: AppWorld (state-based, single instruction, but built for
  code-writing agents), BFCL v3 multi-turn (state-based, scripted dialogues).
- **Progress (2026-12-11):**
  - The repo is now "τ-bench 2.0" (`../tau2-bench`, own uv environment, LiteLLM).
    Retail has an official split: 74 train, 40 test tasks.
  - τ-bench's built-in agent can't use luna (LiteLLM's chat route: no temperature 0,
    no tools with reasoning). Ours goes through nano-harness's Responses adapter.
  - `examples/tau2/`: `retail_agent/` (editable: instructions around the policy, tool
    descriptions, settings), `tau_adapter.py` (a τ-bench agent backed by nano-harness),
    `tau_bench.py` (the `nh` adapter: the 74 train tasks, reward breakdown and missed
    reference actions as details), `harness.toml`.
  - Adapters built as decided: `[evals] adapter = "file.py"` with `tasks()`,
    `async run(agent, task) -> Run` and optional `holdout()`; a run may be ungradable
    (`score=None`). Feasibility: 10 tasks 0.70, ~53k agent tokens per task.
  - Luna as the simulated customer sometimes quits in its first message; those runs
    aren't graded instead of counting against the agent.
  - Protocol: boost on train (1 run per task, luna as agent, customer and judge, about
    $0.60 a bench), then measure v0 and the best version on the 40 test tasks.

## Open questions

- **Cost in dollars:** a display on top of the token counts would need per-model
  prices (in `harness.toml`, or a built-in table).
- **Benchmark concurrency:** how many tasks run at once, and handling rate limits.
- **Tools with side effects:** when to add setup/teardown (B5 or later).
