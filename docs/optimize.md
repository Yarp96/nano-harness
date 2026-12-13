# Improve an agent: `/boost-agent`

`/boost-agent` is a skill for your coding agent (e.g. Claude Code). It benchmarks your
agent, reads why tasks fail, changes the prompt, tool descriptions or tool code, and
keeps a change only when the score is measurably better. `nh` does the measuring and
the bookkeeping, so the rules hold even when the coding agent gets things wrong.

The skill looks at where the project stands first. With no evals yet, it builds them
with you (tasks, judge prompt, checks, or an adapter for an existing benchmark), benches
them to catch mistakes, and waits for your approval. Then it improves the agent on
its own. Its guides are in the installed skill folder: `SKILL.md` picks the step,
`evals.md`, `adapter.md` and `optimize.md` describe each one.

## Start

```bash
uv run nh init --agent my_agent/agent.py   # harness.toml, evals/ starter, /boost-agent
```

1. Write the evals in `evals/` ([evals.md](evals.md)), or let `/boost-agent` draft
   them with you, and check `harness.toml`: the judge model and which paths may change
   (`editable`).
2. `uv run nh check`, then `uv run nh bench` to see the starting score and its
   `report.md`.
3. Commit, then run **`/boost-agent`** in your coding agent.

It works on its own until the budget is used: a branch `boost/<session>` in a git
worktree next to your project, each change a commit tagged `boost/<session>/vN`,
each version benchmarked and kept only if it beats the best so far. When it's done,
review `git diff boost/<session>/v0 boost/<session>` and merge it, or don't.

[`examples/support/`](../examples/support) is a support agent with planted weak spots to
try it on: `/boost-agent` took it from 0.56 to 0.87 in 3 versions.
[`examples/hotpotqa/`](../examples/hotpotqa) answers HotpotQA questions over a small
wiki, graded by our own judge and checks: one session of 15 versions took it from
0.74 to 0.93, and its 100 hidden questions from 0.74 to 0.92.

## How a version is kept

`nh boost decide` compares the new version with the best one, task by task. It's
kept when all three hold:

1. **Gain**: the mean score change on the visible tasks reaches `threshold`.
2. **Not luck**: re-drawing each task's runs, the gain stays above 0 (95% of the
   time). When changed tasks ran only once, or the gain reaches the threshold but
   could be luck, the changed tasks first run `confirm_runs` more times on both
   versions. A gain of at least `clear_win` is kept even if luck isn't ruled
   out.
3. **Hidden tasks** don't get worse: a dip within `hidden_margin` is noise and
   passes, but not if it leaves the hidden score that far below v0's, so dips can't
   add up. They run only for a version that passes 1 and 2 (into `vN/holdout/`), so
   a version rejected on the visible tasks doesn't pay for them.

The best version is compared with its runs so far: its own bench plus every rerun
of its tasks by an earlier `decide`. A single run that won the gate is likely a bit
lucky; the reruns keep the bar at its real level.

A version's score in the History table is its score on the visible tasks, the same
for every version whether its hidden tasks ran or not. The table also shows the
agent's tokens per run, so you see when a version scores better by making the agent
costlier to use; the gate doesn't weigh it.

## What can't change

Only the `editable` paths may change. `nh boost decide` checks every file changed since
the best version, across all commits, and refuses locked ones: the evals, the judge prompt,
the checks, the hidden tasks and `harness.toml` itself. The coding agent commits with
plain git in the worktree; `decide` turns those commits into the next version.

## `harness.toml` `[boost]`

| Setting | Default | |
|---|---|---|
| `[boost]` `editable` | | the paths `/boost-agent` may change; everything else is locked |
| `[boost]` `versions` | 3 | changes a session may try |
| `[boost]` `token_budget` | none | tokens a session may use (agent + judge) |
| `[boost]` `patience` | none | stop after this many rejections in a row |
| `[boost]` `threshold` | 0.05 | score gain needed to keep a version |
| `[boost]` `clear_win` | 0.10 | a gain this big is kept even if luck isn't ruled out |
| `[boost]` `hidden_margin` | 0.01 | a hidden-task dip this small is noise, not a reason to reject |
| `[boost]` `confirm_runs` | 2 | extra runs of changed tasks when luck is unclear |

## Commands

| Command | Does |
|---|---|
| `nh init [--agent path]` | starter `harness.toml` and `evals/`; installs or updates `/boost-agent` |
| `nh boost start` / `status` / `decide` / `finish` | a session, step by step (what `/boost-agent` runs) |
