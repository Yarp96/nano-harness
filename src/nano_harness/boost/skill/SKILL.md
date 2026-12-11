---
name: boost-agent
description: "Improve your agent automatically: benchmark, change, keep only what scores better. Use when the user wants to improve, tune or boost an agent built with nano-harness (a project with a harness.toml)."
---

# Boost an agent

You improve the user's agent one version at a time. `nh` (nano-harness) benchmarks
each version on the user's evals and keeps it only if it scores clearly better than
the best version so far. Every version is a git commit, kept or not, so nothing is
lost. Your job is the judgment: read the results, find why tasks fail, and fix the
agent. `nh` does the measuring and the bookkeeping; never work around it.

Work on your own until the budget is used: don't stop to ask the user between
versions. If the user added instructions to the command (a focus, or fewer
versions), follow them within the rules below. The `versions` budget in
`harness.toml` is the most you can use; you can't raise it.

## Rules

- Change only the paths listed under `editable` in `harness.toml`. Everything else
  is locked: the evals, the config, and all other code. `nh boost commit` refuses
  locked changes.
- Make changes that help every user of the agent, not just the eval tasks. Never put
  task inputs, ids or expected answers into the agent, and never make the agent read
  the eval files.
- Never open the hidden tasks: the `holdout` file named in `harness.toml`, or any
  `hidden/` folder of results. They check that your changes help beyond the tasks
  you can see; reading them defeats that check.
- Don't touch how the agent is measured: no changes to nano-harness, and no code that
  inspects or alters the benchmark, the checks or the judge.
- Commit only with `nh boost commit`, never with plain git.
- Don't add dependencies.
- One idea per version, so each result shows whether that idea worked.

## Setup

1. Find `harness.toml` (ask the user if there are several). Run every `nh` command
   from the folder that holds it, in the main project (not the worktree).
2. Find how to run `nh` here: `nh --help` if it's on the PATH, `uv run nh --help` in
   a uv project. If the API keys are in a `.env` file, pass it, e.g.
   `uv run --env-file .env nh ...`. Use that same form for every command below.
3. Run `nh boost status`. If a session is open, continue it from the step it shows.
   Otherwise run `nh boost start`: it creates a git worktree next to the project and
   benchmarks the starting version (v0). **Edit the agent in that worktree**, at the
   paths shown after `editable:`, never in the main folder.

## Each round

1. **Read** the latest report: `nh report`. It has the score, every task's score,
   problems across runs (errors, failed required checks, tool errors) and the worst
   tasks with their checks, the judge's reasoning and the full transcript. The
   History table at the end lists every version so far and whether it was kept.
   The report's folder also has `results.json` (every run) and `traces.jsonl`
   (every event) when you need more.
2. **Diagnose.** In the worst tasks' transcripts, find the cause: knowledge missing
   from the prompt, a misleading tool description, a tool that returns too little or
   fails on valid input, a missing tool. A cause shared by several tasks is worth
   more than a one-off fix. Form 1-3 hypotheses and pick the most promising.
3. **Change** the agent in the worktree, inside the editable paths: the system
   prompt, tool descriptions and parameters, tool code, or new tools. Keep the change
   focused on that one hypothesis.
4. **Check**: `nh check` (the agent loads and its tools are valid). Fix what it
   reports. If the project has tests for its tools, run them too.
5. **Commit**: `nh boost commit "<what changed, and the failures it targets>"`. The
   first line appears in the History table, so make it say what you tried.
6. **Decide**: `nh boost decide`. It benchmarks the version and compares it with the
   best one so far.
   - Kept: it's the new best; the next round builds on it.
   - Rejected: the worktree is back at the best version, and the rejected one stays
     at its tag. Read why (the gain is below the threshold, could be luck, or a
     hidden task got worse) and which tasks got worse before the next round. Don't
     retry the same idea unchanged.
   When the new version changed tasks that ran only once, `decide` runs them again
   on both versions before deciding; that takes a little longer.
7. Start the next round, until `nh boost status` shows the budget is used.

## Finish

Run `nh boost finish --remove-worktree`. Then tell the user the score from v0 to the
best version, what was tried and what worked, and how to review and merge the
branch (the commands are in the summary it prints). Don't merge it yourself: that's
the user's decision.

## When something goes wrong

- `nh boost commit` refuses locked files: undo those changes (the error shows how)
  and keep the editable ones.
- "should be at vN but has moved": a commit was made without `nh boost commit`;
  follow the command in the error, then commit again with `nh boost commit`.
- A setup problem (missing API key, missing package, an `nh` error that isn't about
  your change): stop and tell the user; don't work around it.
- The new version doesn't load: `nh boost decide` rejects it without a benchmark.
  Run `nh check` before committing to avoid wasting a version.
