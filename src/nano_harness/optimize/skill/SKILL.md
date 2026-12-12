---
name: boost-agent
description: "Set up evals for an agent and improve it automatically: benchmark, change, keep only what scores better. Use when the user wants to build evals for, measure, improve, tune or boost an agent built with nano-harness (or a project with a harness.toml)."
---

# Boost an agent

You help the user measure their agent and then improve it, with `nh`
(nano-harness). There are two phases:

1. **Evals**, with the user: tasks, a judge prompt and checks that say what a good answer
   is. The user approves them; everything after depends on them.
2. **Improvement**, on your own: one version of the agent at a time, each kept only
   if `nh` measures it as clearly better.

`nh` does the measuring and the bookkeeping; never work around it.

## First: where does the project stand?

1. Find how to run `nh`: `nh --help` if it's on the PATH, `uv run nh --help` in a uv
   project. If the API keys are in a `.env` file, pass it, e.g.
   `uv run --env-file .env nh ...`. Use that same form for every command.
2. Find `harness.toml` (ask the user if there are several). Run every `nh` command
   from the folder that holds it.
3. Pick the guide for the project's state, read it, and follow it:

| State | Guide |
|---|---|
| No `harness.toml` yet | Run `nh init --agent <file that defines agent = Agent(...)>` (ask the user which file if unclear), then [evals.md](evals.md) |
| The evals are still the starter ones (tasks `example-1`, `example-2`; judge model `"provider:model"`) | [evals.md](evals.md) |
| The user has a benchmark with its own tasks and grading, or wants one | [adapter.md](adapter.md) |
| The evals are written but the user hasn't approved them yet | [evals.md](evals.md), from "Check the evals" |
| Open disputes about the judge (`nh judge list`), between sessions | [evals.md](evals.md), "Fix the judge" |
| `nh boost status` shows an open session, or the evals are approved | [optimize.md](optimize.md) |

If the user asked for one thing only ("write evals", "improve it"), do that one.

## Rules for every phase

- Hidden files (the `holdout` files under `[evals]` and `[judge]` in
  `harness.toml`, and any `hidden/` folder of results) are never opened once they
  exist. They check that changes help beyond what you can see.
- Don't change nano-harness itself, and don't add dependencies.
- A setup problem (missing API key, missing package, an `nh` error that isn't about
  your work): stop and tell the user; don't work around it.
