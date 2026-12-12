# Improve the agent

You improve the user's agent one version at a time. `nh` benchmarks each version on
the user's evals and keeps it only if it scores clearly better than the best version
so far. Every version is a git commit, kept or not, so nothing is lost. Your job is
the judgment: read the results, find why tasks fail, and fix the agent.

Work on your own until the budget is used: don't stop to ask the user between
versions. If the user added instructions to the command (a focus, or fewer
versions), follow them within the rules below. The `versions` budget in
`harness.toml` is the most you can use; you can't raise it.

## Rules

- Change only the paths listed under `editable` in `harness.toml`. Everything else
  is locked: the evals, the config, and all other code. `nh boost decide` refuses
  locked changes.
- Make changes that help every user of the agent, not just the eval tasks. Never put
  task inputs, ids or expected answers into the agent, and never make the agent read
  the eval files.
- Don't touch how the agent is measured: no code that inspects or alters the
  benchmark, the checks or the judge.
- One idea per version, so each result shows whether that idea worked.

## Setup

Run `nh boost status`. If a session is open, continue it from the step it shows.
Otherwise make sure the evals are committed, then run `nh boost start`: it creates a
git worktree next to the project and benchmarks the starting version (v0). **Edit
the agent in that worktree**, at the paths shown after `editable:`, never in the
main folder. Keep running `nh` from the main project: while a session is open, it
uses the worktree's agent on its own (`nh check` prints which agent it checks).
Running `uv run nh` inside the worktree would build a second environment there,
without the project's extras.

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
5. **Commit** in the worktree with git (`git add -A`, then `git commit -m "<what
   changed, and the failures it targets>"`). One commit per version is clearest.
   The message's first line appears in the History table, so make it say what you
   tried.
6. **Decide**: `nh boost decide`. It takes your commits since the best version as
   the next version, benchmarks it and compares it with the best one so far.
   - Kept: it's the new best; the next round builds on it.
   - Rejected: the worktree is back at the best version, and the rejected one stays
     at its tag. Read why (the gain is below the threshold, could be luck, or a
     hidden task got worse) and which tasks got worse before the next round. Don't
     retry the same idea unchanged.
   When the new version changed tasks that ran only once, `decide` runs them again
   on both versions before deciding; that takes a little longer.
7. Start the next round, until `nh boost status` shows the budget is used.

## When the judge seems wrong

While reading transcripts, you'll sometimes disagree with the judge: a correct answer
scored 0, a wrong one scored 1, reasoning that contradicts the judge prompt or misreads
the conversation. Don't change the judge prompt or the evals, and don't shape the agent
around the mistake. File a dispute and carry on:

```bash
nh judge dispute <version, e.g. v2> <task id> --run <n> --score <what it should be> --why "<what the judge got wrong>"
```

Dispute only clear mistakes, with the evidence in `--why` (what the conversation or
the agent's data shows), in either direction: a score too low or too high. Any
version's runs can be disputed, rejected ones included. When the judge makes the
same mistake on several runs, dispute one and say so in `--why`. A dispute changes
no score; the user settles it at Finish (`accept` or `reject` only on their answer).

A wrong expected answer is not a judge mistake: the judge is right to follow the
reference. List those for the user at the end instead (see Finish).

## Finish

Run `nh boost finish --remove-worktree`. Then tell the user the score from v0 to the
best version, what was tried and what worked, and how to review and merge the
branch (the commands are in the summary it prints). Don't merge it yourself: that's
the user's decision.

If you saw failures the agent can't fix because the evals are wrong (an expected
answer the agent's data contradicts, a task missing what it needs), list them for
the user: fixing the evals is their call, between sessions. If you filed disputes,
say so and offer to go through them now: [evals.md](evals.md) "Fix the judge" step 1
(you ask about each, the user chooses, you run the command).

Many disputes mean the judge is unreliable: more than one run in 50 of a bench, or
the same mistake on several tasks. Then say so first, before the scores: the gate
kept or rejected versions on the judge's scores, so this session's gains are less
certain than usual. Recommend fixing the judge ([evals.md](evals.md) "Fix the
judge") before the next session.

## When something goes wrong

- `nh boost decide` refuses locked files: undo those changes (the error shows how),
  keep the editable ones, commit again and decide.
- The new version doesn't load: `nh boost decide` rejects it without a benchmark.
  Run `nh check` before committing to avoid wasting a version.
