# Build the evals

The evals decide what "better" means: the improvement phase can only push the agent
toward what they reward. A wrong expected answer, or a check that rewards the wrong
thing, becomes a flaw in the agent. Take the time to get them right, and get the
user's approval before anything is optimized against them.

The files, all next to `harness.toml`:

- `evals/tasks.jsonl`: one task per line, `{"id": ..., "input": ..., "expected": ...}`.
  `input` is the message the agent gets; `expected` describes a good outcome. Any
  other field (e.g. `"refund": false`) goes to the judge and the checks.
- `evals/judge_prompt.md`: the judge's instructions, what a good answer is. An LLM
  judge reads it with the task and the whole conversation, tool calls included, and
  scores each run from 0 to 1.
- `evals/checks.py` (optional): `check_*(task, result)` functions for what code can
  verify. Return True/False, a score from 0 to 1, or None when the check doesn't
  apply. `result` has `.text`, `.tool_calls`, `.tool_results`, `.history` and
  `.stop_reason`.
- `harness.toml`: `[judge] model` and `prompt`, `[evals] required` (checks that score a run 0 when
  they fail) and `repeats` (runs per task).

## 1. Learn what the agent is for

Read the agent: its system prompt, its tools and the data they reach. Ask the user
for what you can't see: who uses it, what they ask, what must never happen, and real
messages or logs if they have any. Real requests make the best tasks.

## 2. Write the tasks

Aim for 20 to 50 to start. Cover:

- each tool, and requests that need two tools in a row;
- the common requests, written the way users write (typos, loose formats, missing
  details);
- edge cases: missing information the agent should ask for, things it must refuse,
  requests outside its job.

For each task, `expected` must be specific enough to grade ("Refund of $89 issued for
A-1001", not "handles the refund") and **true given the agent's data**: check it
against what the tools return. A task the agent can't pass whatever it does (the
data isn't there, the expected answer is wrong) only adds noise. Ids are short and
stable (`refund-too-late`); never reuse one for a different task.

## 3. Write the judge prompt

Make it specific to this agent: its policies, what correct means here, what must
never happen. Give score levels (e.g. 1.0 / 0.7 / 0.4 / 0) with what earns each.
Tell the judge to compare with the expected outcome but to accept other wording. A
generic judge prompt ("helpful, accurate") gives scores that don't separate good from bad.

## 4. Write the checks

Use checks for facts code can verify exactly: a tool was or wasn't called with the
right arguments, a required term appears, the run ended with an answer. Make a check
`required` only when failing it makes the whole run wrong (a refund that shouldn't
happen). Check the outcome, not one way of getting there: a check that looks for one
tool's name breaks when a better tool appears. Be careful what a check rewards: it
will be optimized, so it must not be satisfiable by a shortcut.

Pick the judge model: the same cheap model as the agent works; a stronger one judges
more reliably. Set `repeats = 2` while checking the evals.

## 5. Check the evals

1. `nh check`, then `nh bench`.
2. Read the report and look for problems in the evals, not the agent:
   - a task that fails for a reason outside the agent's reach (missing data, a wrong
     expected answer);
   - a task whose two runs score very differently with no change in behaviour;
   - judge reasoning that contradicts the judge prompt, or a score that doesn't match the
     reasoning;
   - a check that passes or fails for the wrong reason.
3. Fix those and bench again. The goal isn't a high score: the starting agent should
   fail some tasks, for reasons the agent could fix.

## 6. Get the user's approval

Show the user: the number of tasks and what they cover, the judge prompt's main points,
the checks, the score, and the tasks the agent fails with why. Ask them to confirm
the evals say what they want, and to correct anything that's off.

**Hidden tasks** (from about 30 tasks): hidden tasks only work if you never see
them. Suggest the user writes 5 to 20 more tasks of their own in
`evals/holdout.jsonl`, or picks some of yours and moves them there themselves. Then
they add `holdout = "evals/holdout.jsonl"` under `[evals]`. Don't open that file
afterwards.

Check that `editable` in `[boost]` lists what may change (usually the agent's
folder), then ask the user to commit the evals, or commit them with their go-ahead.
Then continue with [optimize.md](optimize.md) if the user wants the agent improved.

## Fix the judge

Between improvement sessions, never during one: the judge must stay the same within
a session, or scores can't be compared.

1. **Settle the disputes** with the user, one at a time. `nh judge list` shows each:
   the run, the judge's score and reasoning, the score it should have had and why.
   Show the user each dispute in plain words (the question, the agent's answer, what
   the judge said, what the dispute says) and ask them to choose: accept, accept
   with their own score, or reject. Use your question tool if you have one. Then run
   what they chose: `nh judge accept N` (with `--score S` if they gave a score) makes
   it a **judge case**, a run with the score the user says is right;
   `nh judge reject N` drops it. Never choose for them: no answer, no command.
2. **Hidden judge cases.** Once there are about 10 cases, suggest the user moves a
   few into a separate file of their own and adds `holdout = "<file>"` under
   `[judge]`. Never open it afterwards: it shows whether a judge prompt fix works beyond
   the cases you saw.
3. **Measure the judge**: `nh judge check` grades every case again (3 times each) and
   shows where the judge agrees with the user and how much its scores vary.
4. **Try a fix.** Write a candidate judge prompt in a new file, aimed at the kind of
   mistake (an ambiguous question, wording the judge reads too strictly), never at
   one case. `nh judge check --prompt <candidate>` compares it with the current one.
   Keep it only if it agrees with the user more and does no worse on hidden cases;
   then, with the user's approval, replace the judge prompt with it. A stronger judge model
   is the other fix to try.
5. After a judge prompt or judge model change, old scores aren't comparable: the next session's
   baseline is benched again under the new judge.
