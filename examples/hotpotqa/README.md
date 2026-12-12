# Example: wiki question answering (HotpotQA)

An agent answers questions that need two Wikipedia pages, using a search tool over a
small wiki. The questions come from [HotpotQA](https://hotpotqa.github.io) (Yang et
al., 2018, CC BY-SA 4.0); the agent, the judge and the checks are ours.

| Path | What | Editable by `/boost-agent` |
|---|---|---|
| `qa_agent/` | the agent: `agent.py`, `tools.py` | yes |
| `wiki.py`, `wiki.jsonl` | 2,986 pages: each question's two sources plus pages picked to mislead | no |
| `evals/tasks.jsonl` | 200 questions with the reference answer and source pages | no |
| `evals/holdout.jsonl` | 100 hidden questions: scored, never shown to the coding agent | no |
| `evals/judge_prompt.md` | the judge: correct, committed and grounded in what the agent read | no |
| `evals/checks.py` | `read_sources`: share of the two source pages the agent saw | no |
| `prepare.py` | rebuilds the data from HotpotQA (already done, output committed) | no |

A run's score is the mean of the judge's score and `read_sources`.

## Results

![HotpotQA agent: 0.74 → 0.95, improved automatically](progress.svg)

`/boost-agent` tried 20 versions (gpt-6-luna, one run per question). Each dot is
one version; the filled ones on the line were kept, the rings were rejected. A
rejected version can score above the line on its single run: it's kept only if the
gain survives reruns. The threshold was lowered from 0.03 to 0.01 at iteration 11,
once single ideas gained +0.01 to +0.02.

| Kept version | Visible | Hidden |
|---|---|---|
| Starting version: word-overlap search returning 3 bare titles, exact-title `read_page`, a one-line prompt, 6 turns | 0.74 | 0.76 |
| Search ranks rare words higher, ignores punctuation, returns 5 results with snippets | 0.85 | 0.84 |
| A prompt for multi-hop and comparison questions (answer only from the pages read, one committed answer), 12 turns | 0.90 | 0.90 |
| `read_page` ends with previews of the pages its text mentions, like links | 0.93 | 0.92 |
| Search returns 8 results instead of 5 (+0.009, just under the threshold but confirmed not luck; kept by hand) | 0.95 | 0.93 |

Hidden scores rose with visible ones, so the gains aren't fitted to the visible
questions. `git diff 667726b -- qa_agent/` shows everything the sessions changed. Several
remaining failures are the data's: reference answers the pages contradict, and
questions too vague to answer.

Try it from this folder: `uv run nh check`, `uv run nh bench`, then `/boost-agent`.
