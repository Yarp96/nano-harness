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

![HotpotQA agent: 0.74 → 0.93, improved automatically](progress.svg)

One `/boost-agent` session tried 15 versions (gpt-6-luna, one run per question,
threshold 0.01). Each dot is one version; the filled ones on the line were kept,
the rings were rejected. A rejected version can score above the line on its single
run: it's kept only if the gain is at least the threshold and survives reruns.

| Kept version | Visible | Hidden |
|---|---|---|
| Starting version: word-overlap search returning 3 bare titles, exact-title `read_page`, a one-line prompt, 6 turns | 0.74 | 0.74 |
| Search weighs rare words and title matches more, ignores punctuation, returns 5 results with snippets | 0.87 | 0.86 |
| A prompt for multi-hop questions (find what the question describes, read both pages, one committed answer), 10 turns | 0.90 | 0.88 |
| `read_page` ends with previews of the pages its text mentions, like links | 0.93 | 0.92 |

Hidden scores rose with visible ones, so the gains aren't fitted to the visible
questions. The next 12 versions (checking every link of the reasoning, more search
results, longer link previews, more reasoning effort, an answer at the turn limit)
all landed within ±0.012 of 0.93, inside the noise of one run per question, so none
was kept; their hidden questions never ran, which cut a rejected version's cost to
about half of a kept one's. Several remaining failures are the data's: reference
answers the pages contradict, and questions too vague to answer.
`git diff 533e2f4 -- qa_agent/` shows everything the session changed.

Try it from this folder: `uv run nh check`, `uv run nh bench`, then `/boost-agent`.
