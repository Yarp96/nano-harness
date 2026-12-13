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

![HotpotQA agent: 0.72 → 0.94, improved automatically](progress.svg)

One `/boost-agent` session tried 15 versions (gpt-6-luna, two runs per question,
threshold 0.005). Each dot is one version; the filled ones on the line were kept,
the rings were rejected. A rejected version can score above the line: it's kept only
if the gain reaches the threshold and survives reruns.

| Kept version | Visible | Hidden |
|---|---|---|
| Starting version: word-overlap search returning 3 bare titles, exact-title `read_page`, a one-line prompt, 6 turns | 0.72 | 0.76 |
| Search weighs rare words and title matches more, ignores punctuation, returns 5 results with snippets | 0.87 | 0.88 |
| A prompt for multi-hop questions (find what the question describes, read both pages, one committed answer), 10 turns | 0.89 | 0.88 |
| `read_page` ends with previews of the pages its text mentions, like links | 0.92 | 0.91 |
| Those previews show up to 700 characters (most pages whole) instead of 200 | 0.93 | 0.91 |
| Read the page of each thing the question names; at the turn limit, one more turn without tools to answer | 0.94 | 0.91 |

Hidden scores rose with visible ones, so the gains aren't fitted to the visible
questions. Versions 7 to 9 each gained about +0.006 but were rejected because luck
couldn't be ruled out: with two runs per question the gate didn't rerun anything.
From version 10 it reruns the changed tasks when a gain reaches the threshold but
could be luck, and version 10 (version 8's change, submitted again) was kept.
Rejected versions never ran the 100 hidden questions, a third of each bench. Several remaining failures are the data's: reference answers the pages
contradict, and questions too vague to answer.
`git diff 2072422 -- qa_agent/` shows everything the session changed.

Try it from this folder: `uv run nh check`, `uv run nh bench`, then `/boost-agent`.
