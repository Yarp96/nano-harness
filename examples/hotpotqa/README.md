# Example: wiki question answering (HotpotQA)

An agent answers questions that need two Wikipedia pages, using a search tool over a
small wiki. The questions come from [HotpotQA](https://hotpotqa.github.io) (Yang et
al., 2018, CC BY-SA 4.0); the agent, the judge and the checks are ours.

| Path | What | Editable by `/boost-agent` |
|---|---|---|
| `qa_agent/` | the agent: `agent.py`, `tools.py` | yes |
| `wiki.py`, `wiki.jsonl` | 700 pages: each question's two sources plus pages picked to mislead | no |
| `evals/tasks.jsonl` | 50 questions with the reference answer and source pages | no |
| `evals/holdout.jsonl` | 20 hidden questions: scored, never shown to the coding agent | no |
| `evals/rubric.md` | the judge: correct, committed and grounded in what the agent read | no |
| `evals/checks.py` | `read_sources`: share of the two source pages the agent saw | no |
| `prepare.py` | rebuilds the data from HotpotQA (already done, output committed) | no |

A run's score is the mean of the judge's score and `read_sources`.

**Results** (gpt-6-luna, 2 runs per question), from two `/boost-agent` sessions:

| | Overall | Hidden |
|---|---|---|
| Starting version | 0.78 | 0.71 |
| Session 1: search ranks by relevance and shows snippets; `read_page` accepts near-miss titles | 0.87 | 0.88 |
| Session 2: a prompt on chaining two lookups, answering from the pages read, always committing to one answer; 10 turns instead of 6 | 0.92 | 0.89 |

The starting version had a word-overlap search returning 3 bare titles, an
exact-title `read_page`, a one-line prompt and 6 turns; `git diff 6cc746e -- qa_agent/`
shows what the sessions changed. A few remaining failures are the data's: reference answers the pages
contradict, and one question whose source page isn't in the wiki.

Try it from this folder: `uv run nh check`, `uv run nh bench`, then `/boost-agent`.
