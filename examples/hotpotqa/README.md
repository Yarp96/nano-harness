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

**Starting point** (gpt-6-luna, 2 runs per question): **0.75** visible, **0.65**
hidden, about 430k tokens per bench.

Weak spots in the first version:
- `search` ranks pages by plain word overlap and returns 3 titles, no text.
- `read_page` needs the exact title.
- The system prompt is one line, with no advice on chaining two lookups.
- 6 turns is tight for two searches and two reads.

Try it from this folder: `uv run nh check`, `uv run nh bench`, then `/boost-agent`.
