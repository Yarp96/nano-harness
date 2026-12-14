# nano-harness

Build an agent, measure it, and let your coding agent improve it.

- **Agents**: a small async Python library for Anthropic, OpenAI and Google Gemini,
  behind one interface. No core dependencies.
- **Evals**: `nh bench` scores your agent with an LLM judge and code checks, and shows
  why tasks fail.
- **Improvement**: the `/boost-agent` skill lets a coding agent (e.g. Claude Code)
  change your agent one version at a time, keeping only what scores better.

## Install

Requires Python 3.11+. nano-harness isn't on PyPI yet, so install it from GitHub with
[uv](https://docs.astral.sh/uv/):

```bash
uv add "nano-harness[openai] @ git+https://github.com/Yarp96/nano-harness"   # or [anthropic], [google], [all]
```

Put your API keys in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`),
then run with `uv run --env-file .env ...`.

## 1. Build an agent

A tool is a typed Python function. Its docstring becomes the tool's description.

```python
import asyncio
from nano_harness import Agent, tool


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order.

    Args:
        order_id: The order id, e.g. "A-1003".
    """
    return '{"status": "in transit", "eta": "December 4"}'


agent = Agent(
    model="openai:gpt-6-luna",   # or "anthropic:claude-haiku-5-5", "google:gemini-4-hydrogen"
    tools=[lookup_order],
    system="You are a support agent for an online store.",
)

result = asyncio.run(agent.run("Where is my order A-1003?"))
print(result.text, result.stop_reason, result.usage)
```

The agent calls tools until the model answers. It handles retries, turn and token
budgets, and timeouts. The same code runs on every provider.

### Tracing

One line:

```python
from nano_harness import tracing

tracing.set_tracer(tracing.PrettyTracer(), tracing.JSONLTracer("trace.jsonl"))
```

```
├─ step 1 · gpt-6-luna · 1.8s · 79→22 tok · calls tools
│    → lookup_order(order_id='A-1003')
│    ← lookup_order: {"status": "in transit", "eta": "December 4"}
├─ step 2 · gpt-6-luna · 0.7s · 127→23 tok · answered
└─ done · end_turn · 2 steps · 206→45 tok
```

The terminal shows each run as a tree. The JSONL file keeps everything, uncut.

More (chat, structured output, events, saving history, errors, adding a provider):
[docs/library.md](docs/library.md).

## 2. Measure it

Put a `harness.toml` next to your agent. `nh init --agent my_agent/agent.py` writes a
starter.

```toml
agent = "my_agent/agent.py"

[evals]
tasks  = "evals/tasks.jsonl"     # what to ask
checks = "evals/checks.py"       # optional code checks

[judge]
model  = "openai:gpt-6-luna"
prompt = "evals/judge_prompt.md" # what a good answer is, for the LLM judge
```

The three eval files:

- **`evals/tasks.jsonl`**: one task per line, e.g.
  `{"id": "status", "input": "Where is my order A-1003?", "expected": "In transit, arriving December 4."}`
- **`evals/judge_prompt.md`**: plain-text instructions for the judge, saying what a
  good answer is. The judge reads them with the task and the whole conversation, tool
  calls included, and scores each run from 0 to 1.
- **`evals/checks.py`**: `check_*(task, result)` functions for what code can verify
  (a refund was issued, a term was mentioned).

Don't want to write them by hand? Run `/boost-agent` in your coding agent. It reads
your agent, drafts the files with you, and tests them with a bench before you approve
them.

Then run:

```bash
uv run nh bench
```

`nh bench` runs every task, scores it, and writes a report: the overall score, every
task, and the worst tasks with the judge's reasoning and the full transcript.

`nh compare A B` tells you whether one version is really better than another, or just
lucky.

More (scoring, hidden tasks, every setting): [docs/evals.md](docs/evals.md).

## 3. Improve it automatically

Tell `harness.toml` what may change:

```toml
[boost]
editable = ["my_agent/"]   # everything else is locked: evals, judge, config
versions = 3               # how many changes to try
```

Then run the `/boost-agent` skill in your coding agent (`nh init` installs it for
Claude Code). For each version:

1. The coding agent reads the report and finds why tasks fail.
2. It changes the prompt, the tool descriptions or the tool code, and commits.
3. `nh boost decide` benches the new version and keeps it only if the gain is real:
   above a threshold, not luck, and no worse on the hidden tasks. Otherwise it reverts.

![How /boost-agent improves an agent, and keeps its judge honest](docs/boost-loop.svg)

### Keeping the judge honest

The scores are only as good as the judge, and the coding agent can't touch its prompt.

- When a judge score looks wrong, the coding agent files a dispute and carries on.
- At the end, you settle each dispute. The ones you accept become judge cases: runs
  graded by you.
- `nh judge check` measures how often the judge agrees with you. A new judge prompt is
  kept only if it agrees more, never because the agent scores higher.

More: [docs/evals.md](docs/evals.md#checking-the-judge).

### Safe to try

Everything happens on a git branch, in a worktree next to your project, with one commit
per version. When it's done, review `git diff boost/<session>/v0 boost/<session>` and
merge it, or don't.

### Result

![HotpotQA agent: 0.72 → 0.94, improved automatically](examples/hotpotqa/progress.svg)

On [HotpotQA](examples/hotpotqa), one `/boost-agent` session took a simple agent from
0.72 to 0.94 in 15 tries. The score on hidden questions rose with it, from 0.76 to
0.91. Every change was benchmarked, and only real gains were kept.

More (how sessions work, how a version is kept): [docs/optimize.md](docs/optimize.md).

## Examples

- [`examples/support/`](examples/support): a customer support agent with planted weak
  spots, its evals and a judge prompt.
- [`examples/hotpotqa/`](examples/hotpotqa): question answering over a small wiki built
  from HotpotQA, with hidden questions.

Working on nano-harness itself: [docs/development.md](docs/development.md).
