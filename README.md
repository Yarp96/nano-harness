# nano-harness

**Improve an agent automatically.** You write a few tasks and describe what a good
answer is; your coding agent (e.g. Claude Code) runs `/boost-agent`, which benchmarks
the agent, reads why tasks fail, changes the prompt, tool descriptions or tool code,
and keeps a change only when the score is measurably better. Every version is a git
commit, kept or not.

The agents are built with nano-harness's small library: async Python, **Anthropic,
OpenAI and Google Gemini** behind one interface. No core dependencies; each
provider's official SDK is an optional extra.

- One message format for all providers, so a conversation can start on one provider
  and continue on another
- `@tool` turns a typed Python function into a tool
- Agent loop with parallel tool calls, retries, timeouts, turn and token budgets
- Structured output into dataclasses
- Built-in tracing: a readable tree in the terminal, or JSONL files

## Install

Requires Python 3.11+. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras          # or pick: --extra anthropic / openai / google
```

Put API keys in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) and run
with `uv run --env-file .env ...`.

In your own project (nano-harness isn't on PyPI yet, so from a local clone):

```bash
uv add --editable "/path/to/nano-harness[openai]"   # the library and the `nh` command
```

## Boost an agent

```bash
uv run nh init --agent my_agent/agent.py   # harness.toml, evals/ starter, /boost-agent
```

1. Write the evals in `evals/` (below) and check `harness.toml`: the judge model and
   which paths may change (`editable`).
2. `uv run nh check`, then `uv run nh bench` to see the starting score and its
   `report.md`.
3. Commit, then run **`/boost-agent`** in your coding agent.

It works on its own until the budget is used: a branch `boost/<session>` in a git
worktree next to your project, each change a commit tagged `boost/<session>/vN`,
each version benchmarked and kept only if it beats the best so far. When it's done,
review `git diff boost/<session>/v0 boost/<session>` and merge it, or don't.

[`examples/support/`](examples/support) is a support agent with planted weak spots to
try it on: `/boost-agent` took it from 0.56 to 0.87 in 3 versions.
[`examples/hotpotqa/`](examples/hotpotqa) answers HotpotQA questions over a small
wiki, graded by our own judge and checks, with 20 hidden questions.

### Evals

- **`evals/tasks.jsonl`**, one task per line: `id` and `input` (a message to the
  agent) are required; `expected` describes a good outcome; any other field is passed
  to the judge and the checks.
- **`evals/rubric.md`**: what a good answer is. An LLM judge reads it, the task and
  the whole conversation (tool calls included), and scores the run from 0 to 1.
- **`evals/checks.py`** (optional): every `check_*(task, result)` function returns
  True/False, a score from 0 to 1, or `None` when it doesn't apply. Checks listed in
  `required` score the run 0 when they fail (e.g. a refund that shouldn't happen).
- **`evals/holdout.jsonl`** (optional): hidden tasks. They count in the score, but
  `/boost-agent` never sees them, and a version that makes them worse is rejected.
  Worth it from about 30 tasks.

A run's score is the mean of the judge and the checks; a task's score is the mean of
its runs; the version's score is the mean of its tasks.

### How a version is kept

`nh boost decide` compares the new version with the best one, task by task. It's
kept when all three hold:

1. **Gain**: the mean score change reaches `threshold`.
2. **Not luck**: re-drawing each task's runs, the gain stays above 0 (95% of the
   time). When changed tasks ran only once, they first run `confirm_runs` more times
   on both versions. A gain of at least `clear_win` is kept even if luck isn't ruled
   out.
3. **Hidden tasks** don't get worse.

### `harness.toml`

| Setting | Default | |
|---|---|---|
| `agent` | | the file that defines `agent = Agent(...)` (`file.py:name` for another name) |
| `[evals]` `tasks`, `rubric`, `checks`, `holdout` | | the eval files; a rubric needs `[judge] model` |
| `[evals]` `adapter` | | instead of the eval files: a module that lists, runs and scores tasks, e.g. an external benchmark (see `nano_harness/evals/adapter.py` and [`examples/tau2/`](examples/tau2)) |
| `[evals]` `required` | `[]` | checks that score a run 0 when they fail |
| `[evals]` `timeout` | 300 | seconds one run may take |
| `[judge]` `model` | | any `"provider:model"` |
| `[boost]` `editable` | | the paths `/boost-agent` may change; everything else is locked |
| `[boost]` `versions` | 3 | changes a session may try |
| `[boost]` `token_budget` | none | tokens a session may use (agent + judge) |
| `[boost]` `patience` | none | stop after this many rejections in a row |
| `[boost]` `repeats` | 1 | runs per task; more runs, less noise |
| `[boost]` `concurrency` | 4 | runs at the same time |
| `[boost]` `threshold` | 0.05 | score gain needed to keep a version |
| `[boost]` `clear_win` | 0.10 | a gain this big is kept even if luck isn't ruled out |
| `[boost]` `confirm_runs` | 2 | extra runs of changed tasks when luck is unclear |

### `nh` commands

| Command | Does |
|---|---|
| `nh init [--agent path]` | starter `harness.toml` and `evals/`; installs or updates `/boost-agent` |
| `nh check` | the agent loads and its tools are valid |
| `nh bench` | runs the evals: `results.json`, `report.md` and `traces.jsonl` in `.nh/bench/` |
| `nh compare A B` | the gate between two benches |
| `nh boost start` / `status` / `decide` / `finish` | a session, step by step (what `/boost-agent` runs) |
| `nh report [vN]` | a version's report |

## Quick start

Models are named `"provider:model"`, e.g. `"anthropic:claude-haiku-5-5"`,
`"openai:gpt-6-luna"`, `"google:gemini-4-hydrogen"`.

```python
import asyncio
from typing import Literal
from nano_harness import Agent, generate, tool


@tool
def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Get current weather for a city.

    Args:
        city: City name, e.g. "Montreal".
        unit: Temperature unit.
    """
    return f"4°{unit.upper()} and cloudy in {city}"


async def main():
    # One model call
    resp = await generate("anthropic:claude-haiku-5-5", "Say hi in five words.")
    print(resp.text, resp.usage)

    # Agent: calls tools until the model answers
    agent = Agent(
        model="google:gemini-4-hydrogen",
        tools=[get_weather],
        system="Be brief. Use tools when needed.",
    )
    result = await agent.run("Weather in Montreal?")
    print(result.text, result.stop_reason, result.turns_used, result.usage)


asyncio.run(main())
```

The docstring becomes the tool description, and an `Args:` section becomes
per-parameter descriptions. Sync and async functions both work; `@tool(timeout=10)`
limits how long a tool may run.

## Chat

`Agent` keeps no state, so one agent can serve many conversations. A `Chat` holds one
conversation's history:

```python
chat = agent.chat()
await chat.send("Weather in Montreal?")
result = await chat.send("And in Fahrenheit?")   # remembers the first message

async for event in chat.stream("And Oslo?"):     # or watch it live
    ...
```

## Structured output

```python
from dataclasses import dataclass

@dataclass
class Invoice:
    vendor: str
    amount: float
    currency: str

resp = await generate("openai:gpt-6-luna", "Acme billed 420.50 USD.", response_format=Invoice)
resp.parsed   # Invoice(vendor='Acme', amount=420.5, currency='USD'), or None if invalid
```

Nested dataclasses, lists, `Optional` and `Literal` fields are supported; values of
the wrong type make `parsed` `None`. Works on agents too: `Agent(..., response_format=Invoice)`.

## Tracing

```python
from nano_harness import tracing

tracing.set_tracer(tracing.PrettyTracer(), tracing.JSONLTracer("trace.jsonl"))
```

`PrettyTracer` prints each run as a tree, with lines shortened to fit the terminal:

```
chat 3e219ae4 · "weather in montreal and oslo?"
├─ step 1 · gemini-4-hydrogen · 1.1s · 128→114 tok · calls tools
│    → get_weather(city='Montreal', unit='c')
│    → get_weather(city='Oslo', unit='c')
│    ← get_weather: 4°C and cloudy in Montreal
│    ← get_weather: 20°C and cloudy in Oslo
├─ step 2 · gemini-4-hydrogen · 0.8s · 291→68 tok · answered
└─ done · end_turn · 2 steps · 419→182 tok
```

`JSONLTracer` writes the same events, one JSON object per line, with nothing cut: each
run's input and system prompt, every reply (text and reasoning), and every tool call
and result.
Every event inside a chat carries its `chat_id`, so `grep <chat-id> trace.jsonl`
returns the whole conversation. Group your own work with
`async with tracing.span("name", **attrs):`.

## Agent options

```python
Agent(
    model="anthropic:claude-haiku-5-5",
    tools=[...],
    system="...",
    max_turns=10,            # stop after this many model calls → "max_turns"
    max_tokens_total=None,   # token budget for the run → "token_budget"
    max_tokens=None,         # per-reply output limit
    temperature=None,
    max_retries=2,           # on rate limits / provider errors, with backoff
    timeout=None,            # seconds for the whole run
    response_format=None,    # dataclass for structured output
    on_tool_call=None,       # async (ToolCall) -> bool, to approve tool calls
    options={},              # provider-specific settings, passed through as-is
)
```

`result.stop_reason` always says why a run ended: `end_turn`, `max_turns`,
`token_budget`, `max_tokens` (reply cut off), `refusal` or `error`.

**Reasoning / thinking** is provider-specific, set through `options`:

| Provider | `options` |
|---|---|
| Anthropic | `{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}` |
| OpenAI | `{"reasoning": {"effort": "high", "summary": "auto"}}` |
| Gemini | `{"thinking_config": {"include_thoughts": True}}` |

## Events

`agent.iter()` and `chat.stream()` yield five events: `LLMStart`, `LLMEnd`,
`ToolCallEvent`, `ToolResultEvent` and finally `Final` (which holds the `RunResult`).

```python
from nano_harness.events import Final, ToolCallEvent

async for event in agent.iter("Weather in Oslo?"):
    match event:
        case ToolCallEvent(tool_call=call):
            print("calling", call.name)
        case Final(result=result):
            print(result.text)
```

## Saving history

```python
import json
from nano_harness import dump_messages, load_messages

json.dump(dump_messages(chat.history), open("chat.json", "w"))

chat = agent.chat()
chat.history = load_messages(json.load(open("chat.json")))
```

The history can be continued on any provider; reasoning data from a different
provider is dropped automatically.

`transcript(history)` turns a history into readable text (messages, tool calls and
results), e.g. to show a run to an LLM judge. `result.tool_calls` and
`result.tool_results` list every tool call and result of a run.

## Errors

Provider errors are mapped to the same types for all providers, in
`nano_harness.errors`: `RateLimitError`, `AuthError`, `InvalidRequestError`
(bad request or unknown model) and `ProviderError` (server errors, timeouts), all
subclasses of `HarnessError`. Tool errors don't raise: they are sent back to the
model as a `ToolResult` with `is_error=True`.

When an agent run fails (an error after retries, or `timeout`), the error's `result`
holds what happened so far: the history, the tokens used and `stop_reason="error"`.
Retries wait 1s, 2s, 4s… (capped at 30s), or as long as the provider asks.

## Adding a provider

Subclass `BaseProvider` (or implement the `Provider` protocol: `name` plus
`async complete(Request) -> Response`) and register it:

```python
from nano_harness import providers

providers.register("myprovider", MyProvider)
await generate("myprovider:some-model", "hi")
```

See `providers/anthropic.py` for a complete adapter (about 200 lines).

## Tests

```bash
uv run pytest                                    # unit tests, no network
uv run --env-file .env pytest -m live            # real APIs, ~2.5 min
uv run --env-file .env pytest -m live --record   # also re-record fixtures
```

`tests/fixtures/` holds real raw responses from each provider (tool calls, reasoning,
cut-off replies, structured output, images). The unit tests replay them through the
adapters with no network, so an SDK or API change shows up as a failing unit test
after re-recording. Which live tests get recorded is set in `tests/live/conftest.py`.

Live tests use the smallest current models by default; override with
`NH_ANTHROPIC_MODEL`, `NH_OPENAI_MODEL` and `NH_GOOGLE_MODEL`.

## Layout

```
src/nano_harness/
  messages.py  errors.py  events.py  tools.py  tracing.py  loop.py  chat.py
  providers/   base.py  anthropic.py  openai.py  google.py  fake.py
  evals/       measure an agent: config.py  tasks.py  adapter.py  judge.py  runner.py
               report.py  gate.py  check.py
  optimize/    improve it: versions.py  session.py  git.py  starter.py  skill/SKILL.md
  cli.py       the nh command
examples/support/   an agent with evals, to try /boost-agent on
```

The project plan is in [plan.md](plan.md); the library's design decisions are in
[docs/runtime-design.md](docs/runtime-design.md).
