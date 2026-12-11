# nano-harness

A tiny async Python agent harness for **Anthropic, OpenAI and Google Gemini** behind
one interface. No core dependencies; each provider's official SDK is an optional extra.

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
```

The project plan is in [plan.md](plan.md); the library's design decisions are in
[docs/runtime-design.md](docs/runtime-design.md).
