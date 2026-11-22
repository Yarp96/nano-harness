# nano-harness — Plan

## Goal

A **tiny, async, Python agent harness** that talks to Anthropic, OpenAI and Google
through one interface.

Guiding principles (every decision is checked against these):

1. **Low dependency** — the core needs only the Python standard library. Each
   provider SDK is an optional extra, imported only by its adapter.
2. **Highly simple** — small, flat modules. No class hierarchies, no plugin
   frameworks, no magic. If it can be a function, it is a function.
3. **Reusable** — a provider-agnostic message format, so tools, loop and
   tracing work unchanged with any provider.
4. **Async first** — every public call is `async`. No sync wrappers in v1.

Making these easy is the whole point:

- registering a tool → `@tool` on a plain function
- generating a message → `await generate("provider:model", messages)`
- running an agent loop → `await Agent(...).run("...")`
- structured extraction → `await generate(..., response_format=MyDataclass)`
- tracing → `tracing.set_tracer(JSONLTracer("traces.jsonl"))`

### Non-goals (v1)

- Streaming (design `StreamEvent` later, don't implement now)
- Sync API
- Server-side state (OpenAI `previous_response_id`, Gemini Interactions API)
- Built-in / hosted provider tools (web search, code execution)
- Memory, RAG, multi-agent orchestration
- Cost tracking in dollars — we track tokens; the user multiplies by their rates

---

## Decisions log

Settled during design (2026-11-21):

1. **Adapter pattern** over raw-format passthrough or wrapping an existing library.
   Third parties can add providers by matching the `Provider` protocol and calling
   `register()`.
2. **Protocol kept** for extensibility (Vertex AI, Bedrock, Ollama, etc.).
   An optional `BaseProvider` ABC sits on top: adapters implement
   `make_client` / `build_request` / `send` / `parse_response`, and the base
   `complete()` handles error normalization and structured-output parsing.
3. **Async generator loop** — `agent.iter()` yields 5 events (`LLMStart`, `LLMEnd`,
   `ToolCallEvent`, `ToolResultEvent`, `Final`); `agent.run()` consumes it. The
   agent loop calls `generate()` for each model call. Tracing is separate: each
   layer traces itself (`generate` → `llm_call` span, tool execution →
   `tool_execution` span, agent → `agent_run` span + `run_end`, chat → `chat` span).
4. **Dataclasses**, no Pydantic. A small `asdict`-based serializer for JSON.
5. **Two message roles only**: `Literal["user", "assistant"]`. Tool results are
   `ToolResult` parts inside user messages.
6. **`@tool` with explicit lists**, no global registry.
7. **Own trace events** from the event stream. Optional OTel exporter later.
8. **Official SDKs** as optional extras (not raw httpx).
9. **Token tracking only** — `Usage` has token counts; no price table.
   User code does `cost = tokens * rate`.
10. **Structured output in v1** — `response_format=SomeDataclass` reuses the same
    schema generation as `@tool`.
11. **Retries and error normalization in v1** — one retry layer in the loop,
    provider exceptions mapped to a small shared hierarchy.
12. **Every exit path is distinguishable** — `RunResult.stop_reason` tells
    the caller exactly why the loop ended (`end_turn`, `max_turns`, `token_budget`,
    `max_tokens`, `refusal`, `error`). Tool errors are `ToolResult.is_error`;
    retries are trace events. Traces are judge-ready from day one.
13. **Token budget** — optional `max_tokens_total` on `Agent` to cap runaway loops.
14. **Per-tool timeout** — `@tool(timeout=N)` prevents a single tool from hanging
    the whole run.
15. **`types/` + `engine/` split** — all dataclasses, protocols, and exceptions live
    in `types/` (pure data, zero runtime logic). All runtime logic (loop, tool
    execution, tracing) lives in `engine/`. This separates data definitions from
    implementation, keeping each folder focused. Events are imported from
    `types.events` directly (not re-exported from `types.__init__`) to avoid a
    naming conflict between the `TokenBudgetExceeded` error and event.
16. **Agent loop ≠ chat loop.** `Agent.run()` is the *inner* loop for one user
    request: model → tool calls → tool results → … until the model stops calling
    tools. The *outer* chat loop (user turn → `agent.run(history)` → print → next
    user turn) is left to the caller, because the input source (terminal, web,
    Slack, tests) varies by app. `agent.chat()` returns a small `Chat` that holds
    one conversation's history (`send()` / `stream()`), so `Agent` stays stateless
    and shareable. `examples/chat.py` is a terminal chat with `PrettyTracer` +
    `JSONLTracer` (traces saved to `traces/<chat-id>.jsonl`).

---

## Target API

```python
import asyncio
from dataclasses import dataclass
from typing import Literal
from nano_harness import tool, generate, Agent, tracing

# --- Tool registration ---
@tool
def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Get current weather for a city."""
    return f"22°{unit} in {city}"

# --- Structured output ---
@dataclass
class Invoice:
    vendor: str
    amount: float
    currency: str
    date: str

async def main():
    # --- Tracing ---
    tracing.set_tracer(tracing.JSONLTracer("traces.jsonl"))

    # --- One-shot generate ---
    resp = await generate("anthropic:claude-sonnet-5-5", "Hi there")
    print(resp.text)

    # --- Structured extraction ---
    resp = await generate(
        "openai:gpt-6.2-sol",
        "Extract: Acme Corp, $420, USD, 2026-11-21",
        response_format=Invoice,
    )
    print(resp.parsed)  # Invoice(vendor="Acme Corp", amount=420.0, ...)

    # --- Agent with tools ---
    # --- Agent with tools ---
    agent = Agent(
        model="anthropic:claude-sonnet-5-5",
        tools=[get_weather],
        system="Be brief.",
        max_turns=10,
        max_retries=3,
        timeout=120.0,
        max_tokens_total=200_000,   # token budget for the whole run
        on_tool_call=None,          # optional async (ToolCall) -> bool for approval
    )
    result = await agent.run("Weather in Montreal?")
    print(result.text)
    print(result.usage)        # aggregated tokens across all turns
    print(result.stop_reason)  # "end_turn" | "max_turns" | "token_budget"
    print(result.turns_used)

    # --- Per-tool timeout ---
    @tool(timeout=10)
    def slow_lookup(query: str) -> str:
        """Search that might hang."""
        ...

    # --- Event stream (advanced) ---
    async for event in agent.iter("Weather in Montreal?"):
        match event:
            case LLMStart():           ...
            case LLMEnd():             ...  # includes cumulative usage
            case ToolCallEvent():      ...
            case ToolResultEvent():    ...  # is_error flag visible here
            case RetryEvent():         ...  # attempt number, error, delay
            case MaxTurnsReached():    ...
            case TokenBudgetExceeded():...
            case Final():              ...

asyncio.run(main())
```

---

## Repo layout

```
nano-harness/
  pyproject.toml
  plan.md
  src/nano_harness/
    __init__.py            # public API re-exports (Agent, generate, tool, tracing)
    types/                 # pure data — dataclasses, protocols, exceptions
      __init__.py          # re-exports messages + errors + tools types
      messages.py          # Message, parts, Request, Response, Usage, RunResult
      events.py            # LLMStart, LLMEnd, ToolCallEvent, Final, etc.
      errors.py            # HarnessError, RateLimitError, AuthError, etc.
      tools.py             # Tool dataclass, schema generation (functions + dataclasses)
    engine/                # runtime logic
      __init__.py          # re-exports generate, Agent, tool, tracing functions
      loop.py              # generate(), Agent, retry wrapper
      tool_exec.py         # @tool decorator, execute_tool, execute_tool_calls
      tracing.py           # Tracer protocol, span(), Noop/Console/JSONL tracers
    providers/
      __init__.py          # registry, register(), resolve "provider:model"
      base.py              # Provider protocol
      fake.py              # scripted provider for tests
      anthropic.py
      openai.py
      google.py
  tests/
    fixtures/              # recorded raw provider responses (JSON)
    test_types.py
    test_errors.py
    test_tools.py
    test_tracing.py
    test_loop.py
    test_anthropic.py
    test_openai.py
    test_google.py
  examples/
    weather_agent.py
    extract_invoice.py
```

---

## Core design

### Shared message format (`types/messages.py`)

Plain `@dataclass`es, no Pydantic.

```
Message(role: Literal["user", "assistant"], parts: list[Part])

Part = Union of:
  TextPart(text)
  ImagePart(data | url, mime_type)
  ToolCall(id, name, arguments: dict)
  ToolResult(call_id, name, content: str, is_error: bool)
  ReasoningPart(text: str | None)

Every Part has: provider_data: dict | None   # opaque, round-tripped unchanged
                                              # only sent back to the same provider

Request(model, messages, system, tools, max_tokens, temperature,
        response_format: type | None, extra: dict)
Response(message: Message, stop_reason, usage: Usage, parsed: Any | None, raw: Any)
Usage(input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
RunResult(message, history, usage, parsed,
         stop_reason: "end_turn" | "max_turns" | "token_budget",
         turns_used: int)
```

`system` lives on `Request`, not in messages. Each adapter places it where its
provider expects it.

### Provider protocol (`providers/base.py`)

```python
class Provider(Protocol):
    name: str
    async def complete(self, req: Request) -> Response: ...
```

Each adapter has two **pure functions** (testable against fixtures, no network):

- `build_request(req: Request) -> dict`
- `parse_response(raw: dict, response_format: type | None) -> Response`

`complete()` only calls the SDK's async client between them.

`BaseProvider` (optional, in `base.py`) provides that `complete()` pipeline:

```python
class MyProvider(BaseProvider):
    name = "my"
    sdk_errors = (mysdk.APIError,)      # mapped via HTTP status
    def make_client(self, **kw): ...
    def build_request(self, req): ...   # pure
    async def send(self, kwargs): ...   # single SDK call
    def parse_response(self, raw, req): ...  # pure
```

Shared helpers: `status_of(exc)`, `error_from_status(code, msg)`,
`parse_structured(text_or_dict, cls)` (returns `None` on failure).
`BaseProvider(default_model=..., **client_kwargs)` lets a provider instance be
passed directly to `generate()` / `Agent`.

Model strings are `"<provider>:<model>"`. The registry maps the prefix to an
adapter, created lazily and cached. Built-ins (`anthropic`, `openai`, `google`)
are registered at import with lazy factories, so SDKs are only imported on use.
`resolve("p:m", **client_kwargs)` returns a fresh, uncached instance. Third
parties call `register()` to add their own.

### Tools + schema generation (`types/tools.py` + `engine/tool_exec.py`)

- `@tool` or `@tool(timeout=N)` builds `Tool(name, description, parameters, fn, timeout)`.
  Schema from `inspect.signature`, type hints and the docstring.
- `dataclass_to_json_schema(cls)` generates a JSON schema from a dataclass,
  reused by `response_format`.
- Supported hints: `str, int, float, bool, list[T], dict, Literal[...],
  Optional[T]`, defaults → not required. Anything else → clear error.
- Sync and async functions both work (sync runs via `asyncio.to_thread`).
- Exceptions become `ToolResult(is_error=True, content=str(exc))`. The loop
  never crashes because of a tool.
- Per-tool timeout via `asyncio.wait_for`. On expiry → `ToolResult(is_error=True)`.
- Parallel tool calls run concurrently with `asyncio.gather`.

### Structured output

`response_format=SomeDataclass` on `generate()` or `Agent()`:

- `tools.py` generates the JSON schema from the dataclass.
- Each adapter maps it to its provider's format:
  - Anthropic: `response_format={"type":"json","schema":...}` (or tool trick)
  - OpenAI: `text.format={"type":"json_schema","schema":...}`
  - Gemini: `response_mime_type="application/json"` + `response_schema`
- The loop parses the JSON response into the dataclass → `response.parsed`.
- If JSON parsing fails: retry once with the validation error appended.

### Errors (`types/errors.py`)

Provider exceptions are caught by adapters and re-raised as:

```
HarnessError
  RateLimitError         # 429
  AuthError              # 401/403
  InvalidRequestError    # 400 — bad schema, missing param
  InvalidResponseError   # provider returned unparseable response (raw attached)
  ProviderError          # 500/502/503, timeouts
  TokenBudgetExceeded    # max_tokens_total hit
```

User code catches the same types regardless of provider.
`InvalidResponseError` carries the raw response so you can debug what the provider
actually sent when their API changes or returns something unexpected.

### Agent loop (`engine/loop.py`)

```python
# One-shot
generate(model, messages, *, system, tools, response_format, **kw) -> Response

# Agent
Agent(model, tools, system, max_turns, max_retries, timeout,
      max_tokens_total, on_tool_call)
  .run(input) -> RunResult        # consumes iter()
  .iter(input) -> AsyncIterator[Event]  # yields events (see below)
```

Loop: call model → if tool calls, run them (parallel with `asyncio.gather`) →
append results → repeat until no tool calls or `max_turns` or `max_tokens_total`.

**Retries:** wraps `provider.complete()`. On `RateLimitError` or `ProviderError`,
retry up to `max_retries` with exponential backoff. Each retry emits a
`RetryEvent(attempt, error, delay)`. On `AuthError` or `InvalidRequestError`,
fail immediately — no retry.

**Timeout:** `asyncio.timeout()` around the full `run()` or individual
`generate()` call. Raises `ProviderError` on expiry.

**Token budget:** after each `LLMEnd`, the loop checks cumulative usage against
`max_tokens_total`. If exceeded, the loop stops and `RunResult.stop_reason` is
`"token_budget"`.

**Event stream:** `iter()` is the primitive. `run()` and tracing both consume it.
Events:
- `LLMStart`, `LLMEnd` (usage, cumulative_usage, latency, stop_reason)
- `ToolCallEvent`, `ToolResultEvent` (includes `is_error`)
- `RetryEvent` (attempt, error, delay)
- `MaxTurnsReached`, `TokenBudgetExceeded`
- `Final` (the RunResult)

Human-in-the-loop: `on_tool_call` is an `async (ToolCall) -> bool` callback;
returning `False` skips the call and sends an error result to the model.

**State is client-side only.** The `list[Message]` history is the single source
of truth for every provider.

### Resilience principle

**Every exit path from the loop is distinguishable.** The caller never guesses
whether the agent finished, gave up, timed out, or broke. `RunResult.stop_reason`
and the event stream make every outcome explicit. The tracer logs it. Nothing is
swallowed.

This means a future trace judge can flag problems by reading JSONL alone:
- runs that hit `max_turns` or `token_budget` without a final answer
- tools that returned `is_error=True` or empty content
- retries that escalated to failure
- structured output that needed validation retries

### Tracing (`engine/tracing.py`)

- `Tracer` protocol: `on_event(event: dict) -> None`.
- Events come from the same stream as `iter()`: `llm_start`, `llm_end` (usage,
  latency, stop_reason), `tool_start`, `tool_end`, `error`.
- Plus `span_start` / `span_end` for user-defined grouping.
- Current span in `contextvars.ContextVar` for correct parent/child in async.
- Built-ins: `NoopTracer` (default), `ConsoleTracer`, `JSONLTracer`.
- `async with tracing.span("name"):` for user-defined grouping.

---

## Provider quirks (verified in docs, 2026-11)

| | Anthropic (Messages) | OpenAI (Responses) | Google (generateContent) |
|---|---|---|---|
| System prompt | top-level `system` | `instructions` | `system_instruction` |
| Assistant role | `assistant` | output items | `model` |
| Tool schema | `input_schema` | `{"type":"function", name, parameters}` | `parameters_json_schema` (plain JSON Schema) |
| Tool results | `tool_result` blocks in a **user** msg, **first** in content | `function_call_output` item with matching `call_id` | `functionResponse` parts with exact `id` + `name`, grouped in one content |
| Structured output | `response_format` with JSON schema | `text.format` with `json_schema` | `response_mime_type` + `response_schema` |
| Reasoning round-trip | `thinking` + `redacted_thinking` blocks with `signature` | reasoning items; `store=False` + `include=[encrypted]` | `thought_signature` per part; first parallel call only |
| Token usage | `usage.input_tokens`, `output_tokens`, `cache_*` | `usage.input_tokens`, `output_tokens`, cached/write details | `usage_metadata.prompt_token_count`, `candidates_token_count` |
| Required params | `max_tokens` | — | — |
| Async client | `AsyncAnthropic` | `AsyncOpenAI` | `genai.Client(...).aio` |

Open point: Gemini docs disagree on function response role (`user` vs `tool`).
Check against the installed SDK when building the adapter.

---

## Dependencies

| Scope | Package | Why |
|---|---|---|
| core | *(none)* | stdlib only |
| extra `[anthropic]` | `anthropic` | official async SDK |
| extra `[openai]` | `openai` | official async SDK |
| extra `[google]` | `google-genai` | official async SDK |
| dev | `pytest`, `pytest-asyncio` | async tests |
| dev | `ruff` | lint/format |

Python **3.11+**, `uv`, `hatchling` build backend.

---

## Milestones

Each milestone has a "done" check. Nothing is called done without it.

### M0 — Scaffold
- `pyproject.toml`, empty package, dev tooling.
- **Done:** `uv sync` works, `uv run pytest` runs (0 tests), `import nano_harness`.

### M1 — Types + tools + errors
- `types/messages.py`, `types/tools.py`, `types/errors.py`, `engine/tool_exec.py`.
- **Done:** tests cover schema generation for every supported hint (functions and
  dataclasses), error on unsupported hints, sync and async tool execution,
  exception → `is_error` result.

### M2 — Tracing
- `engine/tracing.py`.
- **Done:** correct parent/child span ids in nested + `asyncio.gather` calls,
  JSONL output is valid line-by-line JSON.

### M3 — Loop + fake provider
- `providers/base.py`, `providers/fake.py`, `providers/__init__.py`,
  `engine/loop.py`, `types/events.py`.
- **Done:** using `FakeProvider`, tests cover: single generate, multi-turn tool
  loop, parallel tool calls, structured output parsing, `max_turns` stop, retry
  on `RateLimitError`, timeout, `on_tool_call` approval, usage aggregation,
  event stream order.

### M4 — Anthropic adapter
- **Done:** fixture tests for `build_request`/`parse_response` (text, tool use,
  thinking/redacted_thinking round-trip, tool_result ordering, structured output,
  usage extraction), plus one live smoke test (skipped without `ANTHROPIC_API_KEY`).

### M5 — OpenAI adapter
- **Done:** same scope (reasoning items, `call_id`, `store=False`, structured
  output, usage); live test skipped without `OPENAI_API_KEY`.

### M6 — Google adapter
- **Done:** same scope (thought signatures, parallel calls, `id` + `name`,
  structured output, usage); live test skipped without `GEMINI_API_KEY`.

### M7 — Polish
- `examples/weather_agent.py` and `examples/extract_invoice.py` run on all three.
- README covers install, the five "easy" APIs, and a tracing example.
- **Done:** examples run end-to-end on each provider with a key set.

### Future — Eval / trace judge (not v1)
- A simple judge that reads JSONL traces and flags:
  - runs that ended with `max_turns` or `token_budget`
  - tools that returned errors or empty content
  - retries that exhausted
  - structured output validation failures
- The trace format already supports this — no schema changes needed.

---

## Simplicity guardrails

- Core package (excluding adapters) stays **under ~700 lines** (was 600;
  structured output and retries add ~120).
- Each adapter stays **under ~250 lines**.
- One optional base class (`BaseProvider`) for adapter authors; the `Provider`
  Protocol remains the only hard contract. Otherwise protocols + dataclasses +
  functions only.
- Every new dependency or abstraction must be justified against the Goal section.
