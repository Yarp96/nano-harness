import asyncio
import io
from dataclasses import dataclass

import pytest

from nano_harness import loop, tracing
from nano_harness.errors import ProviderError, RateLimitError
from nano_harness.events import Final, LLMEnd, LLMStart
from nano_harness.loop import Agent, generate
from nano_harness.messages import ReasoningPart, Request, Response, ToolCall, Usage
from nano_harness.providers.fake import FakeProvider, make_response
from nano_harness.tools import tool

# --- helpers ---


@pytest.fixture(autouse=True)
def _instant_retries(monkeypatch):
    # Real retry waits start at 1s; unit tests don't need to wait
    monkeypatch.setattr(loop, "RETRY_BASE_DELAY", 0.0)


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


# --- generate() ---


async def test_request_tools_are_tool_objects():
    provider = FakeProvider(
        responses=[make_response(text="a"), make_response(text="b")]
    )
    await generate(provider, "hi", tools=[add])
    await Agent(model=provider, tools=[add, multiply]).run("hi")
    assert provider.requests[0].tools == [add]
    assert provider.requests[1].tools == [add, multiply]


async def test_generate_simple():
    provider = FakeProvider(responses=[make_response(text="hello")])
    resp = await generate(provider, "hi")
    assert resp.text == "hello"
    assert len(provider.requests) == 1
    assert provider.requests[0].messages[0].text == "hi"


async def test_generate_with_system():
    provider = FakeProvider(responses=[make_response(text="ok")])
    resp = await generate(provider, "test", system="be brief")
    assert resp.text == "ok"
    assert provider.requests[0].system == "be brief"


async def test_generate_structured_output():
    @dataclass
    class City:
        name: str
        country: str

    provider = FakeProvider(
        responses=[make_response(text='{"name": "Paris", "country": "France"}')]
    )
    resp = await generate(provider, "extract", response_format=City)
    assert resp.parsed == City(name="Paris", country="France")


async def test_generate_timeout():
    class SlowProvider:
        name = "slow"

        async def complete(self, req: Request) -> Response:
            await asyncio.sleep(10)
            return make_response(text="never")

    with pytest.raises(ProviderError, match="timed out"):
        await generate(SlowProvider(), "hi", timeout=0.05)


async def test_generate_retry_on_rate_limit():
    call_count = 0

    class FlakeyProvider:
        name = "flakey"

        async def complete(self, req: Request) -> Response:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError("slow down")
            return make_response(text="finally")

    resp = await generate(FlakeyProvider(), "hi", max_retries=3)
    assert resp.text == "finally"
    assert call_count == 3


# --- Agent single turn ---


async def test_agent_single_turn():
    provider = FakeProvider(responses=[make_response(text="done")])
    agent = Agent(model=provider, tools=[add])
    result = await agent.run("hello")
    assert result.text == "done"
    assert result.stop_reason == "end_turn"
    assert result.turns_used == 1


# --- Agent multi-turn tool loop ---


async def test_agent_tool_loop():
    """Model calls add(2,3), gets 5, then responds with text."""
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(id="c1", name="add", arguments={"a": 2, "b": 3})
                ]
            ),
            make_response(text="The answer is 5"),
        ]
    )
    agent = Agent(model=provider, tools=[add])
    result = await agent.run("what is 2+3?")
    assert result.text == "The answer is 5"
    assert result.turns_used == 2
    # user, assistant(tool_call), user(tool_result), assistant(text)
    assert len(result.history) == 4


# --- Agent parallel tool calls ---


async def test_agent_parallel_tool_calls():
    """Model makes two tool calls in one turn."""
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2}),
                    ToolCall(
                        id="c2", name="multiply", arguments={"a": 3, "b": 4}
                    ),
                ]
            ),
            make_response(text="add=3, multiply=12"),
        ]
    )
    agent = Agent(model=provider, tools=[add, multiply])
    result = await agent.run("compute both")
    assert result.text == "add=3, multiply=12"
    assert result.turns_used == 2


# --- Structured output ---


async def test_agent_structured_output():
    @dataclass
    class Answer:
        value: int

    provider = FakeProvider(
        responses=[make_response(text='{"value": 42}')]
    )
    agent = Agent(model=provider, response_format=Answer)
    result = await agent.run("answer?")
    assert result.parsed == Answer(value=42)


# --- max_turns ---


async def test_agent_max_turns():
    """Agent stops after max_turns even if model keeps calling tools."""
    responses = []
    for i in range(5):
        responses.append(
            make_response(
                tool_calls=[
                    ToolCall(
                        id=f"c{i}", name="add", arguments={"a": 1, "b": 1}
                    )
                ]
            )
        )

    provider = FakeProvider(responses=responses)
    agent = Agent(model=provider, tools=[add], max_turns=3)
    result = await agent.run("loop forever")
    assert result.stop_reason == "max_turns"
    assert result.turns_used == 3


# --- retry on RateLimitError ---


async def test_agent_retry():
    call_count = 0

    class RetryProvider:
        name = "retry"

        async def complete(self, req: Request) -> Response:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RateLimitError("429")
            return make_response(text="ok after retry")

    agent = Agent(model=RetryProvider(), max_retries=2)
    result = await agent.run("hi")
    assert result.text == "ok after retry"
    assert call_count == 2


# --- timeout ---


async def test_agent_timeout():
    class SlowProvider:
        name = "slow"

        async def complete(self, req: Request) -> Response:
            await asyncio.sleep(10)
            return make_response(text="never")

    agent = Agent(model=SlowProvider(), timeout=0.05)
    with pytest.raises(ProviderError, match="timed out"):
        await agent.run("hi")


# --- on_tool_call approval ---


async def test_agent_on_tool_call_deny():
    """Denied tool calls produce error results sent back to model."""
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})
                ]
            ),
            make_response(text="ok, tool was denied"),
        ]
    )

    async def deny_all(tc: ToolCall) -> bool:
        return False

    agent = Agent(model=provider, tools=[add], on_tool_call=deny_all)
    result = await agent.run("compute")
    assert result.text == "ok, tool was denied"
    # The second request should contain a tool result with is_error
    second_req = provider.requests[1]
    tool_result_parts = [
        p for p in second_req.messages[-1].parts if hasattr(p, "is_error")
    ]
    assert len(tool_result_parts) == 1
    assert tool_result_parts[0].is_error is True


async def test_agent_on_tool_call_approve():
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(id="c1", name="add", arguments={"a": 2, "b": 3})
                ]
            ),
            make_response(text="5"),
        ]
    )

    async def approve_all(tc: ToolCall) -> bool:
        return True

    agent = Agent(model=provider, tools=[add], on_tool_call=approve_all)
    result = await agent.run("compute")
    assert result.text == "5"


# --- usage aggregation ---


async def test_agent_usage_aggregation():
    provider = FakeProvider(
        responses=[
            make_response(
                text="hi",
                usage=Usage(input_tokens=100, output_tokens=50),
            ),
        ]
    )
    agent = Agent(model=provider)
    result = await agent.run("hello")
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50


async def test_agent_usage_aggregation_multi_turn():
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})
                ],
                usage=Usage(input_tokens=100, output_tokens=20),
            ),
            make_response(
                text="done",
                usage=Usage(input_tokens=150, output_tokens=30),
            ),
        ]
    )
    agent = Agent(model=provider, tools=[add])
    result = await agent.run("compute")
    assert result.usage.input_tokens == 250
    assert result.usage.output_tokens == 50


# --- token budget ---


async def test_agent_token_budget():
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})
                ],
                usage=Usage(input_tokens=500, output_tokens=500),
            ),
            make_response(
                text="should not reach here",
                usage=Usage(input_tokens=100, output_tokens=100),
            ),
        ]
    )
    agent = Agent(model=provider, tools=[add], max_tokens_total=800)
    result = await agent.run("compute")
    assert result.stop_reason == "token_budget"
    assert result.turns_used == 1


# --- event stream order ---


async def test_event_stream_single_turn():
    provider = FakeProvider(responses=[make_response(text="hi")])
    agent = Agent(model=provider)

    events = []
    async for event in agent.iter("hello"):
        events.append(event)

    assert len(events) == 3
    assert isinstance(events[0], LLMStart)
    assert isinstance(events[1], LLMEnd)
    assert isinstance(events[2], Final)


async def test_event_stream_tool_turn():
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})
                ]
            ),
            make_response(text="3"),
        ]
    )
    agent = Agent(model=provider, tools=[add])

    events = []
    async for event in agent.iter("compute"):
        events.append(event)

    types = [type(e).__name__ for e in events]
    assert types == [
        "LLMStart",
        "LLMEnd",
        "ToolCallEvent",
        "ToolResultEvent",
        "LLMStart",
        "LLMEnd",
        "Final",
    ]


async def test_event_stream_max_turns():
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[
                    ToolCall(
                        id=f"c{i}", name="add", arguments={"a": 1, "b": 1}
                    )
                ]
            )
            for i in range(5)
        ]
    )
    agent = Agent(model=provider, tools=[add], max_turns=2)

    events = []
    async for event in agent.iter("loop"):
        events.append(event)

    assert isinstance(events[-1], Final)
    assert events[-1].result.stop_reason == "max_turns"


async def test_event_stream_retry():
    call_count = 0

    class FlakeyProvider:
        name = "flakey"

        async def complete(self, req: Request) -> Response:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RateLimitError("429")
            return make_response(text="ok")

    class ListTracer:
        def __init__(self):
            self.events = []

        def on_event(self, event):
            self.events.append(event)

    tracer = ListTracer()
    tracing.set_tracer(tracer)
    try:
        agent = Agent(model=FlakeyProvider(), max_retries=2)
        events = [event async for event in agent.iter("hi")]
    finally:
        tracing.set_tracer(None)

    # Retries are trace-only; the run still completes successfully
    assert "retry" in [e["type"] for e in tracer.events]
    assert events[-1].result.text == "ok"


async def test_event_stream_token_budget():
    provider = FakeProvider(
        responses=[
            make_response(
                text="hi",
                usage=Usage(input_tokens=500, output_tokens=600),
            ),
        ]
    )
    agent = Agent(model=provider, max_tokens_total=800)

    events = []
    async for event in agent.iter("hi"):
        events.append(event)

    assert isinstance(events[-1], Final)
    assert events[-1].result.stop_reason == "token_budget"


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "error"])
async def test_agent_surfaces_non_success_stop_reason(reason):
    provider = FakeProvider(responses=[make_response(text="cut", stop_reason=reason)])
    result = await Agent(model=provider).run("hi")
    assert result.stop_reason == reason


async def test_agent_other_stop_reason_is_end_turn():
    provider = FakeProvider(responses=[make_response(text="ok", stop_reason="other")])
    result = await Agent(model=provider).run("hi")
    assert result.stop_reason == "end_turn"


# --- retry waits ---


async def test_retry_waits_grow_and_follow_retry_after(monkeypatch):
    monkeypatch.setattr(loop, "RETRY_BASE_DELAY", 1.0)
    waits: list[float] = []

    async def fake_sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(loop.asyncio, "sleep", fake_sleep)
    errors = [
        RateLimitError("429"),  # no hint: 1s * jitter
        RateLimitError("429", retry_after=5),  # provider asks for 5s
        RateLimitError("429", retry_after=600),  # capped
    ]

    @dataclass
    class Limited:
        name: str = "limited"

        async def complete(self, req: Request) -> Response:
            if errors:
                raise errors.pop(0)
            return make_response(text="ok")

    resp = await generate(Limited(), "hi", max_retries=3)
    assert resp.text == "ok"
    assert 0.5 <= waits[0] <= 1.0
    assert waits[1:] == [5, loop.RETRY_MAX_DELAY]


# --- failures keep the partial result ---


class CollectorTracer:
    def __init__(self):
        self.events: list[dict] = []

    def on_event(self, event: dict) -> None:
        self.events.append(event)


@dataclass
class FailsOnSecondCall:
    name: str = "fails"
    calls: int = 0

    async def complete(self, req: Request) -> Response:
        self.calls += 1
        if self.calls == 2:
            raise ProviderError("server down")
        return make_response(
            tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})],
            stop_reason="tool_use",
        )


async def test_failed_run_error_carries_partial_result():
    tracer = CollectorTracer()
    tracing.set_tracer(tracer)
    agent = Agent(model=FailsOnSecondCall(), tools=[add], max_retries=0)

    with pytest.raises(ProviderError, match="server down") as info:
        await agent.run("1+2?")

    partial = info.value.result
    assert partial.stop_reason == "error"
    assert partial.turns_used == 2
    assert [m.role for m in partial.history] == ["user", "assistant", "user"]
    assert partial.usage == Usage(input_tokens=10, output_tokens=5)
    assert [c.name for c in partial.tool_calls] == ["add"]
    run_end = [e for e in tracer.events if e["type"] == "run_end"][-1]
    assert run_end["stop_reason"] == "error"
    assert run_end["error"] == "server down"
    tracing.set_tracer(None)


async def test_trace_holds_the_whole_conversation():
    tracer = CollectorTracer()
    tracing.set_tracer(tracer)
    long_answer = "x" * 500
    provider = FakeProvider(
        responses=[
            make_response(
                text="Let me add.",
                tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})],
                stop_reason="tool_use",
            ),
            make_response(text=long_answer),
        ]
    )
    provider.responses[0].message.parts.insert(0, ReasoningPart(text="1 plus 2"))
    try:
        await Agent(model=provider, tools=[add], system="Be brief.").run("1+2?")
    finally:
        tracing.set_tracer(None)

    by_type: dict[str, list[dict]] = {}
    for e in tracer.events:
        by_type.setdefault(e["type"], []).append(e)
    assert by_type["run_start"][0]["input"] == "1+2?"
    assert by_type["run_start"][0]["system"] == "Be brief."
    first, second = by_type["llm_end"]
    assert (first["text"], first["reasoning"]) == ("Let me add.", "1 plus 2")
    assert (second["text"], second["reasoning"]) == (long_answer, "")
    assert by_type["tool_call"][0]["arguments"] == {"a": 1, "b": 2}
    assert by_type["tool_result"][0]["content"] == "3"


def test_pretty_tracer_skips_run_start():
    out = io.StringIO()
    pretty = tracing.PrettyTracer(file=out, color=False)
    pretty.on_event({"type": "run_start", "input": "hi", "system": None})
    assert out.getvalue() == ""


async def test_timeout_carries_partial_result_and_applies_to_chat():
    @dataclass
    class Slow:
        name: str = "slow"

        async def complete(self, req: Request) -> Response:
            await asyncio.sleep(10)
            return make_response(text="late")

    chat = Agent(model=Slow(), timeout=0.05).chat()
    with pytest.raises(ProviderError, match="timed out") as info:
        await chat.send("hi")
    assert info.value.result.stop_reason == "error"
    assert chat.history == []  # a failed message is not added to the chat


async def test_generate_parses_structured_output_for_a_bare_provider():
    @dataclass
    class City:
        name: str

    @dataclass
    class Bare:  # implements only the Provider protocol, not BaseProvider
        name: str = "bare"

        async def complete(self, req: Request) -> Response:
            return make_response(text='{"name": "Oslo"}')

    resp = await generate(Bare(), "hi", response_format=City)
    assert resp.parsed == City(name="Oslo")
