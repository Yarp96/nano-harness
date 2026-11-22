import asyncio
from dataclasses import dataclass

import pytest

from nano_harness.engine import tracing
from nano_harness.engine.loop import Agent, generate
from nano_harness.engine.tool_exec import tool
from nano_harness.providers.fake import FakeProvider, make_response
from nano_harness.types.errors import ProviderError, RateLimitError
from nano_harness.types.events import Final, LLMEnd, LLMStart
from nano_harness.types.messages import Request, Response, ToolCall, Usage

# --- helpers ---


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
