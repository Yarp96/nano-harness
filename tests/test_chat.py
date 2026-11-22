import io

import pytest

from nano_harness.engine import tracing
from nano_harness.engine.loop import Agent
from nano_harness.engine.tool_exec import tool
from nano_harness.providers.fake import FakeProvider, make_response
from nano_harness.types.errors import AuthError
from nano_harness.types.events import Final, ToolCallEvent
from nano_harness.types.messages import Request, ToolCall


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


class ListTracer:
    def __init__(self):
        self.events = []

    def on_event(self, event):
        self.events.append(event)


@pytest.fixture(autouse=True)
def _reset_tracer():
    yield
    tracing.set_tracer(None)


async def test_chat_keeps_history_between_messages():
    provider = FakeProvider(
        responses=[make_response(text="hi Zed"), make_response(text="Zed")]
    )
    chat = Agent(model=provider).chat()
    await chat.send("I'm Zed")
    result = await chat.send("Who am I?")

    assert result.text == "Zed"
    assert [m.role for m in chat.history] == ["user", "assistant"] * 2
    # The second request carried the first exchange
    assert len(provider.requests[1].messages) == 3


async def test_chat_stream_yields_events():
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})]
            ),
            make_response(text="3"),
        ]
    )
    chat = Agent(model=provider, tools=[add]).chat()
    events = [e async for e in chat.stream("1+2?")]
    assert any(isinstance(e, ToolCallEvent) for e in events)
    assert isinstance(events[-1], Final)
    assert events[-1].result.text == "3"


async def test_chat_failed_message_does_not_change_history():
    class Broken:
        name = "broken"

        async def complete(self, req: Request):
            raise AuthError("bad key")

    chat = Agent(model=Broken(), max_retries=0).chat()
    with pytest.raises(AuthError):
        await chat.send("hello")
    assert chat.history == []


async def test_chat_messages_nest_under_chat_span_with_id():
    tracer = ListTracer()
    tracing.set_tracer(tracer)
    chat = Agent(model=FakeProvider(responses=[make_response(text="ok")])).chat()
    await chat.send("hi")

    chat_span = next(
        e["span_id"] for e in tracer.events if e.get("name") == "chat"
    )
    msg = next(e for e in tracer.events if e["type"] == "chat_message")
    assert msg["chat_id"] == chat.id
    run_span = next(e for e in tracer.events if e.get("name") == "agent_run")
    assert run_span["parent_span_id"] == chat_span


async def test_set_tracer_accepts_several_tracers():
    a, b = ListTracer(), ListTracer()
    tracing.set_tracer(a, b)
    tracing.emit("ping")
    assert len(a.events) == len(b.events) == 1


async def test_pretty_tracer_prints_indented_tree():
    out = io.StringIO()
    tracing.set_tracer(tracing.PrettyTracer(file=out))
    provider = FakeProvider(
        responses=[
            make_response(
                tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})],
                stop_reason="tool_use",  # what real adapters report
            ),
            make_response(text="3"),
        ]
    )
    await Agent(model=provider, tools=[add]).chat().send("1+2?")

    lines = out.getvalue().splitlines()
    assert lines[0].endswith('· "1+2?"')
    assert lines[1].startswith("├─ step 1 · ")
    assert lines[1].endswith("· calls tools")
    assert lines[2] == "│    → add(a=1, b=2)"
    assert lines[3] == "│    ← add: 3"
    assert lines[4].startswith("├─ step 2 · ")
    assert lines[4].endswith("· answered")
    assert lines[5].startswith("└─ done · end_turn · 2 steps · ")
    assert len(lines) == 6
