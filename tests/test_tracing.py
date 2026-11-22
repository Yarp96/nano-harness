import asyncio
import json
import tempfile
from pathlib import Path

from nano_harness.engine import tracing
from nano_harness.engine.tracing import (
    ConsoleTracer,
    JSONLTracer,
    NoopTracer,
    emit,
    get_tracer,
    set_tracer,
    span,
)


class CollectorTracer:
    def __init__(self):
        self.events: list[dict] = []

    def on_event(self, event: dict) -> None:
        self.events.append(event)


def setup_function():
    set_tracer(None)


# --- set/get tracer ---


def test_default_tracer_is_noop():
    set_tracer(None)
    # Force re-creation
    tracing._tracer = None
    assert isinstance(get_tracer(), NoopTracer)


def test_set_tracer():
    t = CollectorTracer()
    set_tracer(t)
    assert get_tracer() is t


# --- emit ---


def test_emit_basic():
    t = CollectorTracer()
    set_tracer(t)
    emit("test_event", foo="bar")
    assert len(t.events) == 1
    e = t.events[0]
    assert e["type"] == "test_event"
    assert e["foo"] == "bar"
    assert "timestamp" in e
    assert e["span_id"] is None


# --- span ---


async def test_span_start_end():
    t = CollectorTracer()
    set_tracer(t)

    async with span("my_span") as sid:
        emit("inside")

    assert len(t.events) == 3
    start, inside, end = t.events

    assert start["type"] == "span_start"
    assert start["name"] == "my_span"
    assert start["span_id"] == sid
    assert start["parent_span_id"] is None

    assert inside["type"] == "inside"
    assert inside["span_id"] == sid

    assert end["type"] == "span_end"
    assert end["name"] == "my_span"
    assert end["span_id"] == sid
    assert end["parent_span_id"] is None
    assert end["duration"] >= 0


async def test_nested_spans():
    t = CollectorTracer()
    set_tracer(t)

    async with span("outer") as outer_id:  # noqa: SIM117
        async with span("inner") as inner_id:
            emit("deep")

    assert len(t.events) == 5
    # outer_start, inner_start, deep, inner_end, outer_end
    outer_start = t.events[0]
    inner_start = t.events[1]
    deep = t.events[2]
    inner_end = t.events[3]
    outer_end = t.events[4]

    assert outer_start["parent_span_id"] is None
    assert inner_start["parent_span_id"] == outer_id
    assert deep["span_id"] == inner_id
    assert inner_end["parent_span_id"] == outer_id
    assert outer_end["parent_span_id"] is None


async def test_parallel_spans_isolated():
    t = CollectorTracer()
    set_tracer(t)

    async with span("root") as root_id:

        async def task_a():
            async with span("a") as a_id:
                emit("in_a")
                return a_id

        async def task_b():
            async with span("b") as b_id:
                emit("in_b")
                return b_id

        a_id, b_id = await asyncio.gather(task_a(), task_b())

    # Both a and b should have root as parent
    a_start = next(
        e for e in t.events
        if e.get("name") == "a" and e["type"] == "span_start"
    )
    b_start = next(
        e for e in t.events
        if e.get("name") == "b" and e["type"] == "span_start"
    )
    in_a = next(e for e in t.events if e["type"] == "in_a")
    in_b = next(e for e in t.events if e["type"] == "in_b")

    assert a_start["parent_span_id"] == root_id
    assert b_start["parent_span_id"] == root_id
    assert in_a["span_id"] == a_id
    assert in_b["span_id"] == b_id
    # a and b are distinct
    assert a_id != b_id


# --- JSONLTracer ---


async def test_jsonl_tracer_valid_json():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "trace.jsonl"
        tracer = JSONLTracer(str(path))
        set_tracer(tracer)

        async with span("test"):
            emit("hello", data=42)

        tracer.close()

        lines = path.read_text().strip().split("\n")
        assert len(lines) == 3  # span_start, hello, span_end

        for line in lines:
            parsed = json.loads(line)
            assert "type" in parsed
            assert "timestamp" in parsed


# --- ConsoleTracer ---


def test_console_tracer(capsys):
    set_tracer(ConsoleTracer())
    emit("ping", value=1)
    out = capsys.readouterr().out.strip()
    parsed = json.loads(out)
    assert parsed["type"] == "ping"
    assert parsed["value"] == 1


# --- NoopTracer ---


def test_noop_tracer_no_error():
    set_tracer(NoopTracer())
    emit("whatever", x=1)
