from __future__ import annotations

import json

import pytest

from nano_harness import Agent, tracing
from tests.live._helpers import make_weather_tool

pytestmark = pytest.mark.live


async def test_agent_run_writes_jsonl_trace(model, tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = tracing.JSONLTracer(str(path))
    tracing.set_tracer(tracer)
    try:
        agent = Agent(model=model, tools=[make_weather_tool([])], system="Be brief.")
        await agent.run("What's the weather in Montreal? Use the tool.")
    finally:
        tracer.close()

    events = [json.loads(line) for line in path.read_text().splitlines()]
    types = [e["type"] for e in events]
    for expected in ("llm_start", "llm_end", "tool_call", "tool_result", "run_end"):
        assert expected in types
    assert types.index("llm_start") < types.index("llm_end")
    assert types.index("tool_call") < types.index("tool_result")
    assert types.count("span_start") == types.count("span_end")

    # Every llm_call / tool_execution span nests under the single agent_run span
    starts = [e for e in events if e["type"] == "span_start"]
    run_span = next(e["span_id"] for e in events if e.get("name") == "agent_run")
    assert all(
        e["parent_span_id"] == run_span for e in starts if e["name"] != "agent_run"
    )

    llm_end = next(e for e in events if e["type"] == "llm_end")
    assert llm_end["usage"]["input_tokens"] > 0
    run_end = next(e for e in events if e["type"] == "run_end")
    assert run_end["stop_reason"] == "end_turn"
    assert run_end["turns"] >= 2
