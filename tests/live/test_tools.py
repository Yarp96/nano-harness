from __future__ import annotations

import pytest

from nano_harness import Agent, generate, tool
from nano_harness.types.messages import ToolResult
from tests.live._helpers import make_weather_tool

pytestmark = pytest.mark.live


async def test_single_tool_call(model):
    calls: list[str] = []
    agent = Agent(model=model, tools=[make_weather_tool(calls)], system="Be brief.")
    res = await agent.run("What's the weather in Montreal? Use the tool.")
    assert calls
    assert res.stop_reason == "end_turn"
    assert res.turns_used >= 2
    assert "7" in res.text


async def test_parallel_tool_calls(model):
    calls: list[str] = []
    agent = Agent(model=model, tools=[make_weather_tool(calls)], system="Be brief.")
    res = await agent.run(
        "Get the weather for Tokyo AND Paris. Call the tool for both cities at once."
    )
    assert {"tokyo", "paris"} <= {c.lower() for c in calls}
    assert res.stop_reason == "end_turn"


async def test_dependent_tool_calls(model):
    calls: list[str] = []

    @tool
    def get_home_city(person: str) -> str:
        """Look up the city a person lives in."""
        return "Reykjavik"

    agent = Agent(
        model=model,
        tools=[get_home_city, make_weather_tool(calls)],
        system="Be brief. Use tools; never guess.",
    )
    res = await agent.run("What's the weather where Ingrid lives?")
    assert [c.lower() for c in calls] == ["reykjavik"]
    assert res.turns_used >= 3
    assert "7" in res.text


async def test_tool_error_is_reported_to_model(model):
    @tool
    def get_weather(city: str) -> str:
        """Get current weather for a city."""
        raise RuntimeError("weather station offline")

    agent = Agent(model=model, tools=[get_weather], system="Be brief.", max_turns=4)
    res = await agent.run("What's the weather in Oslo? Use the tool.")
    errors = [
        p
        for m in res.history
        for p in m.parts
        if isinstance(p, ToolResult) and p.is_error
    ]
    assert errors
    assert "offline" in errors[0].content
    assert res.stop_reason in ("end_turn", "max_turns")


async def test_max_turns_stops_loop(model):
    agent = Agent(
        model=model, tools=[make_weather_tool([])], system="Use tools.", max_turns=1
    )
    res = await agent.run("What's the weather in Lima? Use the tool.")
    assert res.stop_reason == "max_turns"
    assert res.turns_used == 1


async def test_tool_call_stop_reason_is_normalized(model):
    resp = await generate(
        model,
        "What's the weather in Lima? Use the tool.",
        tools=[make_weather_tool([])],
    )
    assert resp.stop_reason == "tool_use"
