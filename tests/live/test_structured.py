from __future__ import annotations

from dataclasses import dataclass

import pytest

from nano_harness import Agent, generate
from tests.live._helpers import REASONING, make_weather_tool

pytestmark = pytest.mark.live


@dataclass
class Invoice:
    vendor: str
    amount: float
    currency: str


@dataclass
class Weather:
    city: str
    temperature: int


PROMPT = "Extract the invoice: Acme Corp billed 420.50 USD."


async def test_structured_output(model):
    resp = await generate(model, PROMPT, response_format=Invoice)
    assert isinstance(resp.parsed, Invoice)
    assert resp.parsed.amount == pytest.approx(420.5)
    assert resp.parsed.currency.upper() == "USD"


async def test_structured_output_with_reasoning(model, provider):
    resp = await generate(model, PROMPT, response_format=Invoice, **REASONING[provider])
    assert isinstance(resp.parsed, Invoice)
    assert resp.parsed.amount == pytest.approx(420.5)


async def test_agent_tools_and_structured_output(model):
    calls: list[str] = []
    agent = Agent(
        model=model,
        tools=[make_weather_tool(calls)],
        system="Use tools.",
        response_format=Weather,
    )
    res = await agent.run("Look up the weather in Paris with the tool, then report it.")
    assert calls
    assert isinstance(res.parsed, Weather)
    assert res.parsed.temperature == 7
