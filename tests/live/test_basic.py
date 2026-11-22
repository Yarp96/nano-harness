from __future__ import annotations

import pytest

from nano_harness import Agent, generate
from nano_harness.types.messages import Message, TextPart
from tests.live._helpers import user

pytestmark = pytest.mark.live


async def test_generate_text(model):
    resp = await generate(model, "Reply with exactly the word: pong")
    assert "pong" in resp.text.lower()
    assert resp.stop_reason == "end_turn"
    assert resp.usage.input_tokens > 0
    assert resp.usage.output_tokens > 0


async def test_system_prompt(model):
    resp = await generate(
        model,
        "Hello there!",
        system="Whatever the user says, reply with exactly the word BANANA.",
    )
    assert "banana" in resp.text.lower()


async def test_multi_turn_history(model):
    messages = [
        user("My name is Zephyrine. Just say ok."),
        Message(role="assistant", parts=[TextPart("ok")]),
        user("What is my name? Reply with the name only."),
    ]
    resp = await generate(model, messages)
    assert "zephyrine" in resp.text.lower()


async def test_max_tokens_stop_reason(model):
    resp = await generate(
        model, "Write a 500-word essay about the ocean.", max_tokens=16
    )
    assert resp.stop_reason == "max_tokens"


async def test_agent_reports_max_tokens(model):
    agent = Agent(model=model, max_tokens=16)
    res = await agent.run("Write a 500-word essay about the ocean.")
    assert res.stop_reason == "max_tokens"
