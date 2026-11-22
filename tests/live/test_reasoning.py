from __future__ import annotations

import pytest

from nano_harness import generate
from nano_harness.messages import ReasoningPart
from tests.live._helpers import REASONING, make_weather_tool, tool_loop, user

pytestmark = pytest.mark.live

PROMPT = (
    "Think carefully: which is warmer right now, Montreal or Oslo? "
    "Use the tool for each city."
)


async def test_reasoning_tool_loop_round_trips(model, provider):
    # Reasoning parts (signatures / encrypted items) must be replayed unchanged
    # on every turn after a tool call, or the provider rejects the request.
    calls: list[str] = []
    resp, history = await tool_loop(
        model, [user(PROMPT)], [make_weather_tool(calls)], **REASONING[provider]
    )
    assert {"montreal", "oslo"} <= {c.lower() for c in calls}
    assert "7" in resp.text
    if not any(isinstance(p, ReasoningPart) for m in history for p in m.parts):
        # Some models (e.g. gpt-6-luna) decide per request whether to reason
        pytest.skip("model chose not to reason; round-trip not exercised")


async def test_gemini_usage_counts_thinking_tokens(model, provider):
    if provider != "google":
        pytest.skip("Gemini-specific usage field")
    resp = await generate(model, PROMPT.replace("Use the tool for each city.", ""),
                          **REASONING[provider])
    um = resp.raw.usage_metadata
    assert um.thoughts_token_count, "model did not think; test is inconclusive"
    assert resp.usage.output_tokens == (
        (um.candidates_token_count or 0) + um.thoughts_token_count
    )
