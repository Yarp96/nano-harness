"""Replay real provider responses (tests/fixtures/) through the adapters.

The files are raw API responses saved by the live suite. Re-record them after an
SDK or API change with:

    uv run --env-file .env pytest -m live --record
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import pytest

from nano_harness.messages import (
    Message,
    ReasoningPart,
    Request,
    StopReason,
    TextPart,
    ToolCall,
    ToolResult,
)
from nano_harness.tools import parse_structured

FIXTURES = Path(__file__).parent / "fixtures"
FILES = sorted(FIXTURES.glob("*/*.json"))


@dataclass
class Invoice:  # same shape as tests/live/test_structured.py
    vendor: str
    amount: float
    currency: str


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_recorded_response(path: Path):
    provider = path.parent.name
    adapter, raw = _load(provider, path)

    resp = adapter.parse_response(raw)
    msg = resp.message
    calls = [p for p in msg.parts if isinstance(p, ToolCall)]
    reasoning = [p for p in msg.parts if isinstance(p, ReasoningPart)]

    # Shared invariants for every response
    assert resp.raw is raw
    assert msg.role == "assistant"
    assert msg.parts or resp.stop_reason == "max_tokens"
    assert resp.stop_reason in get_args(StopReason)
    assert resp.usage.input_tokens > 0
    assert resp.usage.output_tokens > 0
    assert (resp.stop_reason == "tool_use") == bool(calls)
    for call in calls:
        assert call.id and call.name and isinstance(call.arguments, dict)
    for part in msg.parts:
        if part.provider_data:
            assert part.provider_data["provider"] == provider

    # What each recorded scenario must show
    scenario = path.stem.rsplit("_", 1)[0]
    first = path.stem.endswith("_01")
    if scenario == "test_generate_text":
        assert "pong" in msg.text.lower()
    elif scenario == "test_max_tokens_stop_reason":
        assert resp.stop_reason == "max_tokens"
    elif scenario == "test_parallel_tool_calls" and first:
        assert len(calls) >= 2
    elif scenario == "test_structured_output":
        assert parse_structured(msg.text, Invoice) is not None

    # The parsed reply can be sent back, reasoning included, unchanged
    history = [Message(role="user", parts=[TextPart("question")]), msg]
    if calls:
        results = [ToolResult(call_id=c.id, name=c.name, content="ok") for c in calls]
        history.append(Message(role="user", parts=results))
    kwargs = adapter.build_request(Request(model="m", messages=history))
    assert _replayed_reasoning(provider, kwargs) == len(reasoning)


# --- Helpers ---


def _load(provider: str, path: Path):
    """The adapter module and the raw SDK response object from a fixture file."""
    text = path.read_text(encoding="utf-8")
    if provider == "anthropic":
        anthropic = pytest.importorskip("anthropic")
        from nano_harness.providers import anthropic as adapter

        return adapter, anthropic.types.Message.model_validate_json(text)
    if provider == "openai":
        openai = pytest.importorskip("openai")
        from nano_harness.providers import openai as adapter

        return adapter, openai.types.responses.Response.model_validate_json(text)
    if provider == "google":
        genai_types = pytest.importorskip("google.genai.types")
        from nano_harness.providers import google as adapter

        return adapter, genai_types.GenerateContentResponse.model_validate_json(text)
    raise ValueError(f"unknown provider folder: {provider}")


def _replayed_reasoning(provider: str, kwargs: dict) -> int:
    """How many reasoning items the built request sends back to the provider."""
    if provider == "anthropic":
        content = kwargs["messages"][1]["content"]
        return sum(b["type"] in ("thinking", "redacted_thinking") for b in content)
    if provider == "openai":
        return sum(item.get("type") == "reasoning" for item in kwargs["input"])
    parts = kwargs["contents"][1]["parts"]
    return sum(bool(p.get("thought")) for p in parts)


def test_fixtures_are_valid_json():
    assert FILES, "no fixtures recorded; run: pytest -m live --record"
    for path in FILES:
        json.loads(path.read_text(encoding="utf-8"))
