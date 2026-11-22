"""Shared models, settings and helpers for the live test suite.

Run:  uv run --env-file .env pytest -m live
Override models with NH_ANTHROPIC_MODEL / NH_OPENAI_MODEL / NH_GOOGLE_MODEL.
"""

from __future__ import annotations

import os
from typing import Literal

from nano_harness import generate, tool
from nano_harness.engine.tool_exec import execute_tool_calls
from nano_harness.types.messages import Message, Response, TextPart, ToolCall

PROVIDERS = ["anthropic", "openai", "google"]

MODELS = {
    "anthropic": os.environ.get("NH_ANTHROPIC_MODEL", "claude-haiku-5-5"),
    "openai": os.environ.get("NH_OPENAI_MODEL", "gpt-6-luna"),
    "google": os.environ.get("NH_GOOGLE_MODEL", "gemini-4-hydrogen"),
}

KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
}

# Provider-specific kwargs that turn reasoning on (passed through `extra`).
REASONING = {
    "anthropic": {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
        "max_tokens": 8000,
    },
    "openai": {"reasoning": {"effort": "high", "summary": "auto"}},
    "google": {"thinking_config": {"include_thoughts": True}},
}

WEATHER = "7°{unit} and snowing in {city}"


def model_string(provider: str) -> str:
    return f"{provider}:{MODELS[provider]}"


def has_key(provider: str) -> bool:
    return bool(os.environ.get(KEYS[provider]))


def make_weather_tool(calls: list[str]):
    @tool
    def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
        """Get current weather for a city."""
        calls.append(city)
        return WEATHER.format(unit=unit.upper(), city=city)

    return get_weather


def user(text: str) -> Message:
    return Message(role="user", parts=[TextPart(text)])


async def tool_loop(
    model: str, messages: list[Message], tools: list, max_steps: int = 5, **kw
) -> tuple[Response, list[Message]]:
    """Manual tool loop over `generate` so provider kwargs (e.g. reasoning) apply.

    Returns the final response and the full history including it.
    """
    msgs = list(messages)
    resp = await generate(model, msgs, tools=tools, **kw)
    for _ in range(max_steps):
        calls = [p for p in resp.message.parts if isinstance(p, ToolCall)]
        if not calls:
            break
        results = await execute_tool_calls(tools, calls)
        msgs += [resp.message, Message(role="user", parts=results)]
        resp = await generate(model, msgs, tools=tools, **kw)
    return resp, [*msgs, resp.message]
