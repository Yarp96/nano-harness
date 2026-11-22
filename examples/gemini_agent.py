"""Gemini agent example: a regular agent loop with a single tool.

Run (loads GEMINI_API_KEY from .env):
    uv run --extra google --env-file .env python examples/gemini_agent.py
    uv run --extra google --env-file .env python examples/gemini_agent.py gemini-4-carbon
"""

from __future__ import annotations

import asyncio
import sys
from typing import Literal

from nano_harness import Agent, tool

MODEL = f"google:{sys.argv[1] if len(sys.argv) > 1 else 'gemini-4-hydrogen'}"


@tool
def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Get current weather for a city."""
    temps = {"montreal": 4, "paris": 12, "tokyo": 18}
    t = temps.get(city.lower(), 20)
    if unit == "f":
        t = round(t * 9 / 5 + 32)
    return f"{t}°{unit.upper()} and cloudy in {city}"


async def main() -> None:
    print(f"Model: {MODEL}\n")

    agent = Agent(
        model=MODEL,
        tools=[get_weather],
        system="Be brief. Use tools when needed.",
        max_turns=5,
    )
    result = await agent.run("What's the weather in Montreal, in Fahrenheit?")
    print(result.text)
    print(f"stop_reason={result.stop_reason} turns={result.turns_used}")
    print(result.usage)


if __name__ == "__main__":
    asyncio.run(main())
