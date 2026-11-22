"""Terminal chat with an agent: live pretty traces, saved as JSONL.

Run (loads API keys from .env):
    uv run --all-extras --env-file .env python examples/chat.py

Change MODEL below to use another provider, e.g. "openai:gpt-6-luna".
Traces are saved to traces/<chat-id>.jsonl. Empty line or Ctrl+C to quit.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Literal

from nano_harness import Agent, providers, tool, tracing

MODEL = "openai:gpt-6-luna"


# ANSI styles, only when printing to a real terminal
COLOR = sys.stdout.isatty()
if COLOR and os.name == "nt":
    os.system("")  # enables ANSI escape codes in the Windows console
BOLD, DIM, CYAN, GREEN, RESET = (
    ("\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[0m") if COLOR else ("",) * 5
)


@tool
def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Get current weather for a city."""
    temps = {"montreal": 4, "paris": 12, "tokyo": 18}
    t = temps.get(city.lower(), 20)
    if unit == "f":
        t = round(t * 9 / 5 + 32)
    return f"{t}°{unit.upper()} and cloudy in {city}"


async def main() -> None:
    agent = Agent(
        model=MODEL,
        tools=[get_weather],
        system="Be brief. Use tools when needed.",
        options={"reasoning": {"effort": "high", "summary": "auto"}},
    )
    chat = agent.chat()

    path = Path("traces") / f"{chat.id}.jsonl"
    path.parent.mkdir(exist_ok=True)
    jsonl = tracing.JSONLTracer(str(path))
    tracing.set_tracer(tracing.PrettyTracer(), jsonl)

    print(f"{BOLD}{MODEL}{RESET}")
    print(f"{DIM}chat {chat.id} · trace → {path} · empty line to quit{RESET}\n")
    prompt = f"{BOLD}{CYAN}you >{RESET} "
    try:
        while text := (await asyncio.to_thread(input, prompt)).strip():
            result = await chat.send(text)
            print(f"\n{BOLD}{GREEN}bot >{RESET}")
            print(render(result.text) + "\n")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        jsonl.close()
        await providers.aclose()


# --- Terminal display helpers ---

def render(text: str) -> str:
    """Light markdown for the terminal: **bold**, # headings, bullets; indented."""
    lines = []
    for line in text.strip().splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("- ", "* ")):
            line = " " * (len(line) - len(stripped)) + "• " + stripped[2:]
        elif stripped.startswith("#"):
            line = BOLD + stripped.lstrip("# ") + RESET
        lines.append(re.sub(r"\*\*(.+?)\*\*", rf"{BOLD}\1{RESET}", line))
    return "\n".join("  " + line for line in lines)


if __name__ == "__main__":
    asyncio.run(main())
