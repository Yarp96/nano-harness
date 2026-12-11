"""`nh check`: does the agent load, and are its tools valid? Quick, no model calls."""

from __future__ import annotations

import json
import re

from nano_harness.evals.config import Config, load_agent
from nano_harness.providers import resolve
from nano_harness.tools import Tool

TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # what every provider accepts


def check_agent(config: Config) -> list[str]:
    """Problems that would make a bench fail; empty if the agent looks fine."""
    try:
        agent = load_agent(config)
    except Exception as exc:
        return [f"the agent doesn't load: {type(exc).__name__}: {exc}"]
    problems = []
    if isinstance(agent.model, str):
        try:
            resolve(agent.model)
        except Exception as exc:  # unknown provider, missing SDK or API key
            problems.append(f"model {agent.model!r}: {exc}")
    seen: set[str] = set()
    for t in agent.tools:
        if not isinstance(t, Tool):
            problems.append(f"{t!r} isn't a tool: decorate the function with @tool")
            continue
        if not TOOL_NAME.fullmatch(t.name):
            problems.append(
                f"tool {t.name!r}: use only letters, digits, _ and - (64 at most)"
            )
        if t.name in seen:
            problems.append(f"tool {t.name!r}: two tools have this name")
        seen.add(t.name)
        if not t.description.strip():
            problems.append(f"tool {t.name!r}: no description (add a docstring)")
        if t.parameters.get("type") != "object":
            problems.append(f"tool {t.name!r}: parameters must be a JSON object schema")
        try:
            json.dumps(t.parameters)
        except (TypeError, ValueError) as exc:
            problems.append(f"tool {t.name!r}: parameters aren't valid JSON: {exc}")
    return problems
