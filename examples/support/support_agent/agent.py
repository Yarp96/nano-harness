"""Customer support agent for Acme Gadgets: the example target for /boost-agent."""

from __future__ import annotations

from pathlib import Path

from nano_harness import Agent
from support_agent.tools import issue_refund, lookup_order, search_faq

MODEL = "openai:gpt-6-luna"  # a small, cheap model; any "provider:model" works

agent = Agent(
    model=MODEL,
    tools=[lookup_order, issue_refund, search_faq],
    system=(Path(__file__).parent / "system.md").read_text(encoding="utf-8"),
    max_turns=6,
)
