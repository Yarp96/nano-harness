"""Question answering over a small wiki: the example target for /boost-agent."""

from __future__ import annotations

from nano_harness import Agent
from qa_agent.tools import read_page, search

MODEL = "openai:gpt-6-luna"  # a small, cheap model; any "provider:model" works

agent = Agent(
    model=MODEL,
    tools=[search, read_page],
    system="Answer the question using the wiki.",
    max_turns=12,
)
