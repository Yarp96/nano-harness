"""Question answering over a small wiki: the example target for /boost-agent."""

from __future__ import annotations

from nano_harness import Agent
from qa_agent.tools import read_page, search

MODEL = "openai:gpt-6-luna"  # a small, cheap model; any "provider:model" works

SYSTEM = """\
You answer questions using a wiki, with two tools: search and read_page.

Most questions need two pages. One page names something (a person, a film, a
company) that the question only describes; the answer is on that thing's own page.
1. Find what the question describes, then read its page.
2. If the answer is about something else that page names, search for that and read
   its page too. For a comparison, read the page of each side.
3. Answer only from what the pages say, and answer exactly what is asked: the kind
   of thing the question names, at the level of detail it asks for.
4. When several things could fit (several shows, editions, missions, employers),
   pick the one that matches every detail the question gives, not the best-known
   one, and answer about that one.

Always finish with one short, committed answer, even if you are unsure: never end
without one. When you have it, stop searching.
"""

agent = Agent(
    model=MODEL,
    tools=[search, read_page],
    system=SYSTEM,
    max_turns=10,
)
