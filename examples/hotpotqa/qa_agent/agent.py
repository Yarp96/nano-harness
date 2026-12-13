"""Question answering over a small wiki: the example target for /boost-agent."""

from __future__ import annotations

from dataclasses import replace

from nano_harness import Agent, generate
from nano_harness.events import Final
from nano_harness.messages import Message, TextPart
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
4. Read the page of each person, work, place or group the question names, even
   when another page already seems to answer: it confirms the link between them.
5. For a comparison (older, more, further, first), write each side's value as its
   page states it, then compare the two values; answer with the side the comparison
   picks.

Always finish with one short, committed answer, even if you are unsure: never end
without one. When you have it, stop searching.
"""

OUT_OF_TURNS = (
    "You are out of tool calls. Give your final answer now, from what you found:"
    " one short, committed answer."
)


class AlwaysAnswersAgent(Agent):
    """At the turn limit, takes one more turn without tools to answer from what it
    found, instead of ending with no answer."""

    async def iter(self, input):
        async for event in super().iter(input):
            if isinstance(event, Final) and event.result.stop_reason == "max_turns":
                event = Final(result=await _final_answer(self, event.result))
            yield event


agent = AlwaysAnswersAgent(
    model=MODEL,
    tools=[search, read_page],
    system=SYSTEM,
    max_turns=10,
)


async def _final_answer(agent, result):
    history = [
        *result.history,
        Message(role="user", parts=[TextPart(text=OUT_OF_TURNS)]),
    ]
    resp = await generate(
        agent.model,
        history,
        system=agent.system,
        max_retries=agent.max_retries,
        **agent.options,
    )
    return replace(
        result,
        message=resp.message,
        history=[*history, resp.message],
        usage=result.usage + resp.usage,
    )
