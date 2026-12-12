"""Question answering over a small wiki: the example target for /boost-agent."""

from __future__ import annotations

from dataclasses import replace

from nano_harness import Agent, generate
from nano_harness.events import Final
from nano_harness.messages import Message, TextPart
from qa_agent.tools import read_page, search

MODEL = "openai:gpt-6-luna"  # a small, cheap model; any "provider:model" works

SYSTEM = """\
Answer the question using the wiki. Questions usually need facts from two pages:
either a chain (find the first entity, then the fact about the entity it leads to)
or a comparison of two things.

How to work:
1. Split the question into its steps. For a chain, find and read the first page,
   take the name it gives you, then search for and read that page too. For a
   comparison, read the page of each thing compared.
2. Read the pages (read_page) rather than relying on search snippets, and keep
   going until you have read the page that states the final fact.
3. Answer only from what the pages you read say, not from memory. Answer exactly
   what was asked: the last step of the chain, not an intermediate one.
4. Before answering, check every description in the question against a page you
   read. When the question describes the answer ("which American rock band...",
   "what aerospace company..."), read the answer's own page to confirm it fits.
   When it describes an entity along the way, read that entity's page too.

Give one short, committed answer first (a name, date, number, yes/no), then one
sentence on which pages support it. Never hedge between several answers."""

OUT_OF_TURNS = (
    "You are out of tool calls. Give your final answer now, from the pages you "
    "have read: one short, committed answer, then one sentence on which pages "
    "support it."
)


class AlwaysAnswersAgent(Agent):
    """An Agent that, when it hits max_turns, takes one more turn without tools to
    answer from what it found, instead of ending with no answer."""

    async def iter(self, input):
        async for event in super().iter(input):
            if isinstance(event, Final) and event.result.stop_reason == "max_turns":
                event = Final(result=await _final_answer(self, event.result))
            yield event

agent = AlwaysAnswersAgent(
    model=MODEL,
    tools=[search, read_page],
    system=SYSTEM,
    max_turns=12,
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
