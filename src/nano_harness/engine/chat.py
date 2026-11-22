from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from nano_harness.engine.tracing import emit, span
from nano_harness.types.events import Event, Final
from nano_harness.types.messages import Message, RunResult, TextPart

if TYPE_CHECKING:
    from nano_harness.engine.loop import Agent


class Chat:
    """One conversation with an agent. Keeps the history between messages.

    Create with `agent.chat()`. The agent itself stays stateless, so one agent
    can serve many chats at once.
    """

    def __init__(self, agent: Agent):
        self.agent = agent
        self.id = uuid.uuid4().hex[:8]
        self.history: list[Message] = []

    async def stream(self, text: str) -> AsyncIterator[Event]:
        """Send a message and yield the agent's events as they happen."""
        messages = [*self.history, Message(role="user", parts=[TextPart(text)])]
        final: Final | None = None
        async with span("chat"):
            emit("chat_message", chat_id=self.id, text=text)
            async for event in self.agent.iter(messages):
                if isinstance(event, Final):
                    final = event
                else:
                    yield event
        # Yield Final after the span closes, so stopping here leaves no span open
        if final is not None:
            self.history = final.result.history  # only commit a finished run
            yield final

    async def send(self, text: str) -> RunResult:
        """Send a message and return the agent's result."""
        result: RunResult | None = None
        async for event in self.stream(text):  # consume fully; see stream()
            if isinstance(event, Final):
                result = event.result
        if result is None:
            raise RuntimeError("Agent loop ended without a Final event")
        return result
