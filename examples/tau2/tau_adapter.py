"""Run a nano-harness agent on τ-bench, as a τ-bench agent.

τ-bench drives the conversation turn by turn and runs the tools itself, so each
turn is one model call with nano-harness's `generate()`: the conversation so far
in, the next reply or tool calls out. τ-bench calls agents from several threads;
every model call runs on one background event loop, which keeps nano-harness's
provider clients on a single loop.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.message import ToolCall as TauToolCall
from tau2.environment.toolkit import Tool as TauTool

from nano_harness import Agent, generate
from nano_harness.messages import Message, TextPart, ToolCall, ToolResult, Usage
from nano_harness.tools import Tool


@dataclass
class State:
    messages: list[Message] = field(default_factory=list)
    tool_names: dict[str, str] = field(default_factory=dict)  # call id -> tool
    usage: Usage = field(default_factory=Usage)


class NanoAgent(HalfDuplexAgent[State]):
    def __init__(
        self,
        tools: list[TauTool],
        domain_policy: str,
        agent: Agent,
        descriptions: dict[str, str],
        loop: asyncio.AbstractEventLoop | None = None,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.agent = agent
        self.system = (agent.system or "").replace("{policy}", domain_policy)
        self.nano_tools = [_convert_tool(t, descriptions) for t in tools]
        self.loop = loop  # where model calls run (default: a background loop)

    def get_init_state(self, message_history=None) -> State:
        state = State()
        for message in message_history or []:
            _add(state, message)
        return state

    def generate_next_message(self, message, state: State):
        _add(state, message)
        resp = _on_loop(
            self.loop,
            generate(
                self.agent.model,
                state.messages,
                system=self.system,
                tools=self.nano_tools,
                max_tokens=self.agent.max_tokens,
                temperature=self.agent.temperature,
                max_retries=self.agent.max_retries,
                **self.agent.options,
            ),
        )
        state.messages.append(resp.message)
        state.usage = state.usage + resp.usage
        usage.add(resp.usage)
        calls = [p for p in resp.message.parts if isinstance(p, ToolCall)]
        for call in calls:
            state.tool_names[call.id] = call.name
        reply = AssistantMessage(
            role="assistant",
            content=resp.text or None,
            tool_calls=[
                TauToolCall(
                    id=c.id, name=c.name, arguments=c.arguments, requestor="assistant"
                )
                for c in calls
            ]
            or None,
            usage={
                "prompt_tokens": resp.usage.input_tokens,
                "completion_tokens": resp.usage.output_tokens,
            },
            cost=_cost(self.agent.model, resp.usage),
        )
        return reply, state


class _Usage:
    """Tokens used by every NanoAgent in this process (thread-safe)."""

    def __init__(self):
        self.total = Usage()
        self._lock = threading.Lock()

    def add(self, more: Usage) -> None:
        with self._lock:
            self.total = self.total + more


usage = _Usage()


# --- Helpers ---


# USD per million tokens (input, output), for τ-bench's cost figures
PRICES = {"openai:gpt-6-luna": (0.10, 0.50)}


def _cost(model, used: Usage) -> float:
    price_in, price_out = PRICES.get(str(model), (0.0, 0.0))
    return (used.input_tokens * price_in + used.output_tokens * price_out) / 1e6


def _convert_tool(t: TauTool, descriptions: dict[str, str]) -> Tool:
    schema = t.openai_schema["function"]
    return Tool(
        name=schema["name"],
        description=descriptions.get(schema["name"], schema.get("description", "")),
        parameters=schema.get("parameters", {"type": "object", "properties": {}}),
        fn=_never_called,  # τ-bench runs the tools
    )


def _never_called(**kwargs):
    raise RuntimeError("τ-bench runs the tools, not nano-harness")


def _add(state: State, message) -> None:
    """Add a τ-bench message to the conversation, as nano-harness messages."""
    if isinstance(message, UserMessage):
        state.messages.append(
            Message(role="user", parts=[TextPart(message.content or "")])
        )
    elif isinstance(message, AssistantMessage):  # only in a prior history
        parts: list = [TextPart(message.content)] if message.content else []
        for c in message.tool_calls or []:
            parts.append(ToolCall(id=c.id, name=c.name, arguments=c.arguments))
            state.tool_names[c.id] = c.name
        state.messages.append(Message(role="assistant", parts=parts))
    elif isinstance(message, ToolMessage | MultiToolMessage):
        results = (
            message.tool_messages
            if isinstance(message, MultiToolMessage)
            else [message]
        )
        state.messages.append(
            Message(
                role="user",
                parts=[
                    ToolResult(
                        call_id=r.id,
                        name=state.tool_names.get(r.id, "tool"),
                        content=r.content or "",
                        is_error=r.error,
                    )
                    for r in results
                ],
            )
        )


_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _on_loop(loop: asyncio.AbstractEventLoop | None, coro):
    """Run a coroutine on `loop` (or a shared background one) and wait for it."""
    global _loop
    if loop is None:
        with _loop_lock:
            if _loop is None:
                _loop = asyncio.new_event_loop()
                threading.Thread(target=_loop.run_forever, daemon=True).start()
        loop = _loop
    return asyncio.run_coroutine_threadsafe(coro, loop).result()
