"""The shared message format used for every provider, and its JSON form."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class Message:
    role: Literal["user", "assistant"]
    parts: list[Part] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))


# --- Message parts ---
# `provider_data` holds provider-specific data (e.g. reasoning signatures) that
# must be sent back unchanged to the provider that produced it.


@dataclass
class TextPart:
    text: str
    provider_data: dict | None = None


@dataclass
class ImagePart:
    data: bytes | None = None
    url: str | None = None
    mime_type: str = "image/png"
    provider_data: dict | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    provider_data: dict | None = None


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False
    provider_data: dict | None = None


@dataclass
class ReasoningPart:
    text: str | None = None
    provider_data: dict | None = None


Part = TextPart | ImagePart | ToolCall | ToolResult | ReasoningPart


# --- Requests and results ---


@dataclass
class Request:
    model: str
    messages: list[Message] = field(default_factory=list)
    system: str | None = None
    tools: list = field(default_factory=list)
    max_tokens: int | None = None
    temperature: float | None = None
    response_format: type | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Usage:
    """Token counts. Same meaning for every provider:
    input_tokens includes cached tokens; output_tokens includes reasoning tokens."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "error", "other"]


@dataclass
class Response:
    message: Message
    stop_reason: StopReason | None = None
    usage: Usage = field(default_factory=Usage)
    parsed: Any = None
    raw: Any = None

    @property
    def text(self) -> str:
        return self.message.text


@dataclass
class RunResult:
    message: Message
    history: list[Message] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    parsed: Any = None
    stop_reason: Literal[
        "end_turn", "max_turns", "token_budget", "max_tokens", "refusal", "error"
    ] = "end_turn"
    turns_used: int = 0

    @property
    def text(self) -> str:
        return self.message.text

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Every tool call the model made during the run, in order."""
        return [p for m in self.history for p in m.parts if isinstance(p, ToolCall)]

    @property
    def tool_results(self) -> list[ToolResult]:
        """Every tool result sent back to the model, in order."""
        return [p for m in self.history for p in m.parts if isinstance(p, ToolResult)]


def transcript(messages: list[Message], limit: int | None = None) -> str:
    """A readable text version of a conversation, e.g. for an LLM judge or a report:

        user: where is my order A-1003?
        assistant → lookup_order(order_id='A-1003')
        tool lookup_order: {"status": "in transit"}
        assistant: It's in transit and arrives Friday.

    Reasoning is left out. `limit` shortens each entry to that many characters.
    """
    lines = []
    for m in messages:
        for p in m.parts:
            if isinstance(p, TextPart):
                line = f"{m.role}: {p.text}"
            elif isinstance(p, ToolCall):
                args = ", ".join(f"{k}={v!r}" for k, v in p.arguments.items())
                line = f"assistant → {p.name}({args})"
            elif isinstance(p, ToolResult):
                error = " (error)" if p.is_error else ""
                line = f"tool {p.name}{error}: {p.content}"
            elif isinstance(p, ImagePart):
                line = f"{m.role}: [image]"
            else:
                continue
            if limit is not None and len(line) > limit:
                line = line[: limit - 1] + "…"
            lines.append(line)
    return "\n".join(lines)


# --- JSON-safe (de)serialization of conversation history ---


# JSON "type" name <-> part class
_PART_TYPES: dict[str, type] = {
    "text": TextPart,
    "image": ImagePart,
    "tool_call": ToolCall,
    "tool_result": ToolResult,
    "reasoning": ReasoningPart,
}
_PART_NAMES = {cls: name for name, cls in _PART_TYPES.items()}


def dump_messages(messages: list[Message]) -> list[dict]:
    """Messages → plain JSON-safe dicts (e.g. to `json.dump` a chat history).

    Bytes (images, Gemini thought signatures) become {"$bytes": "<base64>"}.
    """
    return [
        {
            "role": m.role,
            "parts": [
                {"type": _PART_NAMES[type(p)], **_encode(asdict(p))} for p in m.parts
            ],
        }
        for m in messages
    ]


def load_messages(data: list[dict]) -> list[Message]:
    """Inverse of `dump_messages`."""
    return [
        Message(
            role=m["role"],
            parts=[
                _PART_TYPES[p["type"]](
                    **_decode({k: v for k, v in p.items() if k != "type"})
                )
                for p in m["parts"]
            ],
        )
        for m in data
    ]


# --- Helpers ---


def _encode(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"$bytes"}:
            return base64.b64decode(value["$bytes"])
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value
