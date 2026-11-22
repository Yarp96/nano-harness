from __future__ import annotations

from dataclasses import dataclass, field

from nano_harness.providers.base import parse_structured
from nano_harness.types.messages import (
    Message,
    Request,
    Response,
    TextPart,
    ToolCall,
    Usage,
)


@dataclass
class FakeProvider:
    """Scripted provider for testing. Returns responses from a queue."""

    name: str = "fake"
    responses: list[Response] = field(default_factory=list)
    requests: list[Request] = field(default_factory=list)
    _index: int = field(default=0, repr=False)

    async def complete(self, req: Request) -> Response:
        self.requests.append(req)
        if self._index >= len(self.responses):
            raise RuntimeError("FakeProvider: no more scripted responses")
        resp = self.responses[self._index]
        self._index += 1

        # Handle structured output: if response_format is set and the response
        # has text, parse it into the dataclass
        if req.response_format is not None and resp.parsed is None:
            resp.parsed = parse_structured(resp.message.text, req.response_format)

        return resp


def make_response(
    text: str | None = None,
    tool_calls: list[ToolCall] | None = None,
    usage: Usage | None = None,
    stop_reason: str | None = "end_turn",
    parsed: object = None,
) -> Response:
    """Helper to build a Response for scripting FakeProvider."""
    parts = []
    if text is not None:
        parts.append(TextPart(text=text))
    if tool_calls:
        parts.extend(tool_calls)
    return Response(
        message=Message(role="assistant", parts=parts),
        stop_reason=stop_reason,
        usage=usage or Usage(input_tokens=10, output_tokens=5),
        parsed=parsed,
    )
