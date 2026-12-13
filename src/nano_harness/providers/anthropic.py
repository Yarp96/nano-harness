from __future__ import annotations

from typing import Any

import anthropic

from nano_harness.messages import (
    ImagePart,
    Message,
    ReasoningPart,
    Request,
    Response,
    StopReason,
    TextPart,
    ToolCall,
    ToolResult,
    Usage,
)
from nano_harness.providers.base import (
    BaseProvider,
    image_source,
    normalize_stop,
    own_data,
)
from nano_harness.tools import dataclass_to_json_schema

STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "refusal": "refusal",
}


def build_request(req: Request) -> dict:
    """Convert a nano-harness Request to Anthropic API kwargs."""
    messages: list[dict] = []
    for msg in req.messages:
        content: list[dict] = []
        # Tool results must come first in content (Anthropic requirement)
        tool_results = [p for p in msg.parts if isinstance(p, ToolResult)]
        # Reasoning from other providers can't be replayed here; drop it
        other_parts = [
            p
            for p in msg.parts
            if not isinstance(p, ToolResult)
            and (not isinstance(p, ReasoningPart) or own_data(p, "anthropic"))
        ]
        for part in tool_results:
            content.append(_convert_part(part))
        for part in other_parts:
            content.append(_convert_part(part))
        messages.append({"role": msg.role, "content": content})

    kwargs: dict[str, Any] = {
        "model": req.model,
        "messages": messages,
        "max_tokens": req.max_tokens if req.max_tokens is not None else 4096,
    }

    if req.system is not None:
        kwargs["system"] = req.system

    if req.temperature is not None:
        kwargs["temperature"] = req.temperature

    # Build tool definitions
    tools: list[dict] = []
    for t in req.tools:
        tools.append(
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
        )

    if tools:
        kwargs["tools"] = tools

    # Native structured output
    extra = dict(req.extra)
    if req.response_format is not None:
        # Anthropic requires additionalProperties: false on the schema object
        schema = {
            **dataclass_to_json_schema(req.response_format),
            "additionalProperties": False,
        }
        kwargs["output_config"] = {
            **extra.pop("output_config", {}),
            "format": {"type": "json_schema", "schema": schema},
        }

    # Pass through any extra kwargs
    kwargs.update(extra)

    return kwargs


def parse_response(raw: anthropic.types.Message) -> Response:
    """Convert an Anthropic Message response to a nano-harness Response."""
    parts: list[TextPart | ToolCall | ReasoningPart] = []

    for block in raw.content:
        if block.type == "text":
            parts.append(TextPart(text=block.text))
        elif block.type == "tool_use":
            parts.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input if isinstance(block.input, dict) else {},
                )
            )
        elif block.type == "thinking":
            parts.append(
                ReasoningPart(
                    text=block.thinking,
                    provider_data={
                        "provider": "anthropic",
                        "type": "thinking",
                        "signature": block.signature,
                    },
                )
            )
        elif block.type == "redacted_thinking":
            parts.append(
                ReasoningPart(
                    text=None,
                    provider_data={
                        "provider": "anthropic",
                        "type": "redacted_thinking",
                        "data": block.data,
                    },
                )
            )

    # Anthropic's input_tokens excludes cache reads/writes; add them back
    cache_read = raw.usage.cache_read_input_tokens or 0
    cache_write = raw.usage.cache_creation_input_tokens or 0
    usage = Usage(
        input_tokens=raw.usage.input_tokens + cache_read + cache_write,
        output_tokens=raw.usage.output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )

    message = Message(role="assistant", parts=parts)

    return Response(
        message=message,
        stop_reason=normalize_stop(parts, raw.stop_reason, STOP_REASONS),
        usage=usage,
        raw=raw,
    )


class AnthropicProvider(BaseProvider):
    name = "anthropic"
    sdk_errors = (anthropic.APIError,)
    build_request = staticmethod(build_request)
    parse_response = staticmethod(parse_response)

    def make_client(self, **kwargs: Any) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(**kwargs)

    async def send(self, kwargs: dict) -> anthropic.types.Message:
        return await self._client.messages.create(**kwargs)


# --- Helpers ---


def _convert_part(
    part: TextPart | ImagePart | ToolCall | ToolResult | ReasoningPart,
) -> dict:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, ImagePart):
        kind, value = image_source(part)
        source = (
            {"type": "url", "url": value}
            if kind == "url"
            else {"type": "base64", "media_type": part.mime_type, "data": value}
        )
        return {"type": "image", "source": source}
    if isinstance(part, ToolCall):
        return {
            "type": "tool_use",
            "id": part.id,
            "name": part.name,
            "input": part.arguments,
        }
    if isinstance(part, ToolResult):
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": part.call_id,
            "content": part.content,
        }
        if part.is_error:
            block["is_error"] = True
        return block
    if isinstance(part, ReasoningPart):
        pd = part.provider_data or {}
        if pd.get("type") == "redacted_thinking":
            return {"type": "redacted_thinking", "data": pd["data"]}
        return {
            "type": "thinking",
            "thinking": part.text or "",
            "signature": pd.get("signature", ""),
        }
    raise ValueError(f"Unsupported part type: {type(part)}")
