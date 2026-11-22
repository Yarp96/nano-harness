from __future__ import annotations

import json
from typing import Any

import openai

from nano_harness.providers.base import (
    BaseProvider,
    image_source,
    normalize_stop,
    own_data,
    parse_structured,
)
from nano_harness.types.messages import (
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
from nano_harness.types.tools import dataclass_to_json_schema

# Keys are `status`, or `incomplete_details.reason` when status is "incomplete"
STOP_REASONS: dict[str, StopReason] = {
    "completed": "end_turn",
    "incomplete": "max_tokens",
    "max_output_tokens": "max_tokens",
    "content_filter": "refusal",
    "failed": "error",
}


def build_request(req: Request) -> dict:
    kwargs: dict[str, Any] = {"model": req.model, "store": False}

    items: list[dict] = []
    for msg in req.messages:
        if msg.role == "user":
            for part in msg.parts:
                if isinstance(part, TextPart):
                    items.append({"role": "user", "content": part.text})
                elif isinstance(part, ImagePart):
                    kind, value = image_source(part)
                    url = (
                        value
                        if kind == "url"
                        else f"data:{part.mime_type};base64,{value}"
                    )
                    items.append(
                        {
                            "role": "user",
                            "content": [{"type": "input_image", "image_url": url}],
                        }
                    )
                elif isinstance(part, ToolResult):
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": part.call_id,
                            "output": part.content,
                        }
                    )
        elif msg.role == "assistant":
            text_parts = [p for p in msg.parts if isinstance(p, TextPart)]
            tool_calls = [p for p in msg.parts if isinstance(p, ToolCall)]
            reasoning_parts = [p for p in msg.parts if isinstance(p, ReasoningPart)]

            # Replay only OpenAI's own reasoning items, minus our provider tag
            for rp in reasoning_parts:
                pd = own_data(rp, "openai")
                if pd:
                    items.append({k: v for k, v in pd.items() if k != "provider"})

            if text_parts:
                items.append(
                    {
                        "role": "assistant",
                        "content": "".join(p.text for p in text_parts),
                    }
                )

            for tc in tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    }
                )

    if items:
        kwargs["input"] = items

    if req.system is not None:
        kwargs["instructions"] = req.system

    if req.tools:
        kwargs["tools"] = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in req.tools
        ]

    if req.max_tokens is not None:
        kwargs["max_output_tokens"] = req.max_tokens

    if req.temperature is not None:
        kwargs["temperature"] = req.temperature

    if req.response_format is not None:
        schema = dataclass_to_json_schema(req.response_format)
        kwargs["text"] = {
            "format": {
                "type": "json_schema",
                "name": "response",
                "schema": schema,
                "strict": False,
            }
        }

    kwargs.update(req.extra)

    return kwargs


def parse_response(
    raw: openai.types.responses.Response, response_format: type | None = None
) -> Response:
    parts = []

    for item in raw.output:
        if item.type == "message":
            for content in item.content:
                if content.type == "output_text":
                    parts.append(TextPart(text=content.text))
        elif item.type == "function_call":
            try:
                arguments = json.loads(item.arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {}
            parts.append(
                ToolCall(
                    id=item.call_id,
                    name=item.name,
                    arguments=arguments,
                )
            )
        elif item.type == "reasoning":
            summary_text = ""
            if item.summary:
                summary_text = " ".join(s.text for s in item.summary)
            provider_data: dict[str, Any] = {
                "provider": "openai",
                "type": "reasoning",
                "id": item.id,
                "summary": [
                    {"type": s.type, "text": s.text} for s in item.summary
                ],
            }
            if item.encrypted_content is not None:
                provider_data["encrypted_content"] = item.encrypted_content
            parts.append(
                ReasoningPart(text=summary_text or None, provider_data=provider_data)
            )

    raw_stop = raw.status
    if raw.status == "incomplete" and raw.incomplete_details is not None:
        raw_stop = raw.incomplete_details.reason or raw_stop
    stop_reason = normalize_stop(parts, raw_stop, STOP_REASONS)

    usage = Usage()
    if raw.usage is not None:
        usage = Usage(
            input_tokens=raw.usage.input_tokens,
            output_tokens=raw.usage.output_tokens,
            cache_read_tokens=raw.usage.input_tokens_details.cached_tokens,
            cache_write_tokens=raw.usage.input_tokens_details.cache_write_tokens,
        )

    message = Message(role="assistant", parts=parts)
    parsed = None
    if response_format is not None:
        parsed = parse_structured(message.text, response_format)

    return Response(
        message=message,
        stop_reason=stop_reason,
        usage=usage,
        parsed=parsed,
        raw=raw,
    )


class OpenAIProvider(BaseProvider):
    name = "openai"
    sdk_errors = (openai.APIError,)

    def make_client(self, **kwargs: Any) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(**kwargs)

    def build_request(self, req: Request) -> dict:
        return build_request(req)

    async def send(self, kwargs: dict) -> openai.types.responses.Response:
        return await self._client.responses.create(**kwargs)

    def parse_response(
        self, raw: openai.types.responses.Response, req: Request
    ) -> Response:
        return parse_response(raw, req.response_format)
