from __future__ import annotations

from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from nano_harness.providers.base import (
    BaseProvider,
    image_source,
    normalize_stop,
    own_data,
    parse_structured,
)
from nano_harness.types.errors import AuthError, HarnessError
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

STOP_REASONS: dict[str, StopReason] = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "RECITATION": "refusal",
    "BLOCKLIST": "refusal",
    "PROHIBITED_CONTENT": "refusal",
    "SPII": "refusal",
    "MALFORMED_FUNCTION_CALL": "error",
}


def _with_signature(d: dict, part: TextPart | ToolCall) -> dict:
    sig = (own_data(part, "google") or {}).get("thought_signature")
    if sig:
        d["thought_signature"] = sig
    return d


def _convert_part(
    part: TextPart | ImagePart | ToolCall | ToolResult | ReasoningPart,
) -> dict:
    if isinstance(part, TextPart):
        return _with_signature({"text": part.text}, part)
    if isinstance(part, ImagePart):
        kind, value = image_source(part)
        if kind == "url":
            return {"file_data": {"file_uri": value, "mime_type": part.mime_type}}
        return {"inline_data": {"mime_type": part.mime_type, "data": part.data}}
    if isinstance(part, ToolCall):
        return _with_signature(
            {
                "function_call": {
                    "id": part.id,
                    "name": part.name,
                    "args": part.arguments,
                }
            },
            part,
        )
    if isinstance(part, ToolResult):
        return {
            "function_response": {
                "id": part.call_id,
                "name": part.name,
                "response": {"result": part.content},
            }
        }
    if isinstance(part, ReasoningPart):
        d: dict[str, Any] = {"thought": True}
        if part.text is not None:
            d["text"] = part.text
        pd = part.provider_data or {}
        if pd.get("thought_signature"):
            d["thought_signature"] = pd["thought_signature"]
        return d
    raise ValueError(f"Unsupported part type: {type(part)}")


def build_request(req: Request) -> dict:
    """Convert a nano-harness Request to google-genai generate_content kwargs."""
    contents: list[dict] = []
    for msg in req.messages:
        role = "model" if msg.role == "assistant" else "user"
        # Reasoning from other providers can't be replayed here; drop it
        parts = [
            _convert_part(p)
            for p in msg.parts
            if not isinstance(p, ReasoningPart) or own_data(p, "google")
        ]
        contents.append({"role": role, "parts": parts})

    config: dict[str, Any] = {}

    if req.system is not None:
        config["system_instruction"] = req.system

    if req.max_tokens is not None:
        config["max_output_tokens"] = req.max_tokens

    if req.temperature is not None:
        config["temperature"] = req.temperature

    # Build tool definitions
    if req.tools:
        declarations = []
        for t in req.tools:
            declarations.append({
                "name": t.name,
                "description": t.description,
                "parameters_json_schema": t.parameters,
            })
        config["tools"] = [{"function_declarations": declarations}]

    # Structured output
    if req.response_format is not None:
        schema = dataclass_to_json_schema(req.response_format)
        config["response_mime_type"] = "application/json"
        config["response_json_schema"] = schema

    # Pass through extra into config
    config.update(req.extra)

    kwargs: dict[str, Any] = {
        "model": req.model,
        "contents": contents,
    }
    if config:
        kwargs["config"] = config

    return kwargs


def parse_response(
    raw: genai_types.GenerateContentResponse,
    response_format: type | None = None,
) -> Response:
    """Convert a google-genai GenerateContentResponse to a nano-harness Response."""
    parts: list[TextPart | ToolCall | ReasoningPart] = []

    candidate = raw.candidates[0] if raw.candidates else None
    if candidate and candidate.content and candidate.content.parts:
        for p in candidate.content.parts:
            sig_data = (
                {"provider": "google", "thought_signature": p.thought_signature}
                if p.thought_signature is not None
                else None
            )
            if p.thought:
                pd: dict[str, Any] = {"provider": "google", "thought": True}
                if p.thought_signature is not None:
                    pd["thought_signature"] = p.thought_signature
                parts.append(ReasoningPart(text=p.text, provider_data=pd))
            elif p.function_call is not None:
                fc = p.function_call
                parts.append(
                    ToolCall(
                        id=fc.id or "",
                        name=fc.name or "",
                        arguments=dict(fc.args) if fc.args else {},
                        provider_data=sig_data,
                    )
                )
            elif p.text is not None:
                parts.append(TextPart(text=p.text, provider_data=sig_data))

    # FinishReason is a str enum; .value is the API name, e.g. "MAX_TOKENS"
    fr = candidate.finish_reason if candidate else None
    raw_stop = getattr(fr, "value", fr) or "STOP"
    stop_reason = normalize_stop(parts, raw_stop, STOP_REASONS)

    # Usage (thinking tokens are reported separately; count them as output)
    usage = Usage()
    um = raw.usage_metadata
    if um:
        usage = Usage(
            input_tokens=um.prompt_token_count or 0,
            output_tokens=(um.candidates_token_count or 0)
            + (um.thoughts_token_count or 0),
            cache_read_tokens=um.cached_content_token_count or 0,
        )

    # Structured output parsing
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


class GoogleProvider(BaseProvider):
    name = "google"
    sdk_errors = (genai_errors.APIError,)

    def make_client(self, **kwargs: Any) -> genai.Client:
        return genai.Client(**kwargs)

    async def aclose(self) -> None:
        await self._client.aio.aclose()

    def map_error(self, exc: Exception) -> HarnessError:
        # Gemini reports a bad key as 400 INVALID_ARGUMENT, not 401
        if "API_KEY_INVALID" in str(exc):
            return AuthError(str(exc))
        return super().map_error(exc)

    def build_request(self, req: Request) -> dict:
        return build_request(req)

    async def send(self, kwargs: dict) -> genai_types.GenerateContentResponse:
        return await self._client.aio.models.generate_content(**kwargs)

    def parse_response(
        self, raw: genai_types.GenerateContentResponse, req: Request
    ) -> Response:
        return parse_response(raw, req.response_format)
