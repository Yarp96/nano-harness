from __future__ import annotations

import json
from dataclasses import dataclass
from unittest.mock import AsyncMock, patch

import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from nano_harness.errors import (
    AuthError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from nano_harness.messages import (
    Message,
    ReasoningPart,
    Request,
    TextPart,
    ToolCall,
    ToolResult,
    Usage,
)
from nano_harness.providers.google import (
    GoogleProvider,
    build_request,
    parse_response,
)
from nano_harness.tools import Tool, parse_structured

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response(
    parts: list[genai_types.Part] | None = None,
    finish_reason: str | None = "STOP",
    prompt_tokens: int = 10,
    candidates_tokens: int = 5,
    cached_tokens: int | None = None,
) -> genai_types.GenerateContentResponse:
    content = genai_types.Content(role="model", parts=parts or [])
    candidate = genai_types.Candidate(
        content=content,
        finish_reason=finish_reason,
    )
    usage = genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt_tokens,
        candidates_token_count=candidates_tokens,
        cached_content_token_count=cached_tokens,
        total_token_count=prompt_tokens + candidates_tokens,
    )
    return genai_types.GenerateContentResponse(
        candidates=[candidate],
        usage_metadata=usage,
    )


@dataclass
class City:
    name: str
    population: int


# ---------------------------------------------------------------------------
# build_request tests
# ---------------------------------------------------------------------------


def test_build_request_simple():
    req = Request(
        model="gemini-2.5-flash",
        messages=[Message(role="user", parts=[TextPart("Hello")])],
    )
    kwargs = build_request(req)
    assert kwargs["model"] == "gemini-2.5-flash"
    assert len(kwargs["contents"]) == 1
    assert kwargs["contents"][0]["role"] == "user"
    assert kwargs["contents"][0]["parts"] == [{"text": "Hello"}]


def test_build_request_with_system():
    req = Request(
        model="gemini-2.5-flash",
        messages=[Message(role="user", parts=[TextPart("Hi")])],
        system="You are helpful.",
    )
    kwargs = build_request(req)
    assert kwargs["config"]["system_instruction"] == "You are helpful."


def test_build_request_assistant_role():
    req = Request(
        model="gemini-2.5-flash",
        messages=[
            Message(role="assistant", parts=[TextPart("I am the assistant")]),
        ],
    )
    kwargs = build_request(req)
    assert kwargs["contents"][0]["role"] == "model"


def test_build_request_with_tools():
    t = Tool(
        name="get_weather",
        description="Get the weather",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        fn=lambda city: city,
    )
    req = Request(
        model="gemini-2.5-flash",
        messages=[Message(role="user", parts=[TextPart("weather?")])],
        tools=[t],
    )
    kwargs = build_request(req)
    tools = kwargs["config"]["tools"]
    assert len(tools) == 1
    decls = tools[0]["function_declarations"]
    assert len(decls) == 1
    assert decls[0]["name"] == "get_weather"
    assert decls[0]["description"] == "Get the weather"
    assert decls[0]["parameters_json_schema"]["required"] == ["city"]


def test_build_request_tool_call_roundtrip():
    req = Request(
        model="gemini-2.5-flash",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ToolCall(
                        id="fc_1",
                        name="search",
                        arguments={"query": "hello"},
                    )
                ],
            ),
        ],
    )
    kwargs = build_request(req)
    part = kwargs["contents"][0]["parts"][0]
    assert part["function_call"]["id"] == "fc_1"
    assert part["function_call"]["name"] == "search"
    assert part["function_call"]["args"] == {"query": "hello"}


def test_build_request_tool_result_roundtrip():
    req = Request(
        model="gemini-2.5-flash",
        messages=[
            Message(
                role="user",
                parts=[
                    ToolResult(
                        call_id="fc_1",
                        name="search",
                        content="found it",
                    )
                ],
            ),
        ],
    )
    kwargs = build_request(req)
    part = kwargs["contents"][0]["parts"][0]
    assert part["function_response"]["id"] == "fc_1"
    assert part["function_response"]["name"] == "search"
    assert part["function_response"]["response"] == {"result": "found it"}


def test_build_request_structured_output():
    req = Request(
        model="gemini-2.5-flash",
        messages=[Message(role="user", parts=[TextPart("city?")])],
        response_format=City,
    )
    kwargs = build_request(req)
    config = kwargs["config"]
    assert config["response_mime_type"] == "application/json"
    assert "properties" in config["response_json_schema"]


def test_build_request_max_tokens_temperature():
    req = Request(
        model="gemini-2.5-flash",
        messages=[],
        max_tokens=500,
        temperature=0.7,
    )
    kwargs = build_request(req)
    assert kwargs["config"]["max_output_tokens"] == 500
    assert kwargs["config"]["temperature"] == 0.7


def test_build_request_extra_passthrough():
    req = Request(
        model="gemini-2.5-flash",
        messages=[],
        extra={"thinking_config": {"thinking_budget": 1024}},
    )
    kwargs = build_request(req)
    assert kwargs["config"]["thinking_config"] == {"thinking_budget": 1024}


def test_build_request_thinking_roundtrip():
    req = Request(
        model="gemini-2.5-flash",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ReasoningPart(
                        text="Let me think...",
                        provider_data={
                            "provider": "google",
                            "thought": True,
                            "thought_signature": b"sig_abc",
                        },
                    ),
                    TextPart("The answer."),
                ],
            ),
        ],
    )
    kwargs = build_request(req)
    parts = kwargs["contents"][0]["parts"]
    assert parts[0]["thought"] is True
    assert parts[0]["text"] == "Let me think..."
    assert parts[0]["thought_signature"] == b"sig_abc"
    assert parts[1]["text"] == "The answer."


def test_build_request_drops_foreign_reasoning_and_signatures():
    req = Request(
        model="gemini-2.5-flash",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ReasoningPart(
                        text="claude thinking",
                        provider_data={
                            "provider": "anthropic",
                            "type": "thinking",
                            "signature": "sig_claude",
                        },
                    ),
                    TextPart(
                        "The answer.",
                        provider_data={
                            "provider": "other",
                            "thought_signature": b"foreign",
                        },
                    ),
                ],
            ),
        ],
    )
    parts = build_request(req)["contents"][0]["parts"]
    assert parts == [{"text": "The answer."}]


# ---------------------------------------------------------------------------
# parse_response tests
# ---------------------------------------------------------------------------


def test_parse_response_text():
    raw = _make_response(parts=[genai_types.Part(text="Hello world")])
    resp = parse_response(raw)
    assert len(resp.message.parts) == 1
    assert isinstance(resp.message.parts[0], TextPart)
    assert resp.message.parts[0].text == "Hello world"
    assert resp.stop_reason == "end_turn"


def test_parse_response_function_call():
    raw = _make_response(
        parts=[
            genai_types.Part(
                function_call=genai_types.FunctionCall(
                    id="fc_1", name="get_weather", args={"city": "Paris"}
                )
            )
        ]
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 1
    tc = resp.message.parts[0]
    assert isinstance(tc, ToolCall)
    assert tc.id == "fc_1"
    assert tc.name == "get_weather"
    assert tc.arguments == {"city": "Paris"}


def test_parse_response_thinking():
    raw = _make_response(
        parts=[
            genai_types.Part(
                text="Let me reason...",
                thought=True,
                thought_signature=b"sig_123",
            ),
            genai_types.Part(text="The answer."),
        ]
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 2
    rp = resp.message.parts[0]
    assert isinstance(rp, ReasoningPart)
    assert rp.text == "Let me reason..."
    assert rp.provider_data["thought"] is True
    assert rp.provider_data["thought_signature"] == b"sig_123"
    assert isinstance(resp.message.parts[1], TextPart)


def test_parse_response_usage():
    raw = _make_response(
        parts=[genai_types.Part(text="ok")],
        prompt_tokens=100,
        candidates_tokens=50,
        cached_tokens=20,
    )
    resp = parse_response(raw)
    assert resp.usage == Usage(
        input_tokens=100,
        output_tokens=50,
        cache_read_tokens=20,
    )


def test_parse_response_usage_no_cache():
    raw = _make_response(
        parts=[genai_types.Part(text="ok")],
        prompt_tokens=50,
        candidates_tokens=25,
    )
    resp = parse_response(raw)
    assert resp.usage.cache_read_tokens == 0


def test_parse_response_max_tokens():
    raw = _make_response(
        parts=[genai_types.Part(text="partial")],
        finish_reason="MAX_TOKENS",
    )
    resp = parse_response(raw)
    assert resp.stop_reason == "max_tokens"


def test_parse_response_structured_output_text():
    raw = _make_response(
        parts=[
            genai_types.Part(
                text=json.dumps({"name": "Paris", "population": 2161000})
            )
        ]
    )
    parsed = parse_structured(parse_response(raw).text, City)
    assert isinstance(parsed, City)
    assert parsed.name == "Paris"
    assert parsed.population == 2161000


def test_parse_response_raw_preserved():
    raw = _make_response(parts=[genai_types.Part(text="hi")])
    resp = parse_response(raw)
    assert resp.raw is raw


def test_parse_response_no_candidates():
    raw = genai_types.GenerateContentResponse(candidates=None)
    resp = parse_response(raw)
    assert len(resp.message.parts) == 0
    assert resp.stop_reason == "end_turn"


# ---------------------------------------------------------------------------
# Error mapping tests
# ---------------------------------------------------------------------------


async def test_error_mapping_rate_limit():
    provider = GoogleProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=genai_errors.ClientError(
            429, {"error": {"message": "rate limited"}}
        )
    )
    with (
        patch.object(provider._client.aio.models, "generate_content", mock),
        pytest.raises(RateLimitError),
    ):
        await provider.complete(
            Request(
                model="gemini-2.5-flash",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )


async def test_error_mapping_auth():
    provider = GoogleProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=genai_errors.ClientError(
            401, {"error": {"message": "unauthorized"}}
        )
    )
    with (
        patch.object(provider._client.aio.models, "generate_content", mock),
        pytest.raises(AuthError),
    ):
        await provider.complete(
            Request(
                model="gemini-2.5-flash",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )


async def test_error_mapping_bad_request():
    provider = GoogleProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=genai_errors.ClientError(
            400, {"error": {"message": "bad request"}}
        )
    )
    with (
        patch.object(provider._client.aio.models, "generate_content", mock),
        pytest.raises(InvalidRequestError),
    ):
        await provider.complete(
            Request(
                model="gemini-2.5-flash",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )


async def test_error_mapping_server_error():
    provider = GoogleProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=genai_errors.ServerError(
            500, {"error": {"message": "server error"}}
        )
    )
    with (
        patch.object(provider._client.aio.models, "generate_content", mock),
        pytest.raises(ProviderError),
    ):
        await provider.complete(
            Request(
                model="gemini-2.5-flash",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )


# ---------------------------------------------------------------------------
# Provider protocol check
# ---------------------------------------------------------------------------


def test_provider_protocol():
    from nano_harness.providers.base import Provider

    provider = GoogleProvider(api_key="test")
    assert isinstance(provider, Provider)
    assert provider.name == "google"


@pytest.mark.parametrize(
    ("content", "is_error", "expected"),
    [
        ('{"temp": 4, "sky": "cloudy"}', False, {"temp": 4, "sky": "cloudy"}),
        ("[1, 2]", False, {"result": [1, 2]}),
        ("4°C and cloudy", False, {"result": "4°C and cloudy"}),
        ("station offline", True, {"error": "station offline"}),
    ],
)
def test_build_request_tool_result_response_shapes(content, is_error, expected):
    req = Request(
        model="gemini-2.5-flash",
        messages=[
            Message(
                role="user",
                parts=[
                    ToolResult(
                        call_id="c1", name="f", content=content, is_error=is_error
                    )
                ],
            )
        ],
    )
    part = build_request(req)["contents"][0]["parts"][0]
    assert part["function_response"]["response"] == expected
