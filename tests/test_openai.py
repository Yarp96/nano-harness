from __future__ import annotations

import json
from dataclasses import dataclass
from unittest.mock import AsyncMock

import openai
import openai.types.responses as oai
import pytest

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
from nano_harness.providers.openai import OpenAIProvider, build_request, parse_response
from nano_harness.tools import Tool, parse_structured

# ---------------------------------------------------------------------------
# Helpers to build OpenAI SDK objects with required fields
# ---------------------------------------------------------------------------

def _make_usage(
    input_tokens: int = 10,
    output_tokens: int = 20,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> oai.ResponseUsage:
    return oai.ResponseUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_tokens_details=oai.response_usage.InputTokensDetails(
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
        ),
        output_tokens_details=oai.response_usage.OutputTokensDetails(
            reasoning_tokens=0,
        ),
    )


def _make_response(
    output: list | None = None,
    status: str = "completed",
    usage: oai.ResponseUsage | None = None,
) -> oai.Response:
    return oai.Response(
        id="resp_test",
        created_at=1700000000.0,
        model="gpt-4o",
        object="response",
        output=output or [],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
        status=status,
        usage=usage or _make_usage(),
    )


def _make_output_message(text: str) -> oai.ResponseOutputMessage:
    return oai.ResponseOutputMessage(
        id="msg_test",
        content=[
            oai.ResponseOutputText(
                annotations=[],
                text=text,
                type="output_text",
            )
        ],
        role="assistant",
        status="completed",
        type="message",
    )


def _make_function_call(
    call_id: str, name: str, arguments: dict
) -> oai.ResponseFunctionToolCall:
    return oai.ResponseFunctionToolCall(
        arguments=json.dumps(arguments),
        call_id=call_id,
        name=name,
        type="function_call",
    )


def _make_reasoning_item(
    summary_text: str = "I thought about it",
    encrypted_content: str | None = None,
) -> oai.ResponseReasoningItem:
    return oai.ResponseReasoningItem(
        id="rs_test",
        summary=[
            oai.response_reasoning_item.Summary(
                text=summary_text, type="summary_text"
            )
        ],
        type="reasoning",
        encrypted_content=encrypted_content,
    )


# ---------------------------------------------------------------------------
# build_request tests
# ---------------------------------------------------------------------------


def test_build_request_simple():
    req = Request(
        model="gpt-4o",
        messages=[Message(role="user", parts=[TextPart("Hello")])],
    )
    kwargs = build_request(req)
    assert kwargs["model"] == "gpt-4o"
    assert kwargs["store"] is False
    assert kwargs["input"] == [{"role": "user", "content": "Hello"}]
    assert "instructions" not in kwargs
    assert "tools" not in kwargs


def test_build_request_with_system():
    req = Request(
        model="gpt-4o",
        messages=[Message(role="user", parts=[TextPart("Hi")])],
        system="You are helpful.",
    )
    kwargs = build_request(req)
    assert kwargs["instructions"] == "You are helpful."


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
        model="gpt-4o",
        messages=[Message(role="user", parts=[TextPart("weather?")])],
        tools=[t],
    )
    kwargs = build_request(req)
    assert len(kwargs["tools"]) == 1
    tool_def = kwargs["tools"][0]
    assert tool_def["type"] == "function"
    assert tool_def["name"] == "get_weather"
    assert tool_def["description"] == "Get the weather"
    assert tool_def["parameters"]["required"] == ["city"]


def test_build_request_tool_results():
    req = Request(
        model="gpt-4o",
        messages=[
            Message(
                role="user",
                parts=[
                    ToolResult(
                        call_id="call_123",
                        name="get_weather",
                        content="72F and sunny",
                    )
                ],
            )
        ],
    )
    kwargs = build_request(req)
    assert kwargs["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_123",
            "output": "72F and sunny",
        }
    ]


def test_build_request_tool_call_roundtrip():
    req = Request(
        model="gpt-4o",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ToolCall(
                        id="call_abc",
                        name="search",
                        arguments={"query": "hello"},
                    )
                ],
            )
        ],
    )
    kwargs = build_request(req)
    items = kwargs["input"]
    assert len(items) == 1
    assert items[0]["type"] == "function_call"
    assert items[0]["call_id"] == "call_abc"
    assert items[0]["name"] == "search"
    assert items[0]["arguments"] == '{"query": "hello"}'


def test_build_request_structured_output():
    @dataclass
    class Answer:
        value: str
        confidence: float

    req = Request(
        model="gpt-4o",
        messages=[Message(role="user", parts=[TextPart("answer?")])],
        response_format=Answer,
    )
    kwargs = build_request(req)
    assert "text" in kwargs
    fmt = kwargs["text"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["name"] == "response"
    assert fmt["strict"] is False
    assert "properties" in fmt["schema"]
    assert "value" in fmt["schema"]["properties"]
    assert "confidence" in fmt["schema"]["properties"]


def test_build_request_max_tokens_and_temperature():
    req = Request(
        model="gpt-4o",
        messages=[],
        max_tokens=500,
        temperature=0.5,
    )
    kwargs = build_request(req)
    assert kwargs["max_output_tokens"] == 500
    assert kwargs["temperature"] == 0.5


def test_build_request_extra_passthrough():
    req = Request(
        model="gpt-4o",
        messages=[],
        extra={"reasoning": {"effort": "medium"}},
    )
    kwargs = build_request(req)
    assert kwargs["reasoning"] == {"effort": "medium"}


def test_build_request_reasoning_roundtrip():
    item = {
        "type": "reasoning",
        "id": "rs_abc",
        "summary": [{"type": "summary_text", "text": "thinking"}],
        "encrypted_content": "enc_xyz",
    }
    req = Request(
        model="gpt-4o",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ReasoningPart(
                        text="thinking",
                        provider_data={"provider": "openai", **item},
                    )
                ],
            )
        ],
    )
    kwargs = build_request(req)
    items = kwargs["input"]
    assert len(items) == 1
    assert items[0] == item  # provider tag stripped


def test_build_request_drops_foreign_reasoning():
    req = Request(
        model="gpt-4o",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ReasoningPart(
                        text="claude thinking",
                        provider_data={
                            "provider": "anthropic",
                            "type": "thinking",
                            "signature": "sig",
                        },
                    ),
                    ReasoningPart(
                        text="gemini thought",
                        provider_data={"provider": "google", "thought": True},
                    ),
                    TextPart("The answer."),
                ],
            )
        ],
    )
    items = build_request(req)["input"]
    assert items == [{"role": "assistant", "content": "The answer."}]


# ---------------------------------------------------------------------------
# parse_response tests
# ---------------------------------------------------------------------------


def test_parse_response_text():
    raw = _make_response(output=[_make_output_message("Hello world")])
    resp = parse_response(raw)
    assert resp.text == "Hello world"
    assert len(resp.message.parts) == 1
    assert isinstance(resp.message.parts[0], TextPart)
    assert resp.stop_reason == "end_turn"
    assert resp.raw is raw


def test_parse_response_tool_call():
    raw = _make_response(
        output=[_make_function_call("call_1", "search", {"q": "test"})]
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 1
    tc = resp.message.parts[0]
    assert isinstance(tc, ToolCall)
    assert tc.id == "call_1"
    assert tc.name == "search"
    assert tc.arguments == {"q": "test"}


def test_parse_response_reasoning():
    raw = _make_response(
        output=[_make_reasoning_item("deep thought", encrypted_content="enc_abc")]
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 1
    rp = resp.message.parts[0]
    assert isinstance(rp, ReasoningPart)
    assert rp.text == "deep thought"
    assert rp.provider_data["encrypted_content"] == "enc_abc"
    assert rp.provider_data["type"] == "reasoning"
    assert rp.provider_data["id"] == "rs_test"


def test_parse_response_reasoning_no_encrypted():
    raw = _make_response(output=[_make_reasoning_item("thought")])
    resp = parse_response(raw)
    rp = resp.message.parts[0]
    assert isinstance(rp, ReasoningPart)
    assert "encrypted_content" not in rp.provider_data


def test_parse_response_usage():
    usage = _make_usage(
        input_tokens=100,
        output_tokens=50,
        cached_tokens=30,
        cache_write_tokens=10,
    )
    raw = _make_response(output=[_make_output_message("ok")], usage=usage)
    resp = parse_response(raw)
    assert resp.usage == Usage(
        input_tokens=100,
        output_tokens=50,
        cache_read_tokens=30,
        cache_write_tokens=10,
    )


def test_parse_response_incomplete_status():
    raw = _make_response(
        output=[_make_output_message("partial")], status="incomplete"
    )
    resp = parse_response(raw)
    assert resp.stop_reason == "max_tokens"


def test_parse_response_failed_status():
    raw = _make_response(output=[], status="failed")
    resp = parse_response(raw)
    assert resp.stop_reason == "error"


def test_parse_response_structured_output_text():
    @dataclass
    class City:
        name: str
        population: int

    raw = _make_response(
        output=[_make_output_message('{"name": "Paris", "population": 2161000}')]
    )
    parsed = parse_structured(parse_response(raw).text, City)
    assert isinstance(parsed, City)
    assert parsed.name == "Paris"
    assert parsed.population == 2161000


def test_parse_response_mixed_output():
    raw = _make_response(
        output=[
            _make_reasoning_item("thinking"),
            _make_output_message("answer"),
            _make_function_call("call_x", "do_thing", {"a": 1}),
        ]
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 3
    assert isinstance(resp.message.parts[0], ReasoningPart)
    assert isinstance(resp.message.parts[1], TextPart)
    assert isinstance(resp.message.parts[2], ToolCall)


# ---------------------------------------------------------------------------
# Error mapping tests
# ---------------------------------------------------------------------------


async def test_error_mapping_rate_limit():
    provider = OpenAIProvider(api_key="fake")
    provider._client.responses = AsyncMock()
    provider._client.responses.create = AsyncMock(
        side_effect=openai.RateLimitError(
            message="rate limited",
            response=AsyncMock(status_code=429),
            body=None,
        )
    )
    with pytest.raises(RateLimitError, match="rate limited"):
        await provider.complete(Request(model="gpt-4o"))


async def test_error_mapping_auth():
    provider = OpenAIProvider(api_key="fake")
    provider._client.responses = AsyncMock()
    provider._client.responses.create = AsyncMock(
        side_effect=openai.AuthenticationError(
            message="bad key",
            response=AsyncMock(status_code=401),
            body=None,
        )
    )
    with pytest.raises(AuthError, match="bad key"):
        await provider.complete(Request(model="gpt-4o"))


async def test_error_mapping_bad_request():
    provider = OpenAIProvider(api_key="fake")
    provider._client.responses = AsyncMock()
    provider._client.responses.create = AsyncMock(
        side_effect=openai.BadRequestError(
            message="invalid",
            response=AsyncMock(status_code=400),
            body=None,
        )
    )
    with pytest.raises(InvalidRequestError, match="invalid"):
        await provider.complete(Request(model="gpt-4o"))


async def test_error_mapping_api_error():
    provider = OpenAIProvider(api_key="fake")
    provider._client.responses = AsyncMock()
    provider._client.responses.create = AsyncMock(
        side_effect=openai.APIError(
            message="server error",
            request=AsyncMock(),
            body=None,
        )
    )
    with pytest.raises(ProviderError, match="server error"):
        await provider.complete(Request(model="gpt-4o"))


# ---------------------------------------------------------------------------
# Provider protocol check
# ---------------------------------------------------------------------------


def test_provider_protocol():
    from nano_harness.providers.base import Provider

    provider = OpenAIProvider(api_key="test")
    assert isinstance(provider, Provider)
    assert provider.name == "openai"


def test_build_request_tool_error_is_marked_in_output():
    req = Request(
        model="gpt-4o",
        messages=[
            Message(
                role="user",
                parts=[
                    ToolResult(call_id="c1", name="f", content="ok"),
                    ToolResult(call_id="c2", name="f", content="boom", is_error=True),
                ],
            )
        ],
    )
    outputs = [i["output"] for i in build_request(req)["input"]]
    assert outputs == ["ok", "Error: boom"]
