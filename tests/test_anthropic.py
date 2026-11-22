from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic.types
import pytest

from nano_harness.engine.tool_exec import tool
from nano_harness.providers.anthropic import (
    AnthropicProvider,
    build_request,
    parse_response,
)
from nano_harness.types.errors import (
    AuthError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from nano_harness.types.messages import (
    Message,
    ReasoningPart,
    Request,
    TextPart,
    ToolCall,
    ToolResult,
    Usage,
)
from nano_harness.types.tools import dataclass_to_json_schema

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_anthropic_message(
    content: list | None = None,
    stop_reason: str = "end_turn",
    input_tokens: int = 10,
    output_tokens: int = 5,
    cache_read: int | None = None,
    cache_creation: int | None = None,
) -> anthropic.types.Message:
    return anthropic.types.Message(
        id="msg_test",
        type="message",
        role="assistant",
        content=content or [],
        model="claude-3-5-sonnet-20241022",
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=anthropic.types.Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_creation,
        ),
    )


def _mock_httpx_response(status_code: int = 500) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    resp.request = MagicMock()
    return resp


@dataclass
class Invoice:
    vendor: str
    amount: float


# ---------------------------------------------------------------------------
# build_request tests
# ---------------------------------------------------------------------------


def test_build_request_simple():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", parts=[TextPart("Hello")])],
    )
    kwargs = build_request(req)
    assert kwargs["model"] == "claude-3-5-sonnet-20241022"
    assert len(kwargs["messages"]) == 1
    msg = kwargs["messages"][0]
    assert msg["role"] == "user"
    assert msg["content"] == [{"type": "text", "text": "Hello"}]


def test_build_request_with_system():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", parts=[TextPart("Hi")])],
        system="You are helpful.",
    )
    kwargs = build_request(req)
    assert kwargs["system"] == "You are helpful."


def test_build_request_with_tools():
    @tool
    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return f"sunny in {city}"

    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", parts=[TextPart("weather?")])],
        tools=[get_weather],
    )
    kwargs = build_request(req)
    assert "tools" in kwargs
    assert len(kwargs["tools"]) == 1
    t = kwargs["tools"][0]
    assert t["name"] == "get_weather"
    assert t["description"] == "Get the weather for a city."
    assert "input_schema" in t
    assert t["input_schema"]["properties"]["city"] == {"type": "string"}


def test_build_request_tool_results():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[
            Message(
                role="user",
                parts=[
                    ToolResult(
                        call_id="tu_1",
                        name="get_weather",
                        content="sunny",
                    ),
                    TextPart("Thanks!"),
                ],
            ),
        ],
    )
    kwargs = build_request(req)
    content = kwargs["messages"][0]["content"]
    # Tool results must come first
    assert content[0]["type"] == "tool_result"
    assert content[0]["tool_use_id"] == "tu_1"
    assert content[0]["content"] == "sunny"
    assert "is_error" not in content[0]
    assert content[1]["type"] == "text"
    assert content[1]["text"] == "Thanks!"


def test_build_request_tool_result_error():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[
            Message(
                role="user",
                parts=[
                    ToolResult(
                        call_id="tu_2",
                        name="failing",
                        content="oops",
                        is_error=True,
                    ),
                ],
            ),
        ],
    )
    kwargs = build_request(req)
    block = kwargs["messages"][0]["content"][0]
    assert block["is_error"] is True


def test_build_request_max_tokens_default():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", parts=[TextPart("Hi")])],
    )
    kwargs = build_request(req)
    assert kwargs["max_tokens"] == 4096


def test_build_request_max_tokens_explicit():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", parts=[TextPart("Hi")])],
        max_tokens=1024,
    )
    kwargs = build_request(req)
    assert kwargs["max_tokens"] == 1024


def test_build_request_structured_output():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", parts=[TextPart("invoice?")])],
        response_format=Invoice,
    )
    kwargs = build_request(req)
    assert kwargs["output_config"] == {
        "format": {
            "type": "json_schema",
            "schema": {
                **dataclass_to_json_schema(Invoice),
                "additionalProperties": False,
            },
        }
    }
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


def test_build_request_structured_output_merges_extra_output_config():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[Message(role="user", parts=[TextPart("invoice?")])],
        response_format=Invoice,
        extra={"output_config": {"effort": "high"}},
    )
    kwargs = build_request(req)
    assert kwargs["output_config"]["effort"] == "high"
    assert kwargs["output_config"]["format"]["type"] == "json_schema"


def test_build_request_drops_foreign_reasoning():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ReasoningPart(
                        text="gemini thought",
                        provider_data={"provider": "google", "thought": True},
                    ),
                    ReasoningPart(
                        text="openai summary",
                        provider_data={"provider": "openai", "type": "reasoning"},
                    ),
                    TextPart("The answer."),
                ],
            ),
        ],
    )
    content = build_request(req)["messages"][0]["content"]
    assert content == [{"type": "text", "text": "The answer."}]


def test_build_request_thinking_roundtrip():
    req = Request(
        model="claude-3-5-sonnet-20241022",
        messages=[
            Message(
                role="assistant",
                parts=[
                    ReasoningPart(
                        text="Let me think...",
                        provider_data={
                            "provider": "anthropic",
                            "type": "thinking",
                            "signature": "sig_abc",
                        },
                    ),
                    ReasoningPart(
                        text=None,
                        provider_data={
                            "provider": "anthropic",
                            "type": "redacted_thinking",
                            "data": "redacted_data_xyz",
                        },
                    ),
                    TextPart("The answer is 42."),
                ],
            ),
        ],
    )
    kwargs = build_request(req)
    content = kwargs["messages"][0]["content"]
    thinking = content[0]
    assert thinking["type"] == "thinking"
    assert thinking["thinking"] == "Let me think..."
    assert thinking["signature"] == "sig_abc"
    redacted = content[1]
    assert redacted["type"] == "redacted_thinking"
    assert redacted["data"] == "redacted_data_xyz"
    text = content[2]
    assert text["type"] == "text"
    assert text["text"] == "The answer is 42."


# ---------------------------------------------------------------------------
# parse_response tests
# ---------------------------------------------------------------------------


def test_parse_response_text():
    raw = _make_anthropic_message(
        content=[anthropic.types.TextBlock(type="text", text="Hello world")]
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 1
    assert isinstance(resp.message.parts[0], TextPart)
    assert resp.message.parts[0].text == "Hello world"
    assert resp.stop_reason == "end_turn"


def test_parse_response_tool_use():
    raw = _make_anthropic_message(
        content=[
            anthropic.types.ToolUseBlock(
                type="tool_use",
                id="tu_1",
                name="get_weather",
                input={"city": "Paris"},
            )
        ],
        stop_reason="tool_use",
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 1
    tc = resp.message.parts[0]
    assert isinstance(tc, ToolCall)
    assert tc.id == "tu_1"
    assert tc.name == "get_weather"
    assert tc.arguments == {"city": "Paris"}
    assert resp.stop_reason == "tool_use"


def test_parse_response_thinking():
    raw = _make_anthropic_message(
        content=[
            anthropic.types.ThinkingBlock(
                type="thinking",
                thinking="Let me reason about this...",
                signature="sig_123",
            ),
            anthropic.types.TextBlock(type="text", text="The answer."),
        ]
    )
    resp = parse_response(raw)
    assert len(resp.message.parts) == 2
    rp = resp.message.parts[0]
    assert isinstance(rp, ReasoningPart)
    assert rp.text == "Let me reason about this..."
    assert rp.provider_data == {
        "provider": "anthropic",
        "type": "thinking",
        "signature": "sig_123",
    }
    assert isinstance(resp.message.parts[1], TextPart)


def test_parse_response_redacted_thinking():
    raw = _make_anthropic_message(
        content=[
            anthropic.types.RedactedThinkingBlock(
                type="redacted_thinking", data="secret_data"
            ),
            anthropic.types.TextBlock(type="text", text="Done."),
        ]
    )
    resp = parse_response(raw)
    rp = resp.message.parts[0]
    assert isinstance(rp, ReasoningPart)
    assert rp.text is None
    assert rp.provider_data == {
        "provider": "anthropic",
        "type": "redacted_thinking",
        "data": "secret_data",
    }


def test_parse_response_usage():
    raw = _make_anthropic_message(
        content=[anthropic.types.TextBlock(type="text", text="ok")],
        input_tokens=100,
        output_tokens=50,
        cache_read=20,
        cache_creation=10,
    )
    resp = parse_response(raw)
    assert resp.usage == Usage(
        input_tokens=130,  # 100 uncached + 20 cache read + 10 cache write
        output_tokens=50,
        cache_read_tokens=20,
        cache_write_tokens=10,
    )


def test_parse_response_usage_no_cache():
    raw = _make_anthropic_message(
        content=[anthropic.types.TextBlock(type="text", text="ok")],
        input_tokens=50,
        output_tokens=25,
    )
    resp = parse_response(raw)
    assert resp.usage.cache_read_tokens == 0
    assert resp.usage.cache_write_tokens == 0


def test_parse_response_structured_output():
    raw = _make_anthropic_message(
        content=[
            anthropic.types.TextBlock(
                type="text", text='{"vendor": "Acme", "amount": 99.5}'
            )
        ],
    )
    resp = parse_response(raw, response_format=Invoice)
    assert resp.parsed is not None
    assert isinstance(resp.parsed, Invoice)
    assert resp.parsed.vendor == "Acme"
    assert resp.parsed.amount == 99.5


def test_parse_response_raw_preserved():
    raw = _make_anthropic_message(
        content=[anthropic.types.TextBlock(type="text", text="hi")]
    )
    resp = parse_response(raw)
    assert resp.raw is raw


# ---------------------------------------------------------------------------
# Error mapping tests
# ---------------------------------------------------------------------------


async def test_error_mapping_rate_limit():
    provider = AnthropicProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=anthropic.RateLimitError(
            message="rate limited",
            response=_mock_httpx_response(429),
            body=None,
        )
    )
    with (
        patch.object(provider._client.messages, "create", mock),
        pytest.raises(RateLimitError, match="rate limited"),
    ):
        await provider.complete(
            Request(
                model="claude-3-5-sonnet-20241022",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )


async def test_error_mapping_auth():
    provider = AnthropicProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=anthropic.AuthenticationError(
            message="invalid key",
            response=_mock_httpx_response(401),
            body=None,
        )
    )
    with (
        patch.object(provider._client.messages, "create", mock),
        pytest.raises(AuthError, match="invalid key"),
    ):
        await provider.complete(
            Request(
                model="claude-3-5-sonnet-20241022",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )


async def test_error_mapping_bad_request():
    provider = AnthropicProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=anthropic.BadRequestError(
            message="bad request",
            response=_mock_httpx_response(400),
            body=None,
        )
    )
    with (
        patch.object(provider._client.messages, "create", mock),
        pytest.raises(InvalidRequestError, match="bad request"),
    ):
        await provider.complete(
            Request(
                model="claude-3-5-sonnet-20241022",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )


async def test_error_mapping_api_error():
    provider = AnthropicProvider(api_key="fake")
    mock = AsyncMock(
        side_effect=anthropic.APIError(
            message="server error",
            request=None,
            body=None,
        )
    )
    with (
        patch.object(provider._client.messages, "create", mock),
        pytest.raises(ProviderError, match="server error"),
    ):
        await provider.complete(
            Request(
                model="claude-3-5-sonnet-20241022",
                messages=[Message(role="user", parts=[TextPart("hi")])],
            )
        )
