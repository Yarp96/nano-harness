from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from nano_harness import providers
from nano_harness.errors import (
    AuthError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from nano_harness.messages import (
    ImagePart,
    Message,
    Request,
    Response,
    TextPart,
    ToolCall,
)
from nano_harness.providers.base import (
    BaseProvider,
    Provider,
    error_from_status,
    image_source,
    normalize_stop,
    parse_structured,
    retry_after_of,
    status_of,
)


@dataclass
class City:
    name: str


# --- helpers ---


def test_parse_structured_from_text():
    assert parse_structured('{"name": "Paris"}', City) == City(name="Paris")


def test_parse_structured_from_dict():
    assert parse_structured({"name": "Paris"}, City) == City(name="Paris")


@pytest.mark.parametrize("data", [None, "", "not json", '{"wrong": 1}', "[1, 2]"])
def test_parse_structured_failure_returns_none(data):
    assert parse_structured(data, City) is None


@pytest.mark.parametrize(
    ("status", "cls"),
    [
        (429, RateLimitError),
        (401, AuthError),
        (403, AuthError),
        (400, InvalidRequestError),
        (404, InvalidRequestError),
        (500, ProviderError),
        (None, ProviderError),
    ],
)
def test_error_from_status(status, cls):
    err = error_from_status(status, "msg")
    assert type(err) is cls
    assert str(err) == "msg"


def test_normalize_stop_tool_call_wins():
    parts = [TextPart("x"), ToolCall(id="1", name="f", arguments={})]
    assert normalize_stop(parts, "completed", {"completed": "end_turn"}) == "tool_use"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("STOP", "end_turn"), ("WEIRD_NEW_REASON", "other"), (None, None)],
)
def test_normalize_stop_table(raw, expected):
    assert normalize_stop([TextPart("x")], raw, {"STOP": "end_turn"}) == expected


def test_image_source():
    assert image_source(ImagePart(url="https://x/y.png")) == ("url", "https://x/y.png")
    assert image_source(ImagePart(data=b"\x00\x01")) == ("base64", "AAE=")
    with pytest.raises(ValueError):
        image_source(ImagePart())


def test_status_of():
    class A(Exception):
        status_code = 429

    class B(Exception):
        code = 401

    assert status_of(A()) == 429
    assert status_of(B()) == 401
    assert status_of(Exception()) is None


# --- BaseProvider template ---


class SDKError(Exception):
    def __init__(self, status_code: int | None = None):
        super().__init__(f"sdk {status_code}")
        self.status_code = status_code


class DummyProvider(BaseProvider):
    name = "dummy"
    sdk_errors = (SDKError,)

    def make_client(self, **kwargs: Any) -> Any:
        return kwargs

    def build_request(self, req: Request) -> dict:
        return {"model": req.model}

    async def send(self, kwargs: dict) -> Any:
        if isinstance(self.next, Exception):
            raise self.next
        return self.next

    def parse_response(self, raw: Any) -> Response:
        return Response(message=Message(role="assistant", parts=[TextPart(raw)]))


def test_base_provider_is_abstract():
    with pytest.raises(TypeError):
        BaseProvider()  # type: ignore[abstract]


def test_base_provider_init():
    p = DummyProvider(default_model="m1", api_key="k")
    assert p.default_model == "m1"
    assert p._client == {"api_key": "k"}
    assert isinstance(p, Provider)


async def test_base_provider_complete_parses_structured():
    p = DummyProvider()
    p.next = '{"name": "Paris"}'
    resp = await p.complete(Request(model="m", response_format=City))
    assert resp.parsed == City(name="Paris")


@pytest.mark.parametrize(
    ("status", "cls"),
    [
        (429, RateLimitError),
        (401, AuthError),
        (400, InvalidRequestError),
        (None, ProviderError),
    ],
)
async def test_base_provider_maps_sdk_errors(status, cls):
    p = DummyProvider()
    p.next = SDKError(status)
    with pytest.raises(cls):
        await p.complete(Request(model="m"))


async def test_base_provider_does_not_map_other_errors():
    p = DummyProvider()
    p.next = ValueError("boom")
    with pytest.raises(ValueError):
        await p.complete(Request(model="m"))


# --- registry ---


def test_builtins_registered():
    providers.clear()
    for prefix in ("anthropic", "openai", "google"):
        assert prefix in providers._registry


def test_resolve_builtin_anthropic(monkeypatch):
    pytest.importorskip("anthropic")
    from nano_harness.providers.anthropic import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    providers.clear()
    provider, model = providers.resolve("anthropic:claude-x")
    assert isinstance(provider, AnthropicProvider)
    assert model == "claude-x"
    assert providers.resolve("anthropic:other")[0] is provider


def test_resolve_kwargs_creates_fresh_instance():
    providers.clear()
    providers.register("dummy", DummyProvider)
    cached, _ = providers.resolve("dummy:m")
    fresh, _ = providers.resolve("dummy:m", api_key="k")
    assert fresh is not cached
    assert fresh._client == {"api_key": "k"}
    providers.clear()


def test_resolve_errors():
    providers.clear()
    with pytest.raises(ValueError):
        providers.resolve("no-colon")
    with pytest.raises(KeyError):
        providers.resolve("nope:model")


async def test_loop_uses_default_model():
    from nano_harness.loop import generate

    p = DummyProvider(default_model="my-model")
    p.next = "hi"
    seen: list[str] = []
    original = p.build_request

    def spy(req: Request) -> dict:
        seen.append(req.model)
        return original(req)

    p.build_request = spy  # type: ignore[method-assign]
    await generate(p, "hello")
    assert seen == ["my-model"]


# --- structured output parsing (nested + type checks) ---


@dataclass
class Item:
    name: str
    qty: int


@dataclass
class Order:
    id: str
    items: list[Item]
    ship: Item | None = None
    total: float = 0.0


def test_parse_structured_builds_nested_dataclasses():
    o = parse_structured(
        '{"id": "1", "items": [{"name": "a", "qty": 1}],'
        ' "ship": {"name": "b", "qty": 2}, "total": 5}',
        Order,
    )
    assert o == Order("1", [Item("a", 1)], Item("b", 2), 5.0)
    assert isinstance(o.total, float)


def test_parse_structured_optional_none():
    o = parse_structured('{"id": "1", "items": [], "ship": null}', Order)
    assert o.ship is None


@pytest.mark.parametrize(
    "data",
    [
        '{"name": "a", "qty": "lots"}',  # wrong scalar type
        '{"name": "a", "qty": true}',  # bool is not int
        '{"name": 1, "qty": 1}',
    ],
)
def test_parse_structured_rejects_wrong_types(data):
    assert parse_structured(data, Item) is None


def test_parse_structured_rejects_wrong_nested_type():
    assert parse_structured('{"id": "1", "items": [{"name": "a"}]}', Order) is None


# --- retry-after from SDK errors ---


class _Response:
    def __init__(self, headers):
        self.headers = headers


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after": "3"}, 3.0),
        ({"retry-after-ms": "1500", "retry-after": "2"}, 1.5),
        ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),  # date form
        ({}, None),
    ],
)
def test_retry_after_of(headers, expected):
    exc = SDKError(429)
    exc.response = _Response(headers)
    assert retry_after_of(exc) == expected


def test_retry_after_of_without_response():
    assert retry_after_of(SDKError(429)) is None


async def test_rate_limit_error_carries_retry_after():
    exc = SDKError(429)
    exc.response = _Response({"retry-after": "4"})
    p = DummyProvider()
    p.next = exc
    with pytest.raises(RateLimitError) as info:
        await p.complete(Request(model="m"))
    assert info.value.retry_after == 4.0
