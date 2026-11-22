from __future__ import annotations

import base64
import json
import types as _types
from abc import ABC, abstractmethod
from dataclasses import fields, is_dataclass
from typing import (
    Any,
    ClassVar,
    Literal,
    Protocol,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    runtime_checkable,
)

from nano_harness.types.errors import (
    AuthError,
    HarnessError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from nano_harness.types.messages import (
    ImagePart,
    Request,
    Response,
    StopReason,
    ToolCall,
)


@runtime_checkable
class Provider(Protocol):
    name: str

    async def complete(self, req: Request) -> Response: ...


def status_of(exc: Exception) -> int | None:
    """Best-effort HTTP status from an SDK exception."""
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def error_from_status(status: int | None, message: str) -> HarnessError:
    """Map an HTTP status to the shared error hierarchy."""
    if status == 429:
        return RateLimitError(message)
    if status in (401, 403):
        return AuthError(message)
    if status in (400, 404):
        return InvalidRequestError(message)
    return ProviderError(message)


def normalize_stop(
    parts: list, raw: str | None, table: dict[str, StopReason]
) -> StopReason | None:
    """Map a provider's raw stop reason to the shared `StopReason` set.

    Any reply containing a tool call is "tool_use", whatever the provider says.
    """
    if any(isinstance(p, ToolCall) for p in parts):
        return "tool_use"
    if raw is None:
        return None
    return table.get(raw, "other")


def image_source(part: ImagePart) -> tuple[str, str]:
    """Return ("url", url) or ("base64", b64-encoded data) for an ImagePart."""
    if part.url is not None:
        return "url", part.url
    if part.data is None:
        raise ValueError("ImagePart needs either `data` or `url`")
    return "base64", base64.b64encode(part.data).decode("ascii")


def own_data(part: Any, provider: str) -> dict | None:
    """Return `part.provider_data` only if `provider` produced it, else None."""
    pd = part.provider_data
    if pd and pd.get("provider") == provider:
        return pd
    return None


def parse_structured(data: str | dict | None, response_format: type) -> Any:
    """Build a `response_format` instance from JSON text or a dict.

    Returns None on any failure so the caller can decide how to recover.
    """
    if not data:
        return None
    try:
        if isinstance(data, str):
            data = json.loads(data)
        return _convert(data, response_format)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _convert(value: Any, hint: Any) -> Any:
    """Turn decoded JSON into `hint`, building nested dataclasses.

    Raises TypeError/ValueError when the value doesn't match the type.
    """
    origin, args = get_origin(hint), get_args(hint)
    if origin is Union or origin is _types.UnionType:  # Optional[T]
        if value is None and type(None) in args:
            return None
        return _convert(value, next(a for a in args if a is not type(None)))
    if is_dataclass(hint):
        if not isinstance(value, dict):
            raise TypeError(f"expected object for {hint.__name__}, got {value!r}")
        hints = get_type_hints(hint)
        return hint(
            **{
                f.name: _convert(value[f.name], hints[f.name])
                for f in fields(hint)
                if f.name in value
            }
        )
    if hint is list or origin is list:
        if not isinstance(value, list):
            raise TypeError(f"expected list, got {value!r}")
        return [_convert(v, args[0]) for v in value] if args else value
    if origin is Literal:
        if value not in args:
            raise ValueError(f"{value!r} not one of {args}")
        return value
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)  # JSON has no int/float distinction
    base = origin or hint
    wrong = not isinstance(value, base) or (base is int and isinstance(value, bool))
    if base in (str, int, float, bool, dict) and wrong:
        raise TypeError(f"expected {base.__name__}, got {value!r}")
    return value


class BaseProvider(ABC):
    """Optional base for adapters. Implement the abstract methods; `complete()`
    handles error normalization and structured-output parsing."""

    name: ClassVar[str]
    sdk_errors: ClassVar[tuple[type[Exception], ...]] = ()

    def __init__(self, default_model: str | None = None, **client_kwargs: Any):
        self.default_model = default_model
        self._client = self.make_client(**client_kwargs)

    @abstractmethod
    def make_client(self, **kwargs: Any) -> Any:
        """Create the SDK's async client."""

    @abstractmethod
    def build_request(self, req: Request) -> dict:
        """Convert a Request into SDK call kwargs. Must be pure."""

    @abstractmethod
    async def send(self, kwargs: dict) -> Any:
        """Make the single SDK call and return the raw response."""

    @abstractmethod
    def parse_response(self, raw: Any, req: Request) -> Response:
        """Convert the raw SDK response into a Response. Must be pure."""

    async def aclose(self) -> None:
        """Close the SDK client's connections."""
        await self._client.close()

    def map_error(self, exc: Exception) -> HarnessError:
        """Map an SDK exception (one of `sdk_errors`) to a HarnessError."""
        return error_from_status(status_of(exc), str(exc))

    async def complete(self, req: Request) -> Response:
        kwargs = self.build_request(req)
        try:
            raw = await self.send(kwargs)
        except self.sdk_errors as exc:
            raise self.map_error(exc) from exc
        resp = self.parse_response(raw, req)
        if req.response_format is not None and resp.parsed is None:
            resp.parsed = parse_structured(resp.text, req.response_format)
        return resp
