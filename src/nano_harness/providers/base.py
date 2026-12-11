from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Protocol, runtime_checkable

from nano_harness.errors import (
    AuthError,
    HarnessError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from nano_harness.messages import (
    ImagePart,
    Request,
    Response,
    StopReason,
    ToolCall,
)
from nano_harness.tools import parse_structured


@runtime_checkable
class Provider(Protocol):
    name: str

    async def complete(self, req: Request) -> Response: ...


class BaseProvider(ABC):
    """Optional base for adapters. Implement the abstract methods; `complete()`
    handles error normalization and structured-output parsing.

    `build_request` / `parse_response` are pure functions, so adapters usually
    define them at module level (easy to unit-test) and attach them with
    `build_request = staticmethod(build_request)`.
    """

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
    def parse_response(self, raw: Any) -> Response:
        """Convert the raw SDK response into a Response. Must be pure."""

    async def aclose(self) -> None:
        """Close the SDK client's connections."""
        await self._client.close()

    def map_error(self, exc: Exception) -> HarnessError:
        """Map an SDK exception (one of `sdk_errors`) to a HarnessError."""
        error = error_from_status(status_of(exc), str(exc))
        if isinstance(error, RateLimitError):
            error.retry_after = retry_after_of(exc)
        return error

    async def complete(self, req: Request) -> Response:
        kwargs = self.build_request(req)
        try:
            raw = await self.send(kwargs)
        except self.sdk_errors as exc:
            raise self.map_error(exc) from exc
        resp = self.parse_response(raw)
        if req.response_format is not None and resp.parsed is None:
            resp.parsed = parse_structured(resp.text, req.response_format)
        return resp


# --- Shared helpers for adapters ---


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


def retry_after_of(exc: Exception) -> float | None:
    """Seconds to wait from the response's retry-after headers, if any."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if not headers:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            return float(headers[name]) * scale
        except (KeyError, TypeError, ValueError):
            continue
    return None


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
