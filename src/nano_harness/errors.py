from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nano_harness.messages import RunResult


class HarnessError(Exception):
    # When raised from an agent run: the partial result so far (history, usage)
    result: RunResult | None = None


class RateLimitError(HarnessError):
    def __init__(self, message: str = "", retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after  # seconds the provider asked to wait, if given


class AuthError(HarnessError):
    pass


class InvalidRequestError(HarnessError):
    pass


class ProviderError(HarnessError):
    pass
