from __future__ import annotations


class HarnessError(Exception):
    pass


class RateLimitError(HarnessError):
    pass


class AuthError(HarnessError):
    pass


class InvalidRequestError(HarnessError):
    pass


class InvalidResponseError(HarnessError):
    def __init__(self, message: str, raw: object = None):
        super().__init__(message)
        self.raw = raw


class ProviderError(HarnessError):
    pass


class TokenBudgetExceeded(HarnessError):
    pass
