from __future__ import annotations


class HarnessError(Exception):
    pass


class RateLimitError(HarnessError):
    pass


class AuthError(HarnessError):
    pass


class InvalidRequestError(HarnessError):
    pass


class ProviderError(HarnessError):
    pass

