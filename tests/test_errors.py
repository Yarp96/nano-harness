import pytest

from nano_harness.types.errors import (
    AuthError,
    HarnessError,
    InvalidRequestError,
    InvalidResponseError,
    ProviderError,
    RateLimitError,
    TokenBudgetExceeded,
)


def test_all_subclass_harness_error():
    for cls in (
        RateLimitError,
        AuthError,
        InvalidRequestError,
        InvalidResponseError,
        ProviderError,
        TokenBudgetExceeded,
    ):
        assert issubclass(cls, HarnessError)


def test_invalid_response_carries_raw():
    raw = {"unexpected": "data"}
    err = InvalidResponseError("bad response", raw=raw)
    assert str(err) == "bad response"
    assert err.raw is raw


def test_catch_harness_error():
    with pytest.raises(HarnessError):
        raise RateLimitError("too fast")
