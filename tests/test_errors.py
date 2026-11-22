import pytest

from nano_harness.errors import (
    AuthError,
    HarnessError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)


def test_all_subclass_harness_error():
    for cls in (
        RateLimitError,
        AuthError,
        InvalidRequestError,
        ProviderError,
    ):
        assert issubclass(cls, HarnessError)


def test_catch_harness_error():
    with pytest.raises(HarnessError):
        raise RateLimitError("too fast")
