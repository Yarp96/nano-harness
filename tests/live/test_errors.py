from __future__ import annotations

import pytest

from nano_harness.providers import resolve
from nano_harness.types.errors import AuthError, InvalidRequestError
from nano_harness.types.messages import Request
from tests.live._helpers import MODELS, user

pytestmark = pytest.mark.live


async def test_bad_api_key_raises_auth_error(provider):
    p, model = resolve(f"{provider}:{MODELS[provider]}", api_key="invalid-key-123")
    try:
        with pytest.raises(AuthError):
            await p.complete(
                Request(model=model, messages=[user("hi")], max_tokens=16)
            )
    finally:
        await p.aclose()


async def test_unknown_model_raises_invalid_request(provider):
    p, _ = resolve(f"{provider}:x")
    with pytest.raises(InvalidRequestError):
        await p.complete(
            Request(model="no-such-model-xyz", messages=[user("hi")], max_tokens=16)
        )
