from __future__ import annotations

import pytest

from nano_harness import providers, tracing
from tests.live._helpers import KEYS, PROVIDERS, has_key, model_string


@pytest.fixture(autouse=True)
async def _fresh_clients():
    # SDK clients bind to the event loop they were created on; pytest-asyncio
    # gives each test its own loop, so close and drop cached provider instances.
    providers.clear()
    yield
    await providers.aclose()
    providers.clear()
    tracing.set_tracer(None)


@pytest.fixture(params=PROVIDERS)
def provider(request) -> str:
    if not has_key(request.param):
        pytest.skip(f"{KEYS[request.param]} not set")
    return request.param


@pytest.fixture
def model(provider: str) -> str:
    return model_string(provider)
