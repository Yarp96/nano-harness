from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from nano_harness import providers, tracing
from nano_harness.providers.base import BaseProvider
from tests.live._helpers import KEYS, PROVIDERS, has_key, model_string

FIXTURES = Path(__file__).parent.parent / "fixtures"

# Live tests whose raw responses `--record` saves (one file per model call).
# A small set that covers every response shape the adapters parse.
RECORDED_TESTS = {
    "test_generate_text",
    "test_max_tokens_stop_reason",
    "test_parallel_tool_calls",
    "test_tool_error_is_reported_to_model",
    "test_structured_output",
    "test_reasoning_tool_loop_round_trips",
    "test_image_input",
}


@pytest.fixture(autouse=True)
def _record(request, monkeypatch):
    """With --record, save each raw provider response of RECORDED_TESTS to
    tests/fixtures/<provider>/<test>_<n>.json (replayed by test_fixtures.py)."""
    name = request.node.originalname
    if not request.config.getoption("--record") or name not in RECORDED_TESTS:
        return
    folder = FIXTURES / request.node.callspec.params["provider"]
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{name}_*.json"):  # replace the previous recording
        old.unlink()

    count = itertools.count(1)
    original = BaseProvider.complete

    async def complete(self, req):
        resp = await original(self, req)
        path = folder / f"{name}_{next(count):02d}.json"
        # by_alias: use API field names (OpenAI's SDK stores "schema" as "schema_")
        raw_json = resp.raw.model_dump_json(indent=1, exclude_none=True, by_alias=True)
        path.write_text(raw_json, encoding="utf-8")
        return resp

    monkeypatch.setattr(BaseProvider, "complete", complete)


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
