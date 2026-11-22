"""Continue a conversation started on one provider with another provider."""

from __future__ import annotations

import itertools

import pytest

from nano_harness import generate
from tests.live._helpers import (
    KEYS,
    PROVIDERS,
    REASONING,
    has_key,
    make_weather_tool,
    model_string,
    tool_loop,
    user,
)

pytestmark = pytest.mark.live

PAIRS = list(itertools.permutations(PROVIDERS, 2))


@pytest.mark.parametrize("reasoning", [False, True], ids=["plain", "reasoning"])
@pytest.mark.parametrize(("src", "dst"), PAIRS, ids=[f"{s}->{d}" for s, d in PAIRS])
async def test_handoff(src, dst, reasoning):
    for p in (src, dst):
        if not has_key(p):
            pytest.skip(f"{KEYS[p]} not set")

    kw = REASONING[src] if reasoning else {}
    _, history = await tool_loop(
        model_string(src),
        [user("What's the weather in Montreal? Use the tool.")],
        [make_weather_tool([])],
        **kw,
    )
    resp = await generate(
        model_string(dst),
        [*history, user("Repeat the temperature you found, digits and unit only.")],
    )
    assert "7" in resp.text
