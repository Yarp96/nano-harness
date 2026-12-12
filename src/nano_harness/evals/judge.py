"""The LLM judge: grades one run following the user's judge prompt."""

from __future__ import annotations

import json
from dataclasses import dataclass

from nano_harness.loop import generate
from nano_harness.messages import Usage

INSTRUCTIONS = """
---
You are the judge. Grade the agent's conversation below using the rubric above.
Explain your reasoning briefly first, then give a score from 0 (fails) to 1 (perfect).
"""


@dataclass
class Verdict:
    reasoning: str
    score: float


async def judge(
    model: str, prompt: str, task: dict, conversation: str
) -> tuple[Verdict, Usage]:
    """Score one run from its conversation as text (`messages.transcript`).
    Raises ValueError if the judge's reply can't be parsed."""
    details = {k: v for k, v in task.items() if k not in ("id", "input", "expected")}
    sections = [f"## Task\n{task['input']}"]
    if "expected" in task:
        sections.append(f"## Expected outcome\n{task['expected']}")
    if details:
        sections.append(f"## Task details\n{json.dumps(details, ensure_ascii=False)}")
    sections.append(f"## Conversation\n{conversation}")

    resp = await generate(
        model,
        "\n\n".join(sections),
        system=prompt.strip() + "\n" + INSTRUCTIONS,
        response_format=Verdict,
        max_retries=2,
    )
    if resp.parsed is None:
        raise ValueError(f"Judge reply is not a valid verdict: {resp.text[:200]!r}")
    verdict = resp.parsed
    verdict.score = min(1.0, max(0.0, verdict.score))
    return verdict, resp.usage
