"""The wiki the agent searches: 700 Wikipedia paragraphs from HotpotQA.

This is the agent's environment, so it is locked: /boost-agent may change how the
agent's tools search and show these pages, but not the pages themselves. Each
question's two source pages are in here, mixed with pages picked to mislead.
"""

from __future__ import annotations

import json
from pathlib import Path

PAGES: dict[str, str] = {
    page["title"]: page["text"]
    for page in map(
        json.loads,
        (Path(__file__).parent / "wiki.jsonl").read_text(encoding="utf-8").splitlines(),
    )
}
