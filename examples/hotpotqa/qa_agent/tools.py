"""The agent's wiki tools: a plain first version."""

from __future__ import annotations

import wiki

from nano_harness import tool


@tool
def search(query: str) -> str:
    """Search the wiki."""
    words = set(query.lower().split())
    ranked = sorted(
        wiki.PAGES,
        key=lambda t: -len(words & set(f"{t} {wiki.PAGES[t]}".lower().split())),
    )
    return "\n".join(ranked[:3])


@tool
def read_page(title: str) -> str:
    """Read a wiki page."""
    return wiki.PAGES.get(title, "Page not found.")
