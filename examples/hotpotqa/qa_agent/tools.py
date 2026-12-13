"""The agent's wiki tools."""

from __future__ import annotations

import html
import math
import re
from collections import Counter

import wiki

from nano_harness import tool

RESULTS = 5  # pages a search returns
SNIPPET = 200  # characters of each page shown in the results
TITLE_WEIGHT = 2.0  # a query word in the title counts this much more


@tool
def search(query: str) -> str:
    """Search the wiki. Returns the best matching pages, each with its exact title
    (pass it to read_page) and the start of its text.

    Args:
        query: Key words: names, titles, places. Rare words matter most.
    """
    words = set(_words(query))
    if not words:
        return "Empty query: give some key words."
    scored = []
    for title, (title_words, text_words) in _INDEX.items():
        score = sum(
            _IDF.get(w, 0.0) * (1 + TITLE_WEIGHT * (w in title_words))
            for w in words
            if w in text_words or w in title_words
        )
        if score > 0:
            scored.append((score, title))
    if not scored:
        return "No page matches: try other words."
    scored.sort(key=lambda x: -x[0])
    return "\n\n".join(
        f"{title}\n  {_snippet(wiki.PAGES[title])}" for _, title in scored[:RESULTS]
    )


@tool
def read_page(title: str) -> str:
    """Read a wiki page."""
    return wiki.PAGES.get(title, "Page not found.")


# --- Helpers ---


def _words(text: str) -> list[str]:
    """Lowercase words, without punctuation or HTML entities."""
    return re.findall(r"\w+", html.unescape(text).lower())


def _snippet(text: str) -> str:
    text = html.unescape(text)
    return text if len(text) <= SNIPPET else text[:SNIPPET].rsplit(" ", 1)[0] + " ..."


_INDEX = {
    title: (set(_words(title)), set(_words(text))) for title, text in wiki.PAGES.items()
}
_DF = Counter(
    w for title_words, text_words in _INDEX.values() for w in title_words | text_words
)
_IDF = {w: math.log(len(_INDEX) / df) for w, df in _DF.items()}
