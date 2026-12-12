"""The agent's wiki tools: a plain first version."""

from __future__ import annotations

import math
import re
from collections import Counter

import wiki

from nano_harness import tool

SEARCH_RESULTS = 5
SNIPPET_CHARS = 700
TITLE_WEIGHT = 3


@tool
def search(query: str) -> str:
    """Search the wiki by keywords. Returns the best-matching pages, each with its
    text (long pages are cut; read_page gives the whole page).

    Args:
        query: keywords, e.g. a name or a few distinctive words; quotes and
            operators are ignored.
    """
    words = set(_words(query))
    scored = [
        (sum(_IDF.get(w, 0) * min(terms[w], 3) for w in words), title)
        for title, terms in _TERMS.items()
    ]
    ranked = [t for score, t in sorted(scored, key=lambda s: -s[0]) if score > 0]
    if not ranked:
        return "No results."
    return "\n\n".join(
        f"{t}: {wiki.PAGES[t][:SNIPPET_CHARS]}" for t in ranked[:SEARCH_RESULTS]
    )


@tool
def read_page(title: str) -> str:
    """Read a wiki page."""
    return wiki.PAGES.get(title, "Page not found.")


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _page_terms(title: str) -> Counter:
    terms = Counter(_words(wiki.PAGES[title]))
    for w in _words(title):
        terms[w] += TITLE_WEIGHT
    return terms


_TERMS = {title: _page_terms(title) for title in wiki.PAGES}
_DOC_FREQ = Counter(w for terms in _TERMS.values() for w in terms)
_IDF = {w: math.log(len(_TERMS) / df) for w, df in _DOC_FREQ.items()}
