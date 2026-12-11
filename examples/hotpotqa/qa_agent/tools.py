"""The agent's wiki tools: ranked search with snippets, forgiving page lookup."""

from __future__ import annotations

import html
import math
import re
import unicodedata
from collections import Counter

import wiki

from nano_harness import tool

SEARCH_RESULTS = 5
SNIPPET_CHARS = 300
TITLE_WEIGHT = 3  # a query word in the title counts as much as 3 in the text
STOPWORDS = set(
    "a an and are as at be by did does for from had has have he her his how in is it"
    " its of on or she that the their this to was were what when where which who whom"
    " whose why with".split()
)


@tool
def search(query: str) -> str:
    """Search the wiki by keywords and return the best matching pages.

    Each result shows the page title and the start of its text, which often already
    holds the fact you need. Use names and distinctive keywords (e.g. "Lima Peru
    population"), not whole questions. Use read_page for a page's full text.

    Args:
        query: keywords, such as a person, place or work's name plus a topic word
    """
    words = _words(query)
    if not words:
        return "Empty query: give some keywords."
    scores = {title: _score(words, title) for title in _INDEX}
    ranked = [t for t in sorted(scores, key=scores.get, reverse=True) if scores[t] > 0]
    if not ranked:
        return "No matching pages. Try other keywords or spellings."
    return "\n\n".join(_snippet(t) for t in ranked[:SEARCH_RESULTS])


@tool
def read_page(title: str) -> str:
    """Read the full text of a wiki page.

    The title need not be exact: case, accents and small differences are tolerated,
    and the closest page title is used.

    Args:
        title: the page title, as shown by search
    """
    found = _find_title(title)
    if found is None:
        return f"No page close to {title!r}. Use search to find the right title."
    text = wiki.PAGES[found]
    if found != title:
        return f"[{_clean(found)}]\n{text}"
    return text


# ---- helpers ----


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", html.unescape(text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in STOPWORDS]


def _clean(title: str) -> str:
    return html.unescape(title)


def _snippet(title: str) -> str:
    text = wiki.PAGES[title]
    if len(text) > SNIPPET_CHARS:
        text = text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + " ..."
    return f"# {_clean(title)}\n{text}"


def _build_index() -> dict[str, tuple[Counter, Counter, int]]:
    return {
        title: (Counter(_words(title)), Counter(_words(text)), len(_words(text)))
        for title, text in wiki.PAGES.items()
    }


_INDEX = _build_index()
_AVG_LEN = sum(n for _, _, n in _INDEX.values()) / max(len(_INDEX), 1)
_DOC_FREQ = Counter(
    w for title_words, text_words, _ in _INDEX.values() for w in set(title_words) | set(text_words)
)
_BY_KEY = {" ".join(_words(t)): t for t in wiki.PAGES}


def _score(words: list[str], title: str) -> float:
    """BM25 over title and text, title matches weighted higher."""
    title_words, text_words, length = _INDEX[title]
    total = 0.0
    for w in set(words):
        tf = TITLE_WEIGHT * title_words[w] + text_words[w]
        if not tf:
            continue
        idf = math.log(1 + (len(_INDEX) - _DOC_FREQ[w] + 0.5) / (_DOC_FREQ[w] + 0.5))
        total += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / _AVG_LEN))
    return total


def _find_title(title: str) -> str | None:
    if title in wiki.PAGES:
        return title
    key = " ".join(_words(title))
    if key in _BY_KEY:
        return _BY_KEY[key]
    words = _words(title)
    if not words:
        return None
    best = max(_INDEX, key=lambda t: _score(words, t))
    title_words = set(_INDEX[best][0])
    return best if title_words and set(words) <= title_words | STOPWORDS else None
