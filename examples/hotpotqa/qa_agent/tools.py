"""The agent's wiki tools: a plain first version."""

from __future__ import annotations

import math
import re
from collections import Counter

import wiki

from nano_harness import tool

SEARCH_RESULTS = 5
SNIPPET_CHARS = 200
TITLE_WEIGHT = 3
MAX_LINKS = 5
MIN_LINK_CHARS = 5


@tool
def search(query: str) -> str:
    """Search the wiki by keywords. Returns the best-matching page titles, each with
    the start of its text.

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
    """Read a wiki page. Ends with previews of the wiki pages it mentions, like
    the links on a web page, to follow a chain to the next page, and of the pages
    that mention it, like "What links here"."""
    text = wiki.PAGES.get(title)
    if text is None:
        return "Page not found."
    links = _linked_pages(title, text)
    if links:
        text += "\n\nLinked pages:\n" + _previews(links)
    mentions = _BACKLINKS.get(title, [])[:MAX_LINKS]
    if mentions:
        text += "\n\nPages that mention it:\n" + _previews(mentions)
    return text


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _linked_pages(title: str, text: str) -> list[str]:
    linked = []
    for match in _LINK_PATTERN.finditer(text):
        target = _LINK_TARGETS[match.group(0)]
        if target != title and target not in linked:
            linked.append(target)
    return linked[:MAX_LINKS]


def _previews(titles: list[str]) -> str:
    return "\n".join(f"- {t}: {wiki.PAGES[t][:SNIPPET_CHARS]}" for t in titles)


def _backlinks() -> dict[str, list[str]]:
    """For each page, the pages whose text links to it."""
    backlinks: dict[str, list[str]] = {}
    for title, text in wiki.PAGES.items():
        for target in {_LINK_TARGETS[m.group(0)] for m in _LINK_PATTERN.finditer(text)}:
            if target != title:
                backlinks.setdefault(target, []).append(title)
    return backlinks


def _link_targets() -> dict[str, str]:
    """The text that links to each page: its title, and its title without a
    trailing "(...)" when no other page shares that name."""
    targets = {t: t for t in wiki.PAGES if len(t) >= MIN_LINK_CHARS}
    bases = Counter(re.sub(r" \(.*\)$", "", t) for t in wiki.PAGES)
    for t in wiki.PAGES:
        base = re.sub(r" \(.*\)$", "", t)
        if base != t and bases[base] == 1 and len(base) >= MIN_LINK_CHARS:
            targets.setdefault(base, t)
    return targets


def _page_terms(title: str) -> Counter:
    terms = Counter(_words(wiki.PAGES[title]))
    for w in _words(title):
        terms[w] += TITLE_WEIGHT
    return terms


_TERMS = {title: _page_terms(title) for title in wiki.PAGES}
_DOC_FREQ = Counter(w for terms in _TERMS.values() for w in terms)
_IDF = {w: math.log(len(_TERMS) / df) for w, df in _DOC_FREQ.items()}
_LINK_TARGETS = _link_targets()
_LINK_PATTERN = re.compile(
    "|".join(
        rf"(?<!\w){re.escape(k)}(?!\w)"
        for k in sorted(_LINK_TARGETS, key=len, reverse=True)
    )
)
_BACKLINKS = _backlinks()
