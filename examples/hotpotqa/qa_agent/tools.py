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
LINKS = 5  # pages a read_page result previews: those its text mentions
LINK_PREVIEW = 700  # characters of each of them: most pages are shorter, shown whole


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
    # A page whose whole name is in the query comes first: the query names it
    lowered = " ".join(_words(query))
    named = {t for t in _NAMES if f" {_NAME_WORDS[t]} " in f" {lowered} "}
    scored.sort(key=lambda x: (x[1] not in named, -x[0]))
    return "\n\n".join(
        f"{title}\n  {_snippet(wiki.PAGES[title])}" for _, title in scored[:RESULTS]
    )


@tool
def read_page(title: str) -> str:
    """Read a wiki page. Ends with previews of the wiki pages its text mentions,
    like links: read one of them to follow the question to its next page.

    Args:
        title: The page's exact title, as search shows it.
    """
    text = wiki.PAGES.get(title)
    if text is None:
        return "Page not found."
    links = _mentioned(title, text)
    if not links:
        return text
    previews = "\n\n".join(
        f"{t}\n  {_snippet(wiki.PAGES[t], LINK_PREVIEW)}" for t in links
    )
    return f"{text}\n\nPages this text mentions:\n\n{previews}"


# --- Helpers ---


def _words(text: str) -> list[str]:
    """Lowercase words, without punctuation or HTML entities."""
    return re.findall(r"\w+", html.unescape(text).lower())


def _mentioned(title: str, text: str) -> list[str]:
    """Other pages whose name appears in `text`, in the order they appear."""
    own = _NAMES.get(title, (None, None))[0]
    found = {}
    for other, (name, pattern) in _NAMES.items():
        if other != title and name != own and (match := pattern.search(text)):
            found[other] = match.start()
    return sorted(found, key=found.get)[:LINKS]


def _snippet(text: str, length: int = SNIPPET) -> str:
    text = html.unescape(text)
    return text if len(text) <= length else text[:length].rsplit(" ", 1)[0] + " ..."


_INDEX = {
    title: (set(_words(title)), set(_words(text))) for title, text in wiki.PAGES.items()
}
_DF = Counter(
    w for title_words, text_words in _INDEX.values() for w in title_words | text_words
)
_IDF = {w: math.log(len(_INDEX) / df) for w, df in _DF.items()}
# A page's name in other pages' text: its title without "(film)", "(cricketer)"...,
# as whole words. One-word names need 6 letters, so "Black" doesn't link a band.
_NAMES = {
    title: (name, re.compile(rf"\b{re.escape(name)}\b"))
    for title in wiki.PAGES
    if len(name := re.sub(r" \(.*\)$", "", html.unescape(title))) >= 6 or " " in name
}
_NAME_WORDS = {title: " ".join(_words(name)) for title, (name, _) in _NAMES.items()}
