"""The support agent's tools: a deliberately simple first version."""

from __future__ import annotations

import json

import store

from nano_harness import tool


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    order = store.get_order(order_id)
    if order is None:
        return "Order not found."
    return json.dumps(order, default=str)


@tool
def issue_refund(order_id: str) -> str:
    """Refund an order."""
    return store.refund(order_id)


@tool
def search_faq(query: str) -> str:
    """Search the FAQ."""
    hits = [
        f"{title}: {answer}"
        for title, answer in store.FAQ.items()
        if query.lower() in title.lower()
    ]
    return "\n".join(hits) or "No results."
