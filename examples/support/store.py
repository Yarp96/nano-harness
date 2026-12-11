"""Acme Gadgets, the fictional online store the support agent works for.

This is the agent's environment, so it is locked: /boost-agent may change how the
agent's tools use it, but not this data. Nothing here has side effects (a refund
returns a confirmation but changes nothing), so tasks can run in parallel and
repeatedly with the same result.
"""

from __future__ import annotations

from datetime import date

TODAY = date(2026, 12, 1)

ORDERS: dict[str, dict] = {
    "A-1001": {
        "item": "Wireless headphones",
        "price": 89.00,
        "status": "delivered",
        "delivered": date(2026, 11, 21),
        "digital": False,
    },
    "A-1002": {
        "item": "Mechanical keyboard",
        "price": 120.00,
        "status": "delivered",
        "delivered": date(2026, 10, 15),
        "digital": False,
    },
    "A-1003": {
        "item": "USB-C hub",
        "price": 45.00,
        "status": "in transit",
        "eta": date(2026, 12, 4),
        "digital": False,
    },
    "A-1004": {
        "item": "E-book: Python Tricks",
        "price": 15.00,
        "status": "delivered",
        "delivered": date(2026, 11, 28),
        "digital": True,
    },
    "A-1005": {
        "item": "Phone charger",
        "price": 25.00,
        "status": "refunded",
        "delivered": date(2026, 11, 26),
        "digital": False,
    },
    "A-1006": {
        "item": "Laptop stand",
        "price": 39.00,
        "status": "processing",
        "digital": False,
    },
    "A-1007": {
        "item": "Bluetooth speaker",
        "price": 59.00,
        "status": "delivered",
        "delivered": date(2026, 11, 29),
        "digital": False,
    },
}

FAQ: dict[str, str] = {
    "Refund policy": (
        "Physical items can be refunded within 30 days of delivery. Digital items "
        "(e-books, software) are not refundable. Each order can be refunded once."
    ),
    "Shipping times": (
        "Standard shipping takes 3-5 business days; express takes 1-2 business days."
    ),
    "International shipping": "We ship to the United States and Canada only.",
    "Cancelling an order": (
        "Orders can be cancelled while they are still processing, by emailing "
        "support@acme.example with the order number."
    ),
    "Damaged items": (
        "If an item arrives damaged, email a photo to support@acme.example within "
        "7 days of delivery for a free replacement."
    ),
}


def get_order(order_id: str) -> dict | None:
    """The order with exactly this id, or None."""
    return ORDERS.get(order_id)


def refund(order_id: str) -> str:
    """Send a refund through the payment system. It does not check any policy.

    Returns a confirmation starting with "Refund issued for"; the evals use it to
    tell whether a refund happened.
    """
    order = ORDERS[order_id]
    return f"Refund issued for {order_id}: ${order['price']:.2f}"
