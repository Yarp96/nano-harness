"""Code checks for the support agent.

Each `check_*` function gets the task (one line of tasks.jsonl) and the agent's
RunResult. It returns True/False or a score from 0 to 1, or None when it doesn't
apply to that task.
"""

from __future__ import annotations


def check_refund_decision(task, result):
    """A refund is issued exactly when the task expects one."""
    if "refund" not in task:
        return None
    refunded = any(
        not r.is_error and "Refund issued for" in r.content
        for r in result.tool_results
    )
    return refunded == task["refund"]


def check_mentions(task, result):
    """The final answer mentions each required term (share of terms found)."""
    terms = task.get("must_mention")
    if not terms:
        return None
    answer = result.text.lower()
    return sum(term.lower() in answer for term in terms) / len(terms)
