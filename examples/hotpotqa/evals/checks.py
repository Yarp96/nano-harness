"""Code checks for the wiki agent.

Each `check_*` function gets the task (one line of tasks.jsonl) and the agent's
RunResult. It returns True/False or a score from 0 to 1, or None when it doesn't
apply to that task.
"""

from __future__ import annotations

import wiki


def check_read_sources(task, result):
    """Share of the question's two source pages the agent saw in a tool result.

    A page counts as seen when its opening appears in any successful tool result,
    so this works whatever the tools are called or however they show pages.
    """
    seen = " ".join(r.content for r in result.tool_results if not r.is_error)
    sources = task["sources"]
    return sum(wiki.PAGES[title][:60] in seen for title in sources) / len(sources)
