# Example: support agent

A customer support agent for **Acme Gadgets**, a fictional online store. It is the
example target for `/boost-agent`: a deliberately simple first version with clear
room to improve.

| Path | What | Editable by `/boost-agent` |
|---|---|---|
| `support_agent/` | the agent: `agent.py`, `tools.py`, `system.md` | yes |
| `store.py` | the store's orders, FAQ and refund function (no side effects) | no |
| `evals/tasks.jsonl` | 16 customer messages, with expected outcomes | no |
| `evals/judge_prompt.md` | how the judge grades a conversation | no |
| `evals/checks.py` | code checks: right refund decision, required terms mentioned | no |
| `harness.toml` | models, budget, what's editable | no |

Weak spots in the first version, on purpose:
- `lookup_order` only accepts the exact id format (`A-1003`, not `1003` or `#1003`).
- `issue_refund` doesn't check the refund policy, and the agent isn't told it.
- `search_faq` only matches FAQ titles ("return policy" finds nothing).
- The system prompt is one line and doesn't give today's date.
