"""The agent under test on τ-bench retail: the part /boost-agent may change.

τ-bench owns the tools (and runs them), the store, the policy, the simulated
customer and the grading. This file decides how the model is asked: the
instructions around the policy, the tool descriptions it sees, and its settings.
"""

from nano_harness import Agent

# τ-bench's policy document goes where {policy} is
INSTRUCTIONS = """You are a customer service agent for an online retail store.
Follow the policy below. Use the tools to look things up and to act.

Transferring to a human agent ends the conversation, so it's the last resort:
- When part of a request can't be done with your tools or isn't allowed (a lost
  package, a special order, a stock notification), say so plainly and carry on with
  the parts you can do.
- Transfer only when the customer asks for a human, or when nothing they want can be
  done with your tools.
- Never transfer in the middle of a task you can still complete.

## Policy

{policy}
"""

# Tool name -> the description the model sees instead of τ-bench's own
TOOL_DESCRIPTIONS: dict[str, str] = {}

agent = Agent(model="openai:gpt-6-luna", system=INSTRUCTIONS)
