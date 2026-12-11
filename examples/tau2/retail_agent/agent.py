"""The agent under test on τ-bench retail: the part /boost-agent may change.

τ-bench owns the tools (and runs them), the store, the policy, the simulated
customer and the grading. This file decides how the model is asked: the
instructions around the policy, the tool descriptions it sees, and its settings.
"""

from nano_harness import Agent

# τ-bench's policy document goes where {policy} is
INSTRUCTIONS = """You are a customer service agent for an online retail store.
Follow the policy below. Use the tools to look things up and to act.

## Policy

{policy}
"""

# Tool name -> the description the model sees instead of τ-bench's own
TOOL_DESCRIPTIONS: dict[str, str] = {}

agent = Agent(model="openai:gpt-6-luna", system=INSTRUCTIONS)
