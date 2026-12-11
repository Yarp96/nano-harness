"""Bench the nano-harness agent in `retail_agent/` on τ-bench retail.

Runs in the tau2-bench checkout's environment, with nano-harness installed there:

    cd ../tau2-bench
    uv pip install -e ../nano-harness
    uv run --no-sync --env-file ../nano-harness/.env python \\
        ../nano-harness/examples/tau2/run.py --num-tasks 10

τ-bench simulates the customer and grades each conversation; `--customer-llm` also
plays the judge that checks what the agent told the customer.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # retail_agent and tau_adapter

import tau_adapter
from retail_agent import agent as retail
from tau2.data_model.semantic_communication import (
    CommunicateScoring,
    SemanticCommunicateSettings,
)
from tau2.data_model.simulation import TextRunConfig
from tau2.registry import registry
from tau2.runner import run_domain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-tasks", type=int, help="the first N retail tasks")
    parser.add_argument("--task-ids", nargs="+", help="only these tasks")
    parser.add_argument("--trials", type=int, default=1, help="runs per task")
    parser.add_argument("--customer-llm", default="openai/gpt-6-luna")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--save-to", default="nano-retail")
    args = parser.parse_args()

    registry.register_agent_factory(
        lambda tools, domain_policy, **kwargs: tau_adapter.NanoAgent(
            tools, domain_policy, retail.agent, retail.TOOL_DESCRIPTIONS
        ),
        "nano",
    )
    llm_args = {"temperature": 1}  # some models only accept their default
    config = TextRunConfig(
        domain="retail",
        agent="nano",
        llm_agent=str(retail.agent.model).replace(":", "/", 1),  # for τ's records
        llm_user=args.customer_llm,
        llm_args_user=llm_args,
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(
                model=args.customer_llm, model_args=llm_args
            )
        ),
        num_trials=args.trials,
        num_tasks=args.num_tasks,
        task_ids=args.task_ids,
        max_concurrency=args.concurrency,
        save_to=args.save_to,
    )
    start = time.monotonic()
    run_domain(config)
    u = tau_adapter.usage.total
    print(
        f"\nnano-harness agent: {u.input_tokens:,} in / {u.output_tokens:,} out"
        f" tokens · {time.monotonic() - start:.0f}s"
    )


if __name__ == "__main__":
    main()
