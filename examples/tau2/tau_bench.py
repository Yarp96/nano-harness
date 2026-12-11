"""nh adapter for τ-bench retail: the train tasks, each run one simulated
conversation that τ-bench grades (the store's database at the end, and what the
customer was told).

The 40 test tasks stay out of it: measure them separately, before and after a
boost, so /boost-agent never sees them.
"""

from __future__ import annotations

import asyncio
import sys

import tau_adapter
from loguru import logger
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.semantic_communication import (
    CommunicateScoring,
    SemanticCommunicateSettings,
)
from tau2.data_model.simulation import TextRunConfig
from tau2.registry import registry
from tau2.runner import get_tasks, run_single_task

from nano_harness import Agent
from nano_harness.boost.adapter import Run
from nano_harness.messages import Usage

DOMAIN = "retail"
SPLIT = "train"
# The simulated customer, also the judge of what it was told. Luna quit too
# early (right after confirming a change), so a stronger model plays it.
CUSTOMER_LLM = "openai/gpt-6.1-terra"
LLM_ARGS = {"temperature": 1, "reasoning_effort": "low"}  # as τ-bench's own setup
AGENT_NAME = "nano"

logger.remove()  # τ-bench logs every step at DEBUG level
logger.add(sys.stderr, level="WARNING")

_tasks = {t.id: t for t in get_tasks(DOMAIN, task_split_name=SPLIT)}
_current: dict = {}  # the agent being benched and its loop, for the factory


def tasks() -> list[dict]:
    return [{"id": task_id} for task_id in _tasks]


async def run(agent: Agent, task: dict) -> Run:
    _current.update(agent=agent, loop=asyncio.get_running_loop())
    sim = await asyncio.to_thread(run_single_task, _config(agent), _tasks[task["id"]])
    return _to_run(sim)


# --- Helpers ---


def _factory(tools, domain_policy, **kwargs):
    # The copy of the agent module that nh just loaded (main folder or worktree)
    from retail_agent import agent as module

    return tau_adapter.NanoAgent(
        tools,
        domain_policy,
        _current["agent"],
        module.TOOL_DESCRIPTIONS,
        loop=_current["loop"],
    )


# nh imports this module again for each version: register this copy's factory
registry._agent_factories.pop(AGENT_NAME, None)
registry.register_agent_factory(_factory, AGENT_NAME)


def _config(agent: Agent) -> TextRunConfig:
    return TextRunConfig(
        domain=DOMAIN,
        agent=AGENT_NAME,
        llm_agent=str(agent.model).replace(":", "/", 1),  # for τ-bench's records
        llm_user=CUSTOMER_LLM,
        llm_args_user=LLM_ARGS,
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(model=CUSTOMER_LLM, model_args=LLM_ARGS)
        ),
        num_trials=1,
        max_concurrency=1,
    )


def _to_run(sim) -> Run:
    lines: list[str] = []
    names: dict[str, str] = {}  # tool call id -> name
    agent_usage, customer_usage = Usage(), Usage()
    answer = ""
    turns = 0
    for m in sim.messages or []:
        if isinstance(m, UserMessage):
            lines.append(f"customer: {m.content or ''}")
            customer_usage = customer_usage + _usage(m.usage)
        elif isinstance(m, AssistantMessage):
            turns += 1
            agent_usage = agent_usage + _usage(m.usage)
            if m.content:
                lines.append(f"agent: {m.content}")
                answer = m.content
            for c in m.tool_calls or []:
                names[c.id] = c.name
                args = ", ".join(f"{k}={v!r}" for k, v in c.arguments.items())
                lines.append(f"agent → {c.name}({args})")
        elif isinstance(m, ToolMessage | MultiToolMessage):
            results = m.tool_messages if isinstance(m, MultiToolMessage) else [m]
            for r in results:
                error = " (error)" if r.error else ""
                lines.append(f"tool {names.get(r.id, '?')}{error}: {r.content or ''}")

    info = sim.reward_info
    details: dict = {}
    if info is not None:
        if info.db_check is not None:
            details["database"] = (
                "matches the expected end state"
                if info.db_check.db_match
                else "differs from the expected end state"
            )
        told = info.communicate_checks or []
        if told:
            missing = [c.info for c in told if not c.met]
            details["told the customer"] = f"{len(told) - len(missing)}/{len(told)}"
            if missing:
                details["not told"] = missing
        actions = info.action_checks or []
        if actions:
            missed = [
                f"{c.action.name}({c.action.arguments})"
                for c in actions
                if not c.action_match
            ]
            details["reference actions done"] = (
                f"{len(actions) - len(missed)}/{len(actions)}"
            )
            if missed:
                details["reference actions missed"] = missed
    stop = getattr(sim.termination_reason, "value", sim.termination_reason)
    score = info.reward if info is not None else None
    error = None if info is not None else "τ-bench didn't grade this run"
    if turns <= 1 and str(stop) == "user_stop":
        # The simulated customer quit before the agent could act: its mistake, not
        # the agent's, so the run isn't graded
        score = None
        error = "the simulated customer ended the conversation at once"
    return Run(
        score=score,
        transcript="\n".join(lines),
        answer=answer,
        details=details,
        usage=agent_usage,
        eval_usage=customer_usage,
        stop_reason=str(stop),
        turns=turns,
        error=error,
    )


def _usage(raw: dict | None) -> Usage:
    raw = raw or {}
    return Usage(
        input_tokens=int(raw.get("prompt_tokens") or 0),
        output_tokens=int(raw.get("completion_tokens") or 0),
    )
