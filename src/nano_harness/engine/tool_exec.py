from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from typing import Any

from nano_harness.engine.tracing import emit, span
from nano_harness.types.messages import ToolCall, ToolResult
from nano_harness.types.tools import Tool, _build_parameters_schema


def tool(fn: Callable | None = None, *, timeout: float | None = None) -> Any:
    def wrap(fn: Callable) -> Tool:
        schema = _build_parameters_schema(fn)
        description = inspect.getdoc(fn) or ""
        return Tool(
            name=fn.__name__,
            description=description,
            parameters=schema,
            fn=fn,
            timeout=timeout,
        )

    if fn is not None:
        return wrap(fn)
    return wrap


async def execute_tool(t: Tool, call: ToolCall) -> ToolResult:
    try:
        if inspect.iscoroutinefunction(t.fn):
            coro = t.fn(**call.arguments)
        else:
            coro = asyncio.to_thread(t.fn, **call.arguments)

        if t.timeout is not None:
            result = await asyncio.wait_for(coro, timeout=t.timeout)
        else:
            result = await coro

        is_json = isinstance(result, (dict, list))
        content = json.dumps(result) if is_json else str(result)
        return ToolResult(call_id=call.id, name=call.name, content=content)
    except TimeoutError:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            content=f"Tool '{call.name}' timed out after {t.timeout}s",
            is_error=True,
        )
    except Exception as exc:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            content=str(exc),
            is_error=True,
        )


async def execute_tool_calls(
    tools: list[Tool],
    calls: list[ToolCall],
    approve: Callable[[ToolCall], Any] | None = None,
) -> list[ToolResult]:
    """Run tool calls concurrently. Results come back in call order.

    `approve` is an optional async (ToolCall) -> bool; False skips the call.
    """
    tool_map = {t.name: t for t in tools}

    async def run_one(call: ToolCall) -> ToolResult:
        emit("tool_call", name=call.name, call_id=call.id, arguments=call.arguments)
        t = tool_map.get(call.name)
        if t is None:
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                content=f"Unknown tool: {call.name}",
                is_error=True,
            )
        elif approve is not None and not await approve(call):
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                content="Tool call denied by on_tool_call",
                is_error=True,
            )
        else:
            result = await execute_tool(t, call)
        emit(
            "tool_result",
            name=call.name,
            call_id=call.id,
            is_error=result.is_error,
            content=result.content,
        )
        return result

    async with span("tool_execution"):
        return list(await asyncio.gather(*[run_one(c) for c in calls]))
