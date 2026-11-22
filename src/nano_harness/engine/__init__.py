"""Engine: loop, tool execution, tracing."""

from nano_harness.engine.loop import Agent, generate
from nano_harness.engine.tool_exec import execute_tool, execute_tool_calls, tool
from nano_harness.engine.tracing import (
    ConsoleTracer,
    JSONLTracer,
    NoopTracer,
    emit,
    get_tracer,
    set_tracer,
    span,
)

__all__ = [
    "Agent",
    "ConsoleTracer",
    "JSONLTracer",
    "NoopTracer",
    "emit",
    "execute_tool",
    "execute_tool_calls",
    "generate",
    "get_tracer",
    "set_tracer",
    "span",
    "tool",
]
