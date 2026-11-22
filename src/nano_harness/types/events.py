from __future__ import annotations

from dataclasses import dataclass

from nano_harness.types.messages import (
    Response,
    RunResult,
    ToolCall,
    ToolResult,
    Usage,
)


@dataclass
class LLMStart:
    turn: int


@dataclass
class LLMEnd:
    turn: int
    response: Response
    cumulative_usage: Usage


@dataclass
class ToolCallEvent:
    tool_call: ToolCall


@dataclass
class ToolResultEvent:
    result: ToolResult


@dataclass
class Final:
    result: RunResult


Event = LLMStart | LLMEnd | ToolCallEvent | ToolResultEvent | Final
