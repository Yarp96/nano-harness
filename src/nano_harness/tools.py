"""Tools: the @tool decorator, JSON schemas from type hints, and execution.

Also the reverse direction for structured output: JSON back into dataclasses.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import types as _types
from collections.abc import Callable
from dataclasses import MISSING, dataclass, fields, is_dataclass
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from nano_harness.messages import ToolCall, ToolResult
from nano_harness.tracing import emit, span


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable
    timeout: float | None = None


def tool(fn: Callable | None = None, *, timeout: float | None = None) -> Any:
    """Turn a typed function into a Tool. Use as `@tool` or `@tool(timeout=10)`.

    The docstring becomes the tool description; a Google-style `Args:` section
    becomes per-parameter descriptions in the schema.
    """

    def wrap(fn: Callable) -> Tool:
        description, arg_docs = _split_docstring(inspect.getdoc(fn) or "")
        return Tool(
            name=fn.__name__,
            description=description,
            parameters=_build_parameters_schema(fn, arg_docs),
            fn=fn,
            timeout=timeout,
        )

    return wrap(fn) if fn is not None else wrap


def _split_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (description, {param: description})."""
    lines = doc.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.strip() in ("Args:", "Arguments:")),
        None,
    )
    if start is None:
        return doc, {}

    body = []
    for line in lines[start + 1 :]:
        if line.strip() and not line[0].isspace():  # next section, e.g. Returns:
            break
        body.append(line)
    indents = [len(line) - len(line.lstrip()) for line in body if line.strip()]
    base = min(indents, default=0)

    args: dict[str, str] = {}
    current = None
    for line in body:
        if not line.strip():
            continue
        entry = re.match(r"(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)", line.strip())
        if len(line) - len(line.lstrip()) == base and entry:
            current = entry[1]
            args[current] = entry[2]
        elif current:  # continuation line
            args[current] += " " + line.strip()
    return "\n".join(lines[:start]).strip(), args


# --- JSON schema from type hints ---


def _type_to_json_schema(hint: Any) -> dict:
    if hint is str:
        return {"type": "string"}
    if hint is int:
        return {"type": "integer"}
    if hint is float:
        return {"type": "number"}
    if hint is bool:
        return {"type": "boolean"}

    origin = get_origin(hint)
    args = get_args(hint)

    if hint is dict or origin is dict:
        return {"type": "object"}

    if hint is list or origin is list:
        if args:
            return {"type": "array", "items": _type_to_json_schema(args[0])}
        return {"type": "array"}

    if origin is Literal:
        values = list(args)
        if all(isinstance(v, str) for v in values):
            return {"type": "string", "enum": values}
        if all(isinstance(v, int) for v in values):
            return {"type": "integer", "enum": values}
        return {"enum": values}

    if origin is Union or origin is _types.UnionType:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1 and len(args) == 2:
            return _type_to_json_schema(non_none[0])
        raise TypeError(f"Unsupported type hint: {hint}")

    if is_dataclass(hint):
        return dataclass_to_json_schema(hint)

    raise TypeError(f"Unsupported type hint: {hint}")


def _build_parameters_schema(
    fn: Callable, arg_docs: dict[str, str] | None = None
) -> dict:
    hints = get_type_hints(fn)
    arg_docs = arg_docs or {}
    sig = inspect.signature(fn)

    properties: dict[str, dict] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue

        hint = hints.get(name)
        if hint is None:
            raise TypeError(f"Parameter '{name}' has no type annotation")

        properties[name] = _type_to_json_schema(hint)
        if name in arg_docs:
            properties[name]["description"] = arg_docs[name]

        if param.default is inspect.Parameter.empty:
            required.append(name)

    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def dataclass_to_json_schema(cls: type) -> dict:
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")

    hints = get_type_hints(cls)
    properties: dict[str, dict] = {}
    required: list[str] = []

    for f in fields(cls):
        properties[f.name] = _type_to_json_schema(hints[f.name])
        if f.default is MISSING and f.default_factory is MISSING:
            required.append(f.name)

    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


# --- JSON back into dataclasses (structured output) ---


def parse_structured(data: str | dict | None, response_format: type) -> Any:
    """Build a `response_format` instance from JSON text or a dict.

    Returns None on any failure so the caller can decide how to recover.
    """
    if not data:
        return None
    try:
        if isinstance(data, str):
            data = json.loads(data)
        return _convert(data, response_format)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _convert(value: Any, hint: Any) -> Any:
    """Turn decoded JSON into `hint`, building nested dataclasses.

    Raises TypeError/ValueError when the value doesn't match the type.
    """
    origin, args = get_origin(hint), get_args(hint)
    if origin is Union or origin is _types.UnionType:  # Optional[T]
        if value is None and type(None) in args:
            return None
        return _convert(value, next(a for a in args if a is not type(None)))
    if is_dataclass(hint):
        if not isinstance(value, dict):
            raise TypeError(f"expected object for {hint.__name__}, got {value!r}")
        hints = get_type_hints(hint)
        return hint(
            **{
                f.name: _convert(value[f.name], hints[f.name])
                for f in fields(hint)
                if f.name in value
            }
        )
    if hint is list or origin is list:
        if not isinstance(value, list):
            raise TypeError(f"expected list, got {value!r}")
        return [_convert(v, args[0]) for v in value] if args else value
    if origin is Literal:
        if value not in args:
            raise ValueError(f"{value!r} not one of {args}")
        return value
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)  # JSON has no int/float distinction
    base = origin or hint
    if base in (str, int, float, bool, dict) and (
        not isinstance(value, base) or (base is int and isinstance(value, bool))
    ):
        raise TypeError(f"expected {base.__name__}, got {value!r}")
    return value


# --- Execution ---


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
