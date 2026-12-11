import asyncio
from dataclasses import dataclass
from typing import Literal

import pytest

from nano_harness.messages import ToolCall
from nano_harness.tools import (
    Tool,
    _type_to_json_schema,
    dataclass_to_json_schema,
    execute_tool,
    execute_tool_calls,
    tool,
)

# --- _type_to_json_schema ---


def test_schema_str():
    assert _type_to_json_schema(str) == {"type": "string"}


def test_schema_int():
    assert _type_to_json_schema(int) == {"type": "integer"}


def test_schema_float():
    assert _type_to_json_schema(float) == {"type": "number"}


def test_schema_bool():
    assert _type_to_json_schema(bool) == {"type": "boolean"}


def test_schema_list_str():
    assert _type_to_json_schema(list[str]) == {
        "type": "array",
        "items": {"type": "string"},
    }


def test_schema_list_bare():
    assert _type_to_json_schema(list) == {"type": "array"}


def test_schema_dict_bare():
    assert _type_to_json_schema(dict) == {"type": "object"}


def test_schema_dict_parameterized():
    assert _type_to_json_schema(dict[str, int]) == {"type": "object"}


def test_schema_literal_str():
    assert _type_to_json_schema(Literal["a", "b"]) == {
        "type": "string",
        "enum": ["a", "b"],
    }


def test_schema_literal_int():
    assert _type_to_json_schema(Literal[1, 2, 3]) == {
        "type": "integer",
        "enum": [1, 2, 3],
    }


def test_schema_optional_str():
    assert _type_to_json_schema(str | None) == {"type": "string"}


def test_schema_union_pipe_optional():
    assert _type_to_json_schema(str | None) == {"type": "string"}


def test_schema_nested_list():
    assert _type_to_json_schema(list[list[int]]) == {
        "type": "array",
        "items": {"type": "array", "items": {"type": "integer"}},
    }


def test_schema_unsupported_type():
    with pytest.raises(TypeError, match="Unsupported type hint"):
        _type_to_json_schema(set)


def test_schema_unsupported_union():
    with pytest.raises(TypeError, match="Unsupported type hint"):
        _type_to_json_schema(str | int)


# --- dataclass_to_json_schema ---


def test_dataclass_schema():
    @dataclass
    class Invoice:
        vendor: str
        amount: float
        currency: str
        date: str

    schema = dataclass_to_json_schema(Invoice)
    assert schema == {
        "type": "object",
        "properties": {
            "vendor": {"type": "string"},
            "amount": {"type": "number"},
            "currency": {"type": "string"},
            "date": {"type": "string"},
        },
        "required": ["vendor", "amount", "currency", "date"],
    }


def test_dataclass_schema_with_defaults():
    @dataclass
    class Config:
        name: str
        retries: int = 3
        verbose: bool = False

    schema = dataclass_to_json_schema(Config)
    assert schema["required"] == ["name"]
    assert "retries" in schema["properties"]
    assert "verbose" in schema["properties"]


def test_dataclass_schema_nested():
    @dataclass
    class Address:
        city: str
        zip_code: str

    @dataclass
    class Person:
        name: str
        address: Address

    schema = dataclass_to_json_schema(Person)
    assert schema["properties"]["address"] == {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "zip_code": {"type": "string"},
        },
        "required": ["city", "zip_code"],
    }


def test_dataclass_schema_not_dataclass():
    with pytest.raises(TypeError, match="is not a dataclass"):
        dataclass_to_json_schema(str)


# --- function parameter schema ---


def test_function_schema():
    def greet(name: str, excited: bool = False) -> str:
        pass

    t = tool(greet)
    assert t.parameters == {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "excited": {"type": "boolean"},
        },
        "required": ["name"],
    }


def test_function_schema_all_types():
    def fn(
        a: str,
        b: int,
        c: float,
        d: bool,
        e: list[str],
        f: dict,
        g: Literal["x", "y"],
        h: str | None = None,
    ) -> str:
        pass

    t = tool(fn)
    props = t.parameters["properties"]
    assert props["a"] == {"type": "string"}
    assert props["b"] == {"type": "integer"}
    assert props["c"] == {"type": "number"}
    assert props["d"] == {"type": "boolean"}
    assert props["e"] == {"type": "array", "items": {"type": "string"}}
    assert props["f"] == {"type": "object"}
    assert props["g"] == {"type": "string", "enum": ["x", "y"]}
    assert props["h"] == {"type": "string"}
    assert t.parameters["required"] == ["a", "b", "c", "d", "e", "f", "g"]


def test_function_schema_no_annotation():
    def fn(x):
        pass

    with pytest.raises(TypeError, match="no type annotation"):
        tool(fn)


# --- @tool decorator ---


def test_tool_decorator_bare():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    assert isinstance(add, Tool)
    assert add.name == "add"
    assert add.description == "Add two numbers."
    assert add.timeout is None


def test_tool_decorator_with_timeout():
    @tool(timeout=5.0)
    def slow(query: str) -> str:
        """Slow search."""
        return query

    assert isinstance(slow, Tool)
    assert slow.timeout == 5.0


# --- execute_tool ---


async def test_execute_sync_tool():
    @tool
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    call = ToolCall(id="c1", name="add", arguments={"a": 2, "b": 3})
    result = await execute_tool(add, call)
    assert result.content == "5"
    assert result.is_error is False
    assert result.call_id == "c1"


async def test_execute_async_tool():
    @tool
    async def greet(name: str) -> str:
        """Greet."""
        return f"hi {name}"

    call = ToolCall(id="c2", name="greet", arguments={"name": "world"})
    result = await execute_tool(greet, call)
    assert result.content == "hi world"
    assert result.is_error is False


async def test_execute_tool_exception():
    @tool
    def fail(x: str) -> str:
        """Fail."""
        raise ValueError("broken")

    call = ToolCall(id="c3", name="fail", arguments={"x": "test"})
    result = await execute_tool(fail, call)
    assert result.is_error is True
    assert result.content == "ValueError: broken"

    @tool
    def lookup(order_id: str) -> str:
        """Look up."""
        return {"A-1": "ok"}[order_id]

    call = ToolCall(id="c4", name="lookup", arguments={"order_id": "A-9"})
    assert (await execute_tool(lookup, call)).content == "KeyError: 'A-9'"


async def test_execute_tool_timeout():
    @tool(timeout=0.05)
    async def hang(x: str) -> str:
        """Hang."""
        await asyncio.sleep(10)
        return "never"

    call = ToolCall(id="c4", name="hang", arguments={"x": "test"})
    result = await execute_tool(hang, call)
    assert result.is_error is True
    assert "timed out" in result.content


# --- execute_tool_calls ---


async def test_execute_tool_calls_parallel():
    @tool
    def double(n: int) -> int:
        """Double."""
        return n * 2

    calls = [
        ToolCall(id="a", name="double", arguments={"n": 1}),
        ToolCall(id="b", name="double", arguments={"n": 5}),
    ]
    results = await execute_tool_calls([double], calls)
    assert len(results) == 2
    assert results[0].content == "2"
    assert results[1].content == "10"


async def test_execute_tool_calls_unknown_tool():
    calls = [ToolCall(id="x", name="missing", arguments={})]
    results = await execute_tool_calls([], calls)
    assert results[0].is_error is True
    assert "Unknown tool" in results[0].content


async def test_dict_and_list_results_are_sent_as_json():
    @tool
    def info() -> dict:
        """Info."""
        return {"temp": 4, "ok": True}

    r = await execute_tool(info, ToolCall(id="1", name="info", arguments={}))
    assert r.content == '{"temp": 4, "ok": true}'


def test_docstring_args_become_parameter_descriptions():
    @tool
    def search(query: str, limit: int = 5) -> str:
        """Search the docs.

        Args:
            query: What to look for,
                in plain words.
            limit (int): Max results.

        Returns:
            Matching snippets.
        """
        return query

    assert search.description == "Search the docs."
    props = search.parameters["properties"]
    assert props["query"]["description"] == "What to look for, in plain words."
    assert props["limit"]["description"] == "Max results."


def test_docstring_without_args_section_unchanged():
    @tool
    def ping(msg: str) -> str:
        """Ping back."""
        return msg

    assert ping.description == "Ping back."
    assert "description" not in ping.parameters["properties"]["msg"]
