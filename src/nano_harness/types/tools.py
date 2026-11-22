from __future__ import annotations

import inspect
import types as _types
from collections.abc import Callable
from dataclasses import MISSING, dataclass, fields, is_dataclass
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable
    timeout: float | None = None

    def to_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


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


def _build_parameters_schema(fn: Callable) -> dict:
    hints = get_type_hints(fn)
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
