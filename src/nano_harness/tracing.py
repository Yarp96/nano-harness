"""Tracing: `span()` groups work, `emit()` records events, tracers receive them."""

from __future__ import annotations

import contextvars
import json
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Protocol, TextIO, runtime_checkable

# Global tracer and the current span (per async task, via contextvars)
_tracer: _Tracer | None = None
_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_span", default=None
)
_current_attrs: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "_current_attrs",
    default={},  # noqa: B039 - never mutated, only replaced
)


# Plain-words labels for a model call's stop reason
_STOP = {
    "tool_use": "calls tools",
    "end_turn": "answered",
    "max_tokens": "cut off (max tokens)",
    "refusal": "refused",
}


def set_tracer(*tracers: _Tracer | None) -> None:
    """Set the global tracer. Pass several to send events to all of them."""
    global _tracer
    active = [t for t in tracers if t is not None]
    _tracer = active[0] if len(active) == 1 else (_Tee(active) if active else None)


def get_tracer() -> _Tracer | None:
    """The global tracer, e.g. to put it back after replacing it for a while."""
    return _tracer


def emit(event_type: str, **data: Any) -> None:
    if _tracer is None:
        return
    event = {
        "type": event_type,
        "timestamp": time.time(),
        "span_id": _current_span.get(),
        **_current_attrs.get(),
        **data,
    }
    _tracer.on_event(event)


@asynccontextmanager
async def span(name: str, **attrs: Any):
    """Group events under a named span.

    `attrs` (e.g. chat_id="…") are added to every event emitted inside the
    span, including nested spans, so one id can filter a whole trace.
    """
    span_id = uuid.uuid4().hex[:16]
    parent_id = _current_span.get()
    token = _current_span.set(span_id)
    attrs_token = _current_attrs.set({**_current_attrs.get(), **attrs})
    start = time.time()
    emit("span_start", name=name, parent_span_id=parent_id)
    try:
        yield span_id
    finally:
        duration = time.time() - start
        emit("span_end", name=name, parent_span_id=parent_id, duration=duration)
        _current_attrs.reset(attrs_token)
        _current_span.reset(token)


# --- Tracers ---


class JSONLTracer:
    def __init__(self, path: str):
        self._file = open(path, "a")  # noqa: SIM115

    def on_event(self, event: dict[str, Any]) -> None:
        self._file.write(json.dumps(event, default=str) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class PrettyTracer:
    """Print trace events as a readable tree, one line per event:

        chat 3e219ae4 · "weather in montreal?"
        ├─ step 1 · gemini-4-hydrogen · 1.1s · 128→114 tok · calls tools
        │    → get_weather(city='Montreal')
        │    ← get_weather: 4°C and cloudy in Montreal
        ├─ step 2 · gemini-4-hydrogen · 0.8s · 291→68 tok · answered
        └─ done · end_turn · 2 steps · 419→182 tok

    `color` dims trace lines (errors in red); defaults to on for a terminal.
    """

    def __init__(self, file: TextIO | None = None, color: bool | None = None):
        self._file = file or sys.stdout
        self._color = self._file.isatty() if color is None else color
        self._names: dict[str, str] = {}  # span_id -> span name
        self._parents: dict[str, str | None] = {}  # span_id -> parent span_id
        self._steps: dict[str, int] = {}  # agent_run span_id -> steps so far

    def on_event(self, event: dict[str, Any]) -> None:
        kind, sid = event["type"], event.get("span_id")
        if kind == "span_start":
            self._names[sid] = event["name"]
            self._parents[sid] = event["parent_span_id"]
            return
        if kind == "span_end":
            for d in (self._names, self._parents, self._steps):
                d.pop(sid, None)
            return
        line = self._line(event, self._run_of(sid))
        if line is None:
            return
        if self._color:
            code = "31" if event.get("is_error") else "2"  # red / dim
            line = f"\033[{code}m{line}\033[0m"
        print(line, file=self._file, flush=True)

    def _line(self, e: dict[str, Any], run: str | None) -> str | None:
        kind = e["type"]
        bar = "│    " if run else ""
        if kind == "chat_message":
            return f'chat {e["chat_id"]} · "{_short(e["text"])}"'
        if kind == "llm_end":
            u = e["usage"]
            info = (
                f"{e['model']} · {e['latency']:.1f}s"
                f" · {u['input_tokens']}→{u['output_tokens']} tok"
                f" · {_STOP.get(e['stop_reason'], e['stop_reason'])}"
            )
            if run is None:
                return f"llm · {info}"
            self._steps[run] = self._steps.get(run, 0) + 1
            return f"├─ step {self._steps[run]} · {info}"
        if kind == "tool_call":
            args = ", ".join(f"{k}={v!r}" for k, v in e["arguments"].items())
            return f"{bar}→ {e['name']}({_short(args)})"
        if kind == "tool_result":
            mark = "✗" if e["is_error"] else "←"
            return f"{bar}{mark} {e['name']}: {_short(e['content'])}"
        if kind == "retry":
            return f"{bar}↻ retry {e['attempt']} in {e['delay']}s: {_short(e['error'])}"
        if kind == "run_end":
            u = e["usage"]
            return (
                f"└─ done · {e['stop_reason']} · {e['turns']} steps"
                f" · {u['input_tokens']}→{u['output_tokens']} tok"
            )
        if kind in ("llm_start", "run_start"):
            return None
        rest = {k: v for k, v in e.items() if k not in ("type", "timestamp", "span_id")}
        return f"{bar}{kind} {_short(rest)}"

    def _run_of(self, sid: str | None) -> str | None:
        """The enclosing agent_run span, if any."""
        while sid is not None:
            if self._names.get(sid) == "agent_run":
                return sid
            sid = self._parents.get(sid)
        return None


# --- Helpers ---


@runtime_checkable
class _Tracer(Protocol):
    def on_event(self, event: dict[str, Any]) -> None: ...


class _Tee:
    """Sends each event to several tracers (see `set_tracer`)."""

    def __init__(self, tracers: list[_Tracer]):
        self.tracers = tracers

    def on_event(self, event: dict[str, Any]) -> None:
        for t in self.tracers:
            t.on_event(event)


def _short(value: Any, limit: int = 80) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"
