from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from nano_harness.engine.tool_exec import execute_tool_calls
from nano_harness.engine.tracing import emit, span
from nano_harness.providers import resolve
from nano_harness.providers.base import Provider, parse_structured
from nano_harness.types.errors import (
    AuthError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from nano_harness.types.events import (
    Event,
    Final,
    LLMEnd,
    LLMStart,
    ToolCallEvent,
    ToolResultEvent,
)
from nano_harness.types.messages import (
    Message,
    Request,
    Response,
    RunResult,
    TextPart,
    ToolCall,
    Usage,
)
from nano_harness.types.tools import Tool

if TYPE_CHECKING:
    from nano_harness.engine.chat import Chat

# Model stop reasons that end a run without a normal answer
_NOT_OK = ("max_tokens", "refusal", "error")


def _as_messages(input: str | list[Message]) -> list[Message]:
    if isinstance(input, str):
        return [Message(role="user", parts=[TextPart(text=input)])]
    return list(input)


def _resolve(model: str | Provider) -> tuple[Provider, str]:
    if isinstance(model, str):
        return resolve(model)
    return model, getattr(model, "default_model", None) or "unknown"


async def _complete_with_retry(
    provider: Provider, req: Request, max_retries: int
) -> Response:
    for attempt in range(max_retries + 1):
        try:
            return await provider.complete(req)
        except (AuthError, InvalidRequestError):
            raise
        except (RateLimitError, ProviderError) as exc:
            if attempt == max_retries:
                raise
            delay = 2**attempt * 0.1  # 0.1s, 0.2s, 0.4s, ...
            emit("retry", attempt=attempt + 1, error=str(exc), delay=delay)
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


async def generate(
    model: str | Provider,
    messages: str | list[Message],
    *,
    system: str | None = None,
    tools: list[Tool] | None = None,
    response_format: type | None = None,
    max_tokens: int | None = None,
    max_retries: int = 0,
    timeout: float | None = None,
    **kwargs: Any,
) -> Response:
    """One model call: resolve provider, build request, call with retries."""
    provider, model_name = _resolve(model)
    req = Request(
        model=model_name,
        messages=_as_messages(messages),
        system=system,
        tools=list(tools or []),
        max_tokens=max_tokens,
        response_format=response_format,
        extra=kwargs,
    )

    async with span("llm_call"):
        emit("llm_start", model=model_name)
        start = time.time()
        try:
            async with asyncio.timeout(timeout):
                resp = await _complete_with_retry(provider, req, max_retries)
        except TimeoutError:
            raise ProviderError(f"generate() timed out after {timeout}s") from None
        emit(
            "llm_end",
            model=model_name,
            latency=time.time() - start,
            stop_reason=resp.stop_reason,
            usage=asdict(resp.usage),
        )

    if response_format is not None and resp.parsed is None:
        resp.parsed = parse_structured(resp.message.text, response_format)
    return resp


@dataclass
class Agent:
    model: str | Provider
    tools: list[Tool] = field(default_factory=list)
    system: str | None = None
    max_turns: int = 10
    max_retries: int = 2
    timeout: float | None = None
    max_tokens_total: int | None = None
    response_format: type | None = None
    on_tool_call: Callable[[ToolCall], Any] | None = None
    max_tokens: int | None = None
    options: dict = field(default_factory=dict)  # provider kwargs, e.g. reasoning

    def chat(self) -> Chat:
        """Start a new conversation with this agent."""
        from nano_harness.engine.chat import Chat

        return Chat(self)

    async def iter(self, input: str | list[Message]) -> AsyncIterator[Event]:
        """Run the loop, yielding events. The last event is always `Final`."""
        messages = _as_messages(input)
        usage = Usage()
        resp: Response | None = None
        stop = "max_turns"
        turn = 0

        async with span("agent_run"):
            for turn in range(1, self.max_turns + 1):
                yield LLMStart(turn=turn)
                resp = await generate(
                    self.model,
                    messages,
                    system=self.system,
                    tools=self.tools,
                    response_format=self.response_format,
                    max_tokens=self.max_tokens,
                    max_retries=self.max_retries,
                    **self.options,
                )
                usage = usage + resp.usage
                messages.append(resp.message)
                yield LLMEnd(turn=turn, response=resp, cumulative_usage=usage)

                total = usage.input_tokens + usage.output_tokens
                if self.max_tokens_total is not None and total > self.max_tokens_total:
                    stop = "token_budget"
                    break

                calls = [p for p in resp.message.parts if isinstance(p, ToolCall)]
                if not calls:
                    ok = resp.stop_reason not in _NOT_OK
                    stop = "end_turn" if ok else resp.stop_reason
                    break

                for call in calls:
                    yield ToolCallEvent(tool_call=call)
                results = await execute_tool_calls(
                    self.tools, calls, approve=self.on_tool_call
                )
                for result in results:
                    yield ToolResultEvent(result=result)
                messages.append(Message(role="user", parts=results))

            emit("run_end", stop_reason=stop, turns=turn, usage=asdict(usage))

        result = RunResult(
            message=resp.message if resp else Message(role="assistant"),
            history=messages,
            usage=usage,
            parsed=resp.parsed if resp and stop == "end_turn" else None,
            stop_reason=stop,  # type: ignore[arg-type]
            turns_used=turn,
        )
        yield Final(result=result)

    async def run(self, input: str | list[Message]) -> RunResult:
        """Run the loop to completion and return the result."""
        result: RunResult | None = None
        try:
            async with asyncio.timeout(self.timeout):
                async for event in self.iter(input):  # consume fully
                    if isinstance(event, Final):
                        result = event.result
        except TimeoutError:
            msg = f"Agent.run() timed out after {self.timeout}s"
            raise ProviderError(msg) from None
        if result is None:
            raise RuntimeError("Agent loop ended without a Final event")
        return result
