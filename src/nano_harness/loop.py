"""The agent loop (`Agent`) and a single model call (`generate`)."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from nano_harness.errors import (
    AuthError,
    HarnessError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from nano_harness.events import (
    Event,
    Final,
    LLMEnd,
    LLMStart,
    ToolCallEvent,
    ToolResultEvent,
)
from nano_harness.messages import (
    Message,
    ReasoningPart,
    Request,
    Response,
    RunResult,
    TextPart,
    ToolCall,
    Usage,
)
from nano_harness.providers import resolve
from nano_harness.providers.base import BaseProvider, Provider
from nano_harness.tools import Tool, execute_tool_calls, parse_structured
from nano_harness.tracing import emit, span

if TYPE_CHECKING:
    from nano_harness.chat import Chat

# Retry waits double each attempt (1s, 2s, 4s, ...) up to the cap, with jitter so
# concurrent runs don't retry in lockstep. A provider's retry-after wins if given.
RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 30.0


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
    temperature: float | None = None
    options: dict = field(default_factory=dict)  # provider kwargs, e.g. reasoning

    async def iter(self, input: str | list[Message]) -> AsyncIterator[Event]:
        """Run the loop, yielding events. The last event is always `Final`.

        If the run fails (provider error, timeout), the error is raised with
        `error.result`: the partial RunResult so far, with stop_reason "error".
        """
        if isinstance(input, str):
            messages = [Message(role="user", parts=[TextPart(text=input)])]
        else:
            messages = list(input)
        usage = Usage()
        resp: Response | None = None
        stop = "max_turns"
        turn = 0
        deadline = None
        if self.timeout is not None:
            deadline = asyncio.get_running_loop().time() + self.timeout

        def result(stop_reason: str) -> RunResult:
            return RunResult(
                message=resp.message if resp else Message(role="assistant"),
                history=messages,
                usage=usage,
                parsed=resp.parsed if resp and stop_reason == "end_turn" else None,
                stop_reason=stop_reason,  # type: ignore[arg-type]
                turns_used=turn,
            )

        async with span("agent_run"):
            emit(
                "run_start",
                input=messages[-1].text if messages else "",
                system=self.system,
            )
            try:
                for turn in range(1, self.max_turns + 1):
                    yield LLMStart(turn=turn)
                    async with asyncio.timeout_at(deadline):
                        resp = await generate(
                            self.model,
                            messages,
                            system=self.system,
                            tools=self.tools,
                            response_format=self.response_format,
                            max_tokens=self.max_tokens,
                            temperature=self.temperature,
                            max_retries=self.max_retries,
                            **self.options,
                        )
                    usage = usage + resp.usage
                    messages.append(resp.message)
                    yield LLMEnd(turn=turn, response=resp, cumulative_usage=usage)

                    total = usage.input_tokens + usage.output_tokens
                    budget = self.max_tokens_total
                    if budget is not None and total > budget:
                        stop = "token_budget"
                        break

                    parts = resp.message.parts
                    calls = [p for p in parts if isinstance(p, ToolCall)]
                    if not calls:
                        # A cut-off, refused or failed reply ends the run with it
                        failed = resp.stop_reason in ("max_tokens", "refusal", "error")
                        stop = resp.stop_reason if failed else "end_turn"
                        break

                    for call in calls:
                        yield ToolCallEvent(tool_call=call)
                    async with asyncio.timeout_at(deadline):
                        results = await execute_tool_calls(
                            self.tools, calls, approve=self.on_tool_call
                        )
                    for result_part in results:
                        yield ToolResultEvent(result=result_part)
                    messages.append(Message(role="user", parts=results))
            except (TimeoutError, HarnessError) as exc:
                error = exc
                if isinstance(exc, TimeoutError):
                    error = ProviderError(f"Agent run timed out after {self.timeout}s")
                error.result = result("error")
                emit(
                    "run_end",
                    stop_reason="error",
                    turns=turn,
                    usage=asdict(usage),
                    error=str(error),
                )
                if error is exc:
                    raise
                raise error from None

            emit("run_end", stop_reason=stop, turns=turn, usage=asdict(usage))

        yield Final(result=result(stop))

    async def run(self, input: str | list[Message]) -> RunResult:
        """Run the loop to completion and return the result."""
        result: RunResult | None = None
        async for event in self.iter(input):  # consume fully
            if isinstance(event, Final):
                result = event.result
        if result is None:
            raise RuntimeError("Agent loop ended without a Final event")
        return result

    def chat(self) -> Chat:
        """Start a new conversation with this agent."""
        from nano_harness.chat import Chat

        return Chat(self)


async def generate(
    model: str | Provider,
    messages: str | list[Message],
    *,
    system: str | None = None,
    tools: list[Tool] | None = None,
    response_format: type | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    max_retries: int = 0,
    timeout: float | None = None,
    **kwargs: Any,
) -> Response:
    """One model call: resolve provider, build request, call with retries."""
    provider, model_name = _resolve(model)
    if isinstance(messages, str):
        messages = [Message(role="user", parts=[TextPart(text=messages)])]
    req = Request(
        model=model_name,
        messages=list(messages),
        system=system,
        tools=list(tools or []),
        max_tokens=max_tokens,
        temperature=temperature,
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
            text=resp.text,
            reasoning="\n\n".join(
                p.text
                for p in resp.message.parts
                if isinstance(p, ReasoningPart) and p.text
            ),
        )
    if (
        response_format is not None
        and resp.parsed is None
        and not isinstance(provider, BaseProvider)
    ):  # BaseProvider already parses; a bare Provider may not
        resp.parsed = parse_structured(resp.text, response_format)
    return resp


# --- Helpers ---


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
            delay = min(RETRY_BASE_DELAY * 2**attempt, RETRY_MAX_DELAY)
            delay *= random.uniform(0.5, 1.0)
            if isinstance(exc, RateLimitError) and exc.retry_after:
                delay = min(exc.retry_after, RETRY_MAX_DELAY)
            emit("retry", attempt=attempt + 1, error=str(exc), delay=round(delay, 2))
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")
