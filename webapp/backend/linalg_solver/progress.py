"""What the system is doing right now, from the model calls it actually makes.

A solve takes minutes --- a search turn, phase A, one phase-B call per step, the
judge, then again for every repair --- and a page that shows nothing for that
long reads as broken. A progress bar would be worse: there is no total to measure
progress against, since how many passes the loop makes is exactly what it
decides as it goes. So the page shows **events**: each call to the model, which
phase it belongs to, and how long it took. Nothing here is estimated.

The phase is read from the system message, which each instrument writes from its
own versioned prompt. A call whose system message matches none of the declared
signatures is reported as `other`, never guessed.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence

from linalg_rag.protocols import (
    ChatMessage,
    GenerationParams,
    LLMBackend,
    LLMResponse,
    MessageRole,
    ToolSpec,
)
from linalg_rag.types import FrozenModel

__all__ = ["ModelCall", "ObservedBackend", "phase_of"]


class ModelCall(FrozenModel):
    """One call to the model, as it starts (`seconds is None`) or once it ended."""

    number: int
    phase: str
    seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    #: `finish_reason` of a reply, or the error's type for a call that failed.
    outcome: str | None = None


def phase_of(messages: Sequence[ChatMessage], signatures: Mapping[str, str]) -> str:
    """The phase whose signature the system message starts with; the longest wins."""
    system = next((m.content for m in messages if m.role is MessageRole.SYSTEM), "")
    matching = [
        (len(signature), phase)
        for phase, signature in signatures.items()
        if signature and system.startswith(signature)
    ]
    return max(matching)[1] if matching else "other"


class Cancelled(BaseException):
    """The reader stopped the question: no further call to the model is made.

    A `BaseException`, not an `Exception`, on purpose: the pipeline catches
    `Exception` where a failure has a fallback (a method that fails, a judge that
    cannot answer), and a stop caught there would be read as a failure and the
    work would go on to the next method. A stop goes straight to `LiveSolver`.
    """


class ObservedBackend:
    """Implements ``LLMBackend`` by forwarding every call and reporting it.

    Changes nothing about the call: same messages, same parameters, same reply.
    The listener is told once when a call starts and once when it ends; an
    exception from the backend is reported and then re-raised untouched, so
    every caller's failure handling (and its spend accounting, D7) is the same as
    without the wrapper.
    """

    def __init__(
        self,
        inner: LLMBackend,
        *,
        signatures: Mapping[str, str],
        listener: Callable[[ModelCall], None] | None = None,
    ) -> None:
        self.inner = inner
        self.signatures = dict(signatures)
        self.listener = listener
        #: Set by `LiveSolver` for the job running: once set, no call starts.
        self.stopped: threading.Event | None = None
        self.calls = 0
        self.model_id = inner.model_id
        self.model_version = inner.model_version
        self.context_window_tokens = inner.context_window_tokens
        self.supports_tool_calls = inner.supports_tool_calls

    def _tell(self, event: ModelCall) -> None:
        if self.listener is not None:
            self.listener(event)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        *,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        if self.stopped is not None and self.stopped.is_set():
            raise Cancelled("stopped by the reader")
        self.calls += 1
        number, phase = self.calls, phase_of(messages, self.signatures)
        self._tell(ModelCall(number=number, phase=phase))
        started = time.perf_counter()
        try:
            response = self.inner.generate(messages, params, tools=tools)
        except Exception as exc:
            self._tell(
                ModelCall(
                    number=number,
                    phase=phase,
                    seconds=time.perf_counter() - started,
                    outcome=type(exc).__name__,
                )
            )
            raise
        self._tell(
            ModelCall(
                number=number,
                phase=phase,
                seconds=time.perf_counter() - started,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                outcome=response.finish_reason,
            )
        )
        return response
