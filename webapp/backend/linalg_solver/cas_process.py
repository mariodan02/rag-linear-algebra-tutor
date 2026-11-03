"""The CAS, on the main thread of a child process: the app's jobs run on a worker thread.

`verification/timeouts.py` bounds every check with ``SIGALRM``, which can only
be installed on a process's main thread, and refuses to run anywhere else ---
an unbounded simplification would turn an abstention into a hung page. The app
runs every job on a thread of its own (`live.LiveSolver.run`), as the first,
Streamlit page did, and there **every claim came back ERROR**. Found by driving
that page headless; the verifier's own message names the remedy: "give it a
subprocess executor".

This is that executor, and it changes nothing about the instrument: the same
`SympyVerifier` object, with the same budgets, is sent to one long-lived worker
process and asked there. Only where the check runs moves. A worker that dies
raises in the caller rather than returning a verdict nobody computed.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

from linalg_rag.protocols import ToolResult, ToolSpec, VerificationTool
from linalg_rag.types import ClaimKind, FormalClaim, SolutionStep, VerificationResult

if TYPE_CHECKING:
    from linalg_rag.verification.reference import ReferenceAnswer

__all__ = ["ProcessVerifier"]

#: The worker's own copy of the verifier, set once by `_start`.
_WORKER: VerificationTool | None = None


def _start(verifier: VerificationTool) -> None:
    global _WORKER
    _WORKER = verifier


def _call(method: str, *args: Any, **kwargs: Any) -> Any:
    assert _WORKER is not None, "the worker was started without a verifier"
    return getattr(_WORKER, method)(*args, **kwargs)


class ProcessVerifier:
    """Implements ``VerificationTool`` by forwarding every call to a worker process.

    `spawn`, not `fork`: the app's process holds threads (the server's, torch's),
    and forking one copies locks in whatever state those threads left them.
    """

    def __init__(self, verifier: VerificationTool) -> None:
        self.inner = verifier
        self.supported_claim_kinds: frozenset[ClaimKind] = verifier.supported_claim_kinds
        self._pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start,
            initargs=(verifier,),
        )

    def _ask(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self._pool.submit(_call, method, *args, **kwargs).result()

    def run(self, function: Callable[..., Any], *args: Any) -> Any:
        """Run `function` in the worker: SymPy's time limits need its main thread.

        `function` must be importable by name, since the worker is spawned.
        """
        return self._pool.submit(function, *args).result()

    def verify(
        self, claim: FormalClaim, *, context: Mapping[str, Any] | None = None
    ) -> VerificationResult:
        result: VerificationResult = self._ask("verify", claim, context=context)
        return result

    def verify_step(self, step: SolutionStep) -> tuple[VerificationResult, ...]:
        return tuple(self._ask("verify_step", step))

    def verify_answer(
        self, step: SolutionStep, references: Sequence[ReferenceAnswer]
    ) -> tuple[VerificationResult, ...]:
        return tuple(self._ask("verify_answer", step, references))

    def tool_spec(self) -> ToolSpec:
        return self.inner.tool_spec()

    def invoke(self, arguments: Mapping[str, Any]) -> ToolResult:
        result: ToolResult = self._ask("invoke", dict(arguments))
        return result

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
