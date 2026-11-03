"""A bound on how long the CAS may think before the verifier abstains.

``AbstentionReason.TIMEOUT`` is not a detail of implementation. Symbolic
zero-equivalence is undecidable in general, so "did not finish" is a real and
expected outcome, and it must be distinguishable from "is false" (D2). Without a
bound, an undecidable claim does not abstain --- it hangs the run, and the
pressure is then to remove the check rather than to record the abstention.

**Implemented with ``SIGALRM``, which only works on the main thread of a POSIX
process.** That is a genuine limitation, so it is raised rather than hidden: a
call from a worker thread gets ``TimeLimitUnavailable`` instead of silently
running unbounded. Silently unbounded is the failure mode worth refusing --- it
turns a measured abstention into an indefinite stall, and the stall would be
blamed on the claim.

If the agent loop ever needs concurrent verification, the replacement is a
subprocess pool, not the removal of this bound.
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType

__all__ = ["TimeLimitExceeded", "TimeLimitUnavailable", "time_limit"]


class TimeLimitExceeded(Exception):
    """The CAS did not finish inside its budget. Becomes ABSTAINED/TIMEOUT."""


class TimeLimitUnavailable(RuntimeError):
    """No timer could be installed, so the bound cannot be honoured.

    Deliberately not a silent fallback: a caller that cannot be interrupted must
    find out, because an unbounded simplification is indistinguishable from a
    hung run.
    """


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Bound the enclosed block, raising ``TimeLimitExceeded`` when it overruns.

    ``seconds`` must be positive: a zero or negative budget would fire before the
    work started and report every claim as timed out, which looks like a
    measurement and is not one.
    """
    if seconds <= 0:
        raise ValueError(f"time limit must be positive, got {seconds!r}")
    if threading.current_thread() is not threading.main_thread():
        raise TimeLimitUnavailable(
            "time_limit uses SIGALRM, which can only be installed on the main thread. "
            "Run the verifier on the main thread, or give it a subprocess executor; "
            "proceeding without a bound would turn an abstention into a hung run."
        )
    if not hasattr(signal, "SIGALRM"):  # pragma: no cover - POSIX in CI and locally
        raise TimeLimitUnavailable(
            "SIGALRM is unavailable on this platform, so the CAS cannot be bounded"
        )

    # Nesting is real: a per-claim budget wraps the per-entry budgets of a matrix
    # comparison. A naive implementation clears ITIMER_REAL on the way out, which
    # cancels the *outer* timer and leaves the rest of the claim unbounded --- the
    # silently-unbounded failure this module exists to refuse, arrived at from the
    # inside. So the outer deadline is honoured: the effective budget is the
    # tighter of the two, and whatever remains of the outer one is restored.
    outer_remaining, _ = signal.getitimer(signal.ITIMER_REAL)
    nested = outer_remaining > 0
    effective = min(seconds, outer_remaining) if nested else seconds
    if nested and effective <= 0:
        raise TimeLimitExceeded("the enclosing time limit is already exhausted")

    # The message reports the budget that actually governed, which is not always
    # this block's own: when an enclosing deadline is tighter it is the one that
    # fires, and naming the inner budget would put a wrong number into the
    # abstention record -- and those records are measurement, not decoration.
    def _fire(signum: int, frame: FrameType | None) -> None:
        raise TimeLimitExceeded(
            f"exceeded {effective}s"
            + ("" if effective == seconds else f" (enclosing budget, tighter than {seconds}s)")
        )

    previous = signal.signal(signal.SIGALRM, _fire)
    started = time.monotonic()
    # setitimer rather than alarm(): the budget for a single claim is well under
    # a second in the common case, and alarm() has one-second granularity.
    signal.setitimer(signal.ITIMER_REAL, effective)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if nested:
            left = outer_remaining - (time.monotonic() - started)
            # A tiny positive value rather than zero when the outer budget is
            # spent: setitimer(0) means "disarmed", so zero would silently drop
            # the outer deadline instead of firing it.
            signal.setitimer(signal.ITIMER_REAL, max(left, 1e-6))
