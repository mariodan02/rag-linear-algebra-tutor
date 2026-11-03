"""The verdict one check produces, shared by every kind of check.

One type rather than one per family. Value comparison and property checking
answer different questions --- "is this the right number" against "is this a
basis" --- but they report in the same vocabulary, and a second verdict type
would eventually drift from this one in how it treats abstention. That drift is
the thing to avoid: ABSTAINED carrying a reason is the invariant the whole
reliability measurement rests on (D2).
"""

from __future__ import annotations

from linalg_rag.types import AbstentionReason, FrozenModel, VerificationOutcome

__all__ = ["Verdict", "abstained", "errored", "refuted", "render", "verified"]

_RENDER_LIMIT = 200


class Verdict(FrozenModel):
    """One check, with the reason attached when it could not be decided."""

    outcome: VerificationOutcome
    abstention_reason: AbstentionReason | None = None
    detail: str

    def __bool__(self) -> bool:  # pragma: no cover - defensive
        raise TypeError(
            "Verdict has no truth value: ABSTAINED is not False. "
            "Branch on `verdict.outcome` explicitly."
        )


def render(expr: object) -> str:
    """Render an expression for a diagnostic message, never raising.

    Printing is not as safe as it looks. CPython refuses to convert an integer
    of more than 4300 digits to a string, so a leaf of ``1e10000`` --- which
    parses perfectly well --- made ``compare_scalars`` raise ``ValueError``
    *while formatting its own failure message*. A check that crashes inside its
    diagnostic path produces no verdict at all, which is worse than any verdict
    it might have produced.

    Long output is truncated rather than emitted whole: these strings end up in
    ``VerificationResult.detail`` and are read by a person, and a 10,000-digit
    number in a results file is noise either way.
    """
    try:
        text = str(expr)
    except Exception:
        # Nothing escapes here: this is the diagnostic path.
        return f"<{type(expr).__name__} too large to print>"
    if len(text) > _RENDER_LIMIT:
        return f"{text[:_RENDER_LIMIT]}... ({len(text)} characters)"
    return text


def verified(detail: str) -> Verdict:
    return Verdict(outcome=VerificationOutcome.VERIFIED, detail=detail)


def refuted(detail: str) -> Verdict:
    return Verdict(outcome=VerificationOutcome.REFUTED, detail=detail)


def abstained(reason: AbstentionReason, detail: str) -> Verdict:
    return Verdict(outcome=VerificationOutcome.ABSTAINED, abstention_reason=reason, detail=detail)


def errored(detail: str) -> Verdict:
    """The tool failed. Not a claim about the mathematics (D2)."""
    return Verdict(outcome=VerificationOutcome.ERROR, detail=detail)
