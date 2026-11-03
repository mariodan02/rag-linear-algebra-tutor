"""Exactness policy: how two values are compared, and when the CAS declines.

The question this answers is "the reference says ``1/3``, the solution says
``0.333`` --- what is that?", and the answer shapes every reliability number in
RQ3.

**Decimals become exact rationals on the way in, never the other way round.**
Turning ``1/3`` into ``0.333`` would discard information the claim actually had
and make every later comparison approximate; turning ``0.333`` into ``333/1000``
discards nothing, because that is precisely what the text said. Floating point
is not merely imprecise, it is *inconsistently* imprecise: ``0.1 * 3 == 0.3`` is
false in binary floating point and true over the rationals. A verifier built on
the first would refute correct work for reasons that have nothing to do with
linear algebra.

So the leaf parser rationalises, and equality is decided symbolically. What
remains is the genuinely undecidable middle, and it gets three outcomes rather
than two:

* the difference simplifies to zero --- **VERIFIED**;
* SymPy proves the difference non-zero, and it exceeds the declared tolerance
  --- **REFUTED**;
* SymPy proves it non-zero but it lies *within* the tolerance --- **ABSTAINED**.
  A rounded answer is not a mathematical error, and whether this course accepts
  three significant digits is a didactic convention, not something a CAS can
  decide. Reporting it as VERIFIED would credit the system for an answer nobody
  checked; reporting it as REFUTED would penalise correct work for its
  presentation. It is handed to the instruments that judge presentation;
* SymPy can neither prove nor disprove --- **ABSTAINED**, undecidable. Symbolic
  zero-equivalence is undecidable in general (D2), and *numerical* agreement is
  not a proof of equality: ``sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6))`` evaluates
  to about 1e-16 and is exactly zero, while other expressions evaluate just as
  small and are not. Nothing here promotes a numeric coincidence to VERIFIED.

**The tolerance has no default.** It is an experimental parameter and must come
from a config, exactly as ``ExtractedUnit.is_confidently`` refuses a default
threshold: a cut-off that lives in library code becomes a hidden constant inside
a reported number. ``None`` is a legitimate setting and means "exact or
nothing".
"""

from __future__ import annotations

from sympy import Abs, Basic, Integer, N, simplify
from sympy.matrices.expressions.matexpr import MatrixExpr
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason, VerificationOutcome, worst_outcome
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, render, verified

__all__ = ["compare_matrices", "compare_scalars", "decide_zero", "decide_zero_matrix"]


def decide_zero(expr: Basic, *, seconds: float) -> bool | None:
    """Is ``expr`` zero? ``True`` / ``False`` / ``None`` when SymPy cannot say.

    **The one way to ask** (D33): zero is asked, never assumed. A structural
    ``det() != 0`` once certified a singular matrix as invertible.

    Python's ``!=`` compares expression *trees*, so
    ``(sqrt(2)+sqrt(3)-sqrt(5+2*sqrt(6))) != 0`` is ``True`` for an expression
    that is exactly zero --- and a property check branching on that certifies a
    singular matrix as invertible. The CAS knew: ``.is_zero`` returns ``True``.
    It was never asked.

    The tri-state is the point and is preserved rather than collapsed. ``None``
    means undecided, and D2 fixes that an undecided question is ABSTAINED, never
    False. Callers must branch on ``is None`` before using the value.

    ``TimeLimitExceeded`` propagates: a budget overrun abstains with TIMEOUT,
    which is a different fact from an undecidable expression and is recorded as
    one.
    """
    with time_limit(seconds):
        decided: bool | None = simplify(expr).is_zero
    return decided


def decide_zero_matrix(matrix: Basic, *, seconds: float) -> bool | None:
    """Is every entry zero? ``True`` / ``False`` / ``None``.

    Separate from :func:`decide_zero` because ``Matrix.is_zero`` is **not** the
    zero-matrix predicate --- it is ``False`` for the zero matrix, and reading it
    as one refuted two identical matrices once already. ``is_zero_matrix`` is the
    predicate, and it is tri-state for the same reason.

    Undecided entries dominate: one entry SymPy cannot place leaves the whole
    matrix undecided, which is D3's worst-outcome rule applied to a predicate
    rather than to a verdict.
    """
    if not isinstance(matrix, MatrixBase | MatrixExpr):
        raise TypeError(f"decide_zero_matrix expects a matrix, got {type(matrix).__name__}")
    with time_limit(seconds):
        simplified = matrix.applyfunc(simplify)
    decided: bool | None = simplified.is_zero_matrix
    return decided


def compare_scalars(
    claimed: Basic,
    reference: Basic,
    *,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """Decide whether ``claimed`` equals ``reference``, or decline to.

    ``tolerance`` is required and may be ``None`` (exact or nothing). ``seconds``
    bounds the simplification: an expression that will not simplify must abstain
    rather than hang the run.
    """
    if tolerance is not None and tolerance < 0:
        raise ValueError(f"tolerance must be non-negative, got {tolerance!r}")

    # Matrices are refused rather than handled here, because SymPy's `is_zero`
    # is *not* the matrix predicate: `Matrix([[0, 0]]).is_zero` is False (the
    # matrix one is `is_zero_matrix`). Falling through with a matrix therefore
    # reported two identical matrices as REFUTED --- a false refutation of
    # correct work, which is the failure this package exists to prevent. Callers
    # with matrices want `compare_matrices`, which compares entrywise under D3.
    for label, value in (("claimed", claimed), ("reference", reference)):
        if isinstance(value, MatrixBase | MatrixExpr):
            return errored(
                (
                    f"compare_scalars received a matrix as {label}; use compare_matrices. "
                    "SymPy's is_zero is not the zero-matrix predicate, so comparing "
                    "matrices here would refute equal matrices."
                ),
            )

    try:
        with time_limit(seconds):
            difference = simplify(claimed - reference)
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT,
            f"simplification of the difference exceeded {seconds}s",
        )
    except Exception as exc:
        # A CAS failure is not a claim about the mathematics.
        return errored(
            f"the CAS failed while simplifying: {type(exc).__name__}: {exc}",
        )

    if difference.is_zero is True:
        return verified("the difference simplifies to zero")

    if difference.is_zero is None:
        # Not proven either way. Numerical smallness is not admitted as evidence
        # here: it is exactly how a wrong answer would be waved through.
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"simplification left {render(difference)} and SymPy could not decide whether it "
            "is zero; numerical agreement is not accepted as proof of equality",
        )

    # Proven non-zero. Only now may the magnitude decide between a wrong answer
    # and a rounded one.
    if tolerance is None:
        return refuted(f"the difference simplifies to {render(difference)}, which is non-zero")

    try:
        with time_limit(seconds):
            magnitude = float(N(Abs(difference)))
    except (TimeLimitExceeded, TypeError, ValueError):
        # The difference is *proven* non-zero, so refuting would be sound. It is
        # still the wrong answer: with a tolerance declared, the question is no
        # longer "equal or not" but "wrong, or merely rounded", and that is
        # exactly what the unmeasurable magnitude would have told us. Refusing
        # to decide is the honest outcome; refuting would penalise a correct but
        # rounded answer whenever the CAS happens not to evaluate it.
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"the difference {render(difference)} is non-zero, but its magnitude could not "
            f"be evaluated, so it cannot be told from a rounding within the declared "
            f"tolerance {tolerance:g}",
        )

    if magnitude <= tolerance:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"the values differ by {magnitude:g}, within the declared tolerance "
            f"{tolerance:g}: this is a rounded answer, not a mathematical error, and "
            "whether that is acceptable is a didactic convention rather than a "
            "question the CAS can settle",
        )
    return refuted(
        f"the values differ by {magnitude:g}, beyond the declared tolerance {tolerance:g}"
    )


def compare_matrices(
    claimed: Basic,
    reference: Basic,
    *,
    tolerance: float | None,
    seconds: float,
    max_entries: int,
) -> Verdict:
    """Compare entrywise, combining the entries with the worst-outcome rule.

    Shape is checked first and a mismatch is REFUTED, not an error: two matrices
    of different shapes are genuinely not equal. The entries then combine under
    D3, so one refuted entry refutes the matrix and one undecided entry leaves
    the whole comparison undecided --- a partly checked matrix is not a checked
    matrix.

    Two bounds, both required and neither defaulted (D16 on hidden constants).
    ``max_entries`` caps how large a comparison may be attempted at all: a claim
    is free to declare a 10^6 x 10^6 matrix, and enumerating 10^12 entries is
    unbounded work arriving from model output. ``seconds`` is the budget for the
    **whole** comparison, not for each entry; the per-entry limits nest inside
    it and clamp to whatever it has left, so a matrix cannot spend the budget
    once per cell. Exceeding either abstains --- it is a limit of the
    instrument, not a statement about the matrices.
    """
    if max_entries < 1:
        raise ValueError(f"max_entries must be at least 1, got {max_entries!r}")
    if not isinstance(claimed, MatrixBase | MatrixExpr) or not isinstance(
        reference, MatrixBase | MatrixExpr
    ):
        return errored("compare_matrices requires two matrices; use compare_scalars otherwise")

    if claimed.shape != reference.shape:
        return refuted(f"shapes differ: {claimed.shape} against {reference.shape}")

    rows, cols = claimed.shape
    if not (isinstance(rows, Integer | int) and isinstance(cols, Integer | int)):
        # A symbolic dimension means a statement about matrices of arbitrary
        # size. There are no entries to enumerate, and enumerating them used to
        # raise TypeError out of this function rather than producing a verdict.
        # A general statement is the NOT-verifiable stratum's business (§2.7.3).
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"the matrices have symbolic dimensions {claimed.shape}: a claim quantified "
            "over arbitrary size is not decided entrywise",
        )
    entries = int(rows) * int(cols)
    if entries > max_entries:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"comparing {claimed.shape} entrywise means {entries} comparisons, above the "
            f"declared limit of {max_entries}; the size of the claim, not its truth, is "
            "what could not be handled",
        )

    try:
        with time_limit(seconds):
            verdicts = [
                compare_scalars(
                    claimed[i, j], reference[i, j], tolerance=tolerance, seconds=seconds
                )
                for i in range(rows)
                for j in range(cols)
            ]
    except TimeLimitExceeded:
        # The budget is for the whole matrix. Abandoning part-way leaves the
        # comparison undecided rather than partly decided: under D3 an
        # unmeasured entry governs anyway, so there is nothing to salvage.
        return abstained(
            AbstentionReason.TIMEOUT,
            f"the entrywise comparison of {claimed.shape} exceeded the {seconds}s budget "
            "for the whole matrix",
        )

    combined = worst_outcome([v.outcome for v in verdicts])
    if combined is None:  # a 0x0 matrix; nothing was measured
        return abstained(AbstentionReason.UNDECIDABLE, "the matrices have no entries to compare")

    if combined is VerificationOutcome.VERIFIED:
        return verified(f"all {len(verdicts)} entries verified")

    # Report the first entry that produced the governing outcome, so the record
    # names a concrete disagreement rather than only its severity.
    culprit = next(v for v in verdicts if v.outcome is combined)
    return Verdict(
        outcome=combined,
        abstention_reason=culprit.abstention_reason,
        detail=f"entrywise comparison is {combined.value}: {culprit.detail}",
    )
