"""Linear systems: the second-largest family in the corpus (33.7%).

A solution set of ``Ax = b`` is either empty or an **affine** subspace: one
particular solution plus the whole kernel. So the answer a student writes has
three parts --- is it solvable, one solution that works, and a description of
all the rest --- and each is checked separately, because getting two right and
one wrong is the common shape of a partly-correct answer.

Nothing here compares against a reference. Any particular solution is as good as
any other, and any spanning set of the kernel describes the same solution set.
Comparing to a stored answer would refute correct work, which is the same
argument as for bases (D15).

**A basis is required only when a basis was claimed.** "The solutions are
``p + span{v1, v2}``" is true whenever those vectors span the kernel, even if
they are dependent; "a basis of the solutions is ``{v1, v2}``" additionally
asserts independence. Checking independence unconditionally would refute the
first kind of correct answer, so the caller says which was claimed.

Rank and nullity live here as thin wrappers over the subspace machinery: the
rank *is* the dimension of the image and the nullity *is* the dimension of the
kernel, and expressing them that way is the descriptor design from D15 paying
off rather than a second implementation to keep in step.
"""

from __future__ import annotations

from collections.abc import Sequence

from sympy import Matrix
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.numeric import decide_zero_matrix
from linalg_rag.verification.subspaces import (
    ParametricError,
    check_dimension,
    check_is_basis,
    check_spans,
    image_of,
    kernel_of,
    refuse_parametric,
)
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, render, verified

__all__ = [
    "check_consistency",
    "check_nullity",
    "check_rank",
    "check_solution_set",
    "is_consistent",
]


def _parametric(exc: ParametricError) -> Verdict:
    return abstained(AbstentionReason.UNDECIDABLE, str(exc))


def _shapes_disagree(matrix: MatrixBase, rhs: MatrixBase) -> str | None:
    if rhs.cols != 1:
        return f"the right-hand side must be a column vector, got shape {rhs.shape}"
    if rhs.rows != matrix.rows:
        return (
            f"the system has {matrix.rows} equations but the right-hand side has {rhs.rows} entries"
        )
    return None


def is_consistent(matrix: MatrixBase, rhs: MatrixBase) -> bool:
    """Rouché--Capelli: solvable exactly when appending ``b`` does not raise the rank.

    Raises ``ParametricError`` on symbolic entries, because that is precisely
    when the answer depends on the parameter and SymPy would return the generic
    one.
    """
    refuse_parametric(matrix, rhs)
    augmented = Matrix.hstack(matrix, rhs)
    return int(matrix.rank()) == int(augmented.rank())


def check_consistency(
    matrix: MatrixBase, rhs: MatrixBase, *, claimed_consistent: bool, seconds: float
) -> Verdict:
    """Decide whether the system has any solution at all."""
    if (problem := _shapes_disagree(matrix, rhs)) is not None:
        return errored(problem)
    try:
        with time_limit(seconds):
            actual = is_consistent(matrix, rhs)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"the consistency check exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed deciding consistency: {type(exc).__name__}: {exc}")

    if actual == claimed_consistent:
        return verified(f"the system is {'solvable' if actual else 'unsolvable'}, as claimed")
    return refuted(
        f"the system is {'solvable' if actual else 'unsolvable'}, but the claim says "
        f"{'solvable' if claimed_consistent else 'unsolvable'}"
    )


def check_solution_set(
    matrix: MatrixBase,
    rhs: MatrixBase,
    *,
    claimed_consistent: bool,
    particular: MatrixBase | None,
    homogeneous: Sequence[MatrixBase],
    homogeneous_is_basis: bool,
    seconds: float,
) -> Verdict:
    """Decide a full description of the solution set of ``Ax = b``.

    ``particular`` is ``None`` exactly when the claim says the system has no
    solutions. ``homogeneous`` describes the rest; ``homogeneous_is_basis`` says
    whether the claim asserted independence as well as spanning.

    The three parts are checked in order and the first failure governs, because
    the later checks are meaningless once an earlier one fails: there is no
    "rest of the solutions" to describe if the particular solution does not
    solve the system.
    """
    if (problem := _shapes_disagree(matrix, rhs)) is not None:
        return errored(problem)

    consistency = check_consistency(
        matrix, rhs, claimed_consistent=claimed_consistent, seconds=seconds
    )
    if consistency.outcome is not VerificationOutcome.VERIFIED:
        return consistency

    if not claimed_consistent:
        # Correctly identified as unsolvable. Offering solutions anyway is a
        # contradiction inside the claim, not a fact about the system.
        if particular is not None or homogeneous:
            return refuted("the claim says the system has no solutions and then describes some")
        return verified("the system is unsolvable, as claimed")

    if particular is None:
        return refuted("the system is solvable but the claim offers no particular solution")

    if particular.cols != 1 or particular.rows != matrix.cols:
        return errored(
            f"a solution must be a column vector with {matrix.cols} entries, got shape "
            f"{particular.shape}"
        )

    try:
        with time_limit(seconds):
            refuse_parametric(matrix, rhs, particular, *homogeneous)
            residual = matrix * particular - rhs
        # `is_zero_matrix` is tri-state, and `not None` is True --- so an
        # undecidable residual used to refute a solution the CAS had not placed
        # either way. A correct answer failed for being hard to simplify.
        satisfies = decide_zero_matrix(residual, seconds=seconds)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT,
            f"substituting the particular solution exceeded the {seconds}s budget",
        )
    except Exception as exc:
        return errored(f"the CAS failed checking the solution: {type(exc).__name__}: {exc}")

    if satisfies is None:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"SymPy could not decide whether A·x - b is zero (it left "
            f"{render(residual.T)}), so the proposed solution is neither confirmed nor "
            "refuted",
        )
    if not satisfies:
        return refuted(
            f"the proposed solution does not satisfy the system: A·x - b = {render(residual.T)}"
        )

    # The remaining solutions are exactly the kernel, whichever vectors describe
    # it. A basis is demanded only when one was claimed.
    try:
        with time_limit(seconds):
            solutions = kernel_of(matrix)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"computing the kernel exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed computing the kernel: {type(exc).__name__}: {exc}")

    rest = (
        check_is_basis(list(homogeneous), solutions, seconds=seconds)
        if homogeneous_is_basis
        else check_spans(list(homogeneous), solutions, seconds=seconds)
    )
    if rest.outcome is not VerificationOutcome.VERIFIED:
        return Verdict(
            outcome=rest.outcome,
            abstention_reason=rest.abstention_reason,
            detail=(
                "the particular solution is correct, but the homogeneous part is wrong: "
                f"{rest.detail}"
            ),
        )
    return verified(
        f"the particular solution satisfies the system and the {len(homogeneous)} "
        "homogeneous vectors describe exactly the remaining solutions"
    )


def check_rank(matrix: MatrixBase, *, claimed: int, seconds: float) -> Verdict:
    """The rank is the dimension of the image (D15's descriptor design).

    The column-space computation is inside the budget. It used to sit outside
    it, so the bound applied only to the dimension comparison afterwards --- and
    a large matrix of radicals ran for minutes without producing a verdict,
    which is unbounded work arriving from model output.
    """
    try:
        with time_limit(seconds):
            target = image_of(matrix)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"computing the image exceeded the {seconds}s budget"
        )
    return check_dimension(target, claimed=claimed, seconds=seconds)


def check_nullity(matrix: MatrixBase, *, claimed: int, seconds: float) -> Verdict:
    """The nullity is the dimension of the kernel. Bounded, as `check_rank` is."""
    try:
        with time_limit(seconds):
            target = kernel_of(matrix)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"computing the kernel exceeded the {seconds}s budget"
        )
    return check_dimension(target, claimed=claimed, seconds=seconds)
