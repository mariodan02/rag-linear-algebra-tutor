"""Scalar invariants of a matrix: determinant, trace, inverse, invertibility.

Small, but they carry a distinction worth isolating: **not every check is
parameter-sensitive, and refusing parameters where they are harmless would
abstain for no reason.**

A determinant is a *polynomial* in the entries. ``det([[k, 0], [0, 1]])`` is
``k``, exactly, for every ``k`` --- there is no case split and nothing is being
assumed, so a parametric matrix is checked normally here. The same holds for the
trace.

Invertibility is the opposite. "Is ``A`` invertible?" for that same matrix is
*yes for k != 0 and no for k = 0*, so answering it at all means picking a case,
and D17 applies. The stated inverse is refused for the same reason: an identity
``A C = I`` that holds symbolically still says nothing about the parameter values
where ``C`` is undefined.

So the rule from D17 is applied where it belongs --- to questions whose *answer*
changes with the parameter --- rather than blanket to anything containing a
symbol.
"""

from __future__ import annotations

from sympy import Basic, eye
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason
from linalg_rag.verification.numeric import (
    compare_matrices,
    compare_scalars,
    decide_zero,
    decide_zero_matrix,
)
from linalg_rag.verification.subspaces import ParametricError, refuse_parametric
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, verified

__all__ = [
    "check_determinant",
    "check_inverse",
    "check_invertibility",
    "check_linear_map_matrix",
    "check_trace",
]


def _square(matrix: MatrixBase) -> str | None:
    if matrix.rows != matrix.cols:
        return f"this invariant needs a square matrix, got {matrix.shape}"
    if matrix.rows < 1:
        return "this invariant needs at least one dimension"
    return None


def check_determinant(
    matrix: MatrixBase, *, claimed: Basic, tolerance: float | None, seconds: float
) -> Verdict:
    """``det(A)`` against a claimed value.

    Parametric entries are fine: the determinant is a polynomial in them, and the
    comparison is symbolic.
    """
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    try:
        with time_limit(seconds):
            actual = matrix.det()
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"computing the determinant exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed computing the determinant: {type(exc).__name__}: {exc}")
    return compare_scalars(actual, claimed, tolerance=tolerance, seconds=seconds)


def check_trace(
    matrix: MatrixBase, *, claimed: Basic, tolerance: float | None, seconds: float
) -> Verdict:
    """``tr(A)`` against a claimed value. Parametric entries are fine."""
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    try:
        with time_limit(seconds):
            actual = matrix.trace()
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"computing the trace exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed computing the trace: {type(exc).__name__}: {exc}")
    return compare_scalars(actual, claimed, tolerance=tolerance, seconds=seconds)


def check_invertibility(matrix: MatrixBase, *, claimed: bool, seconds: float) -> Verdict:
    """Whether ``A`` is invertible. Parameter-sensitive, so parametric abstains."""
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    try:
        with time_limit(seconds):
            refuse_parametric(matrix)
        # `det() != 0` compares expression *trees*: it is True for a determinant
        # that is exactly zero but does not display as `0`, which certified a
        # singular matrix as invertible. `decide_zero` asks the CAS instead, and
        # keeps the third answer.
        singular = decide_zero(matrix.det(), seconds=seconds)
    except ParametricError as exc:
        return abstained(AbstentionReason.UNDECIDABLE, str(exc))
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"the invertibility check exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed deciding invertibility: {type(exc).__name__}: {exc}")

    if singular is None:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            "SymPy could not decide whether the determinant is zero, so invertibility is "
            "undecided; neither answer would be backed by anything",
        )
    actual = not singular

    if actual == claimed:
        return verified(f"the matrix is {'invertible' if actual else 'singular'}, as claimed")
    return refuted(f"the matrix is {'invertible' if actual else 'singular'}, contrary to the claim")


def check_inverse(
    matrix: MatrixBase,
    *,
    claimed: MatrixBase,
    tolerance: float | None,
    seconds: float,
    max_entries: int,
) -> Verdict:
    """Whether ``claimed`` is the inverse of ``matrix``.

    Checked as ``A C = I`` rather than by computing an inverse and comparing.
    Both would work, but the product is the definition, and it does not depend on
    the form SymPy happens to put an inverse in.
    """
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    if claimed.shape != matrix.shape:
        return refuted(
            f"an inverse has the same shape as the matrix: {matrix.shape} against {claimed.shape}"
        )
    try:
        with time_limit(seconds):
            refuse_parametric(matrix, claimed)
            product = matrix * claimed
    except ParametricError as exc:
        return abstained(AbstentionReason.UNDECIDABLE, str(exc))
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"multiplying out exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed multiplying: {type(exc).__name__}: {exc}")

    return compare_matrices(
        product,
        eye(matrix.rows),
        tolerance=tolerance,
        seconds=seconds,
        max_entries=max_entries,
    )


def check_row_equivalence(
    matrix: MatrixBase,
    *,
    claimed: MatrixBase,
    seconds: float,
) -> Verdict:
    """Whether ``claimed`` is reachable from ``matrix`` by row operations (D66).

    **The step a linear algebra exercise is mostly made of**, and the grammar
    had no way to say it. Asked to formalise "applying R3 <- R3 - R2 gives M'",
    a model reached for `MATRIX_EQUALITY` --- which asserts the two matrices are
    *equal*, and they are not. The CAS then refuted a correct step, which is a
    false negative arriving through a gap in the vocabulary rather than through
    any check being wrong. Measured on the first GAL run: six refuted
    `matrix_equality` claims against one verified, every one of them a row
    reduction.

    Decided by reduced row echelon form, which is canonical: two matrices are
    row-equivalent exactly when their RREFs agree. Shapes must match --- row
    operations do not change them --- and a mismatch is an ERROR rather than a
    refutation, because comparing a 3x3 with a 3x4 is a defect in the claim and
    not a false statement about elimination.

    **Whether the two RREFs agree is ASKED, not read off ``==`` (D33).** This
    check was written with a structural comparison and it refuted true claims:
    the leaf parser does not evaluate, so ``rref`` on a parsed matrix comes back
    carrying entries like ``-1/2 + 1/2`` --- mathematically zero, structurally an
    ``Add``, and unequal to the ``0`` in the other matrix. Re-deciding the first
    HPC GAL run's 72 ``row_equivalence`` claims under the fix moves **4 of its 15
    refutations to verified** and nothing else --- the other 11 are real, so the
    kind was not broken, only wrong on the elimination steps that leave a
    cancelling entry behind. The same sentence is in ``decide_zero_matrix``'s own
    docstring, about a defect that had already happened once.

    (A first draft of this note said all 15 flipped. They do not: three of the
    four are in one item. A count that is not re-run is a guess.)
    """
    if matrix.shape != claimed.shape:
        return errored(
            f"row operations preserve shape, so {matrix.shape} and {claimed.shape} cannot "
            "be row-equivalent: the claim compares two different objects"
        )
    try:
        with time_limit(seconds):
            refuse_parametric(matrix, claimed)
            same = decide_zero_matrix(matrix.rref()[0] - claimed.rref()[0], seconds=seconds)
    except ParametricError as exc:
        return abstained(AbstentionReason.UNDECIDABLE, str(exc))
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"reducing both matrices exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed reducing: {type(exc).__name__}: {exc}")

    if same is None:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            "SymPy could not decide whether the two reduced row echelon forms are equal, "
            "so row equivalence is undecided; neither answer would be backed by anything",
        )
    if same:
        return verified("the two matrices have the same reduced row echelon form")
    return refuted(
        "the two matrices are not row-equivalent: their reduced row echelon forms differ, "
        "so no sequence of row operations takes one to the other"
    )


def check_linear_map_matrix(
    matrix: MatrixBase,
    *,
    domain_basis: MatrixBase,
    codomain_basis: MatrixBase,
    claimed: MatrixBase,
    tolerance: float | None,
    seconds: float,
    max_entries: int,
) -> Verdict:
    """The matrix of a linear map with respect to two declared bases.

    Given the map as ``matrix`` in the standard bases, its matrix in the declared
    ones is ``C^{-1} A B``: apply the map to each domain basis vector and read the
    result off in the codomain basis. Both bases must be bases --- a singular one
    is a defect in the claim, not a false statement about the map, so it is an
    error rather than a refutation.
    """
    if domain_basis.rows != domain_basis.cols:
        return errored(
            f"the domain basis must be square to be a basis, got shape {domain_basis.shape}"
        )
    if domain_basis.cols != matrix.cols:
        return errored(
            f"the domain basis has {domain_basis.cols} vectors but the map takes {matrix.cols}"
        )
    if codomain_basis.rows != matrix.rows or codomain_basis.cols != matrix.rows:
        return errored(
            f"the codomain basis must be {matrix.rows} vectors of length {matrix.rows}, "
            f"got shape {codomain_basis.shape}"
        )
    try:
        with time_limit(seconds):
            refuse_parametric(matrix, domain_basis, codomain_basis, claimed)
            # `det() == 0` compares expression trees, so a basis whose
            # determinant is zero without displaying as `0` slipped past this
            # gate, was inverted anyway, and the garbage it produced refuted
            # the claim instead of reporting the basis.
            singular_domain = decide_zero(domain_basis.det(), seconds=seconds)
            singular_codomain = decide_zero(codomain_basis.det(), seconds=seconds)
            if singular_domain is None or singular_codomain is None:
                return abstained(
                    AbstentionReason.UNDECIDABLE,
                    "SymPy could not decide whether a declared basis is singular, so "
                    "the associated matrix is not computed",
                )
            if singular_domain or singular_codomain:
                return errored(
                    "a declared basis is singular, so its vectors are not a basis and the "
                    "map has no matrix with respect to it"
                )
            actual = codomain_basis.inv() * matrix * domain_basis
    except ParametricError as exc:
        return abstained(AbstentionReason.UNDECIDABLE, str(exc))
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT,
            f"computing the associated matrix exceeded the {seconds}s budget",
        )
    except Exception as exc:
        return errored(
            f"the CAS failed computing the associated matrix: {type(exc).__name__}: {exc}"
        )

    return compare_matrices(
        actual, claimed, tolerance=tolerance, seconds=seconds, max_entries=max_entries
    )
