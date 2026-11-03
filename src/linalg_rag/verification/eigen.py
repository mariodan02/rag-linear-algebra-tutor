"""Eigenvalues, eigenvectors and diagonalisability (8.4% and 7.8%).

Small in volume and the most trap-laden family in the set, for one reason:
**every question here is field-dependent, and SymPy answers over the complex
numbers unless told otherwise.** Measured on the 90-degree rotation::

    Matrix([[0, -1], [1, 0]]).is_diagonalizable()   -> True
    Matrix([[0, -1], [1, 0]]).eigenvals()           -> {-I: 1, I: 1}

That matrix is *not* diagonalisable over the reals, which is the standard first
example of the point. A verifier that called the default would credit a wrong
answer on exactly the exercise designed to catch it. So the field is a required
argument everywhere in this module and membership is tested per eigenvalue:
``QQ`` also excludes irrational eigenvalues, which the real-only flag would let
through.

Diagonalisability is decided from the definition rather than from SymPy's flag
--- the eigenvalues that lie in the declared field must account for the whole
dimension, and each must have geometric multiplicity equal to its algebraic one.
Written that way it works for any field membership can be tested in, instead of
only for the two the flag understands.

Two rules carried from D15. Eigenvalues are a **multiset with algebraic
multiplicities, compared ignoring order**: demanding an order would refute
correct work, dropping multiplicity would accept wrong work. Eigenvectors are
checked by ``(M - lambda I)v = 0`` with ``v != 0``, **never** against a reference
vector --- they are fixed only up to scaling, and any non-zero multiple is the
same answer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from sympy import Basic, Dummy, Symbol, eye
from sympy.matrices.matrixbase import MatrixBase
from sympy.polys.rootoftools import ComplexRootOf

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.numeric import compare_scalars, decide_zero, decide_zero_matrix
from linalg_rag.verification.subspaces import ParametricError, refuse_parametric
from linalg_rag.verification.symbols import AlgebraicField, UnsupportedFieldError
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, render, verified

__all__ = [
    "check_characteristic_polynomial",
    "check_diagonalisability",
    "check_eigenvalues",
    "check_eigenvectors",
    "lies_in_field",
]


def _parametric(exc: ParametricError) -> Verdict:
    return abstained(AbstentionReason.UNDECIDABLE, str(exc))


def _timeout(seconds: float, what: str) -> Verdict:
    return abstained(AbstentionReason.TIMEOUT, f"{what} exceeded the {seconds}s budget")


def _square(matrix: MatrixBase) -> str | None:
    if matrix.rows != matrix.cols:
        return f"eigenvalues need a square matrix, got {matrix.shape}"
    if matrix.rows < 1:
        return "eigenvalues need at least one dimension"
    return None


# A field-dependent question carries its field (D18): "is it diagonalisable"
# has no answer until the field is stated, and defaulting to one would decide it.
def lies_in_field(value: Basic, field: AlgebraicField) -> bool | None:
    """Whether ``value`` belongs to the declared field.

    ``None`` when SymPy cannot decide, which becomes an abstention rather than a
    guess. ``QQ`` is genuinely narrower than ``RR`` here: an eigenvalue of
    ``3/2 + sqrt(5)/2`` is real and not rational, so a matrix can be
    diagonalisable over the reals and not over the rationals, and a real-only
    flag would not see the difference.

    ``ComplexRootOf`` is handled explicitly. SymPy builds one only for an
    *irreducible* factor of degree at least two, and such a polynomial has no
    rational root --- so the value is irrational even though ``is_rational`` is
    reported as unknown. Without this the module abstained on every matrix whose
    eigenvalues are algebraic, which is most matrices above 4x4.
    """
    if field is AlgebraicField.CC:
        return True
    if field is AlgebraicField.RR:
        return None if value.is_real is None else bool(value.is_real)
    if field is AlgebraicField.QQ:
        if value.is_rational is not None:
            return bool(value.is_rational)
        if isinstance(value, ComplexRootOf):
            return bool(value.poly.degree() < 2)
        return None
    # `UnsupportedFieldError`, not `ValueError`: the claim is not defective, the
    # instrument cannot work over the declared field --- exactly the GF(p) case,
    # and it should read the same way. Returning ERROR here was worse than
    # cosmetic: ERROR outranks ABSTAINED in `worst_outcome`, so declaring ZZ on
    # an otherwise sound solution made the whole step an error.
    raise UnsupportedFieldError(
        f"{field.value} is not a field eigenvalue questions can be asked over. "
        "Diagonalisability needs a field: declare QQ, RR or CC"
    )


def _eigen_data(
    matrix: MatrixBase, field: AlgebraicField
) -> tuple[list[tuple[Basic, int, int]], bool]:
    """``(eigenvalue, algebraic, geometric)`` for the eigenvalues inside ``field``.

    The second element says whether any eigenvalue's membership was undecidable,
    so the caller can abstain instead of reporting a partial list as complete.
    """
    # Eigenvalues come from the characteristic polynomial's roots rather than
    # from `eigenvects()`. On anything above 4x4, `eigenvects()` returns them as
    # nested radicals whose `is_real` SymPy reports as unknown --- the *casus
    # irreducibilis*, where a real root is written as a sum of complex radicals.
    # `all_roots()` returns `ComplexRootOf` instead, which knows whether it is
    # real because root isolation decided it. That is a proof, not a numeric
    # estimate, so it is admissible here where numerical evidence would not be.
    inside: list[tuple[Basic, int, int]] = []
    undecided = False
    roots = matrix.charpoly(Dummy("lambda")).all_roots()
    multiplicities = Counter(roots)

    for value, algebraic in multiplicities.items():
        member = lies_in_field(value, field)
        if member is None:
            undecided = True
            continue
        if not member:
            continue
        if algebraic == 1:
            # A simple root has geometric multiplicity 1: it is at least 1 by
            # definition and at most the algebraic one. Skipping the null space
            # here is what keeps the check fast --- computing it for an algebraic
            # number costs on the order of a second per eigenvalue.
            geometric = 1
        else:
            geometric = matrix.rows - int((matrix - value * eye(matrix.rows)).rank())
        inside.append((value, int(algebraic), geometric))
    return inside, undecided


def check_eigenvalues(
    matrix: MatrixBase,
    *,
    claimed: Sequence[tuple[Basic, int]],
    field: AlgebraicField,
    seconds: float,
) -> Verdict:
    """The eigenvalues in ``field``, as a multiset with algebraic multiplicities.

    ``claimed`` is a sequence of ``(value, multiplicity)`` pairs. Order is
    irrelevant and values are matched symbolically, so ``sqrt(5)/2 + 3/2``
    matches however the student chose to write it.
    """
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    for _, multiplicity in claimed:
        if multiplicity < 1:
            return errored(f"a multiplicity must be at least 1, got {multiplicity}")
    try:
        with time_limit(seconds):
            refuse_parametric(matrix)
            actual, undecided = _eigen_data(matrix, field)
    except ParametricError as exc:
        return _parametric(exc)
    except UnsupportedFieldError as exc:
        return abstained(AbstentionReason.UNPARSEABLE, str(exc))
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the eigenvalues")
    except Exception as exc:
        return errored(f"the CAS failed computing the eigenvalues: {type(exc).__name__}: {exc}")

    if undecided:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"SymPy could not decide whether every eigenvalue lies in {field.value}, so "
            "the list of eigenvalues over that field is not known to be complete",
        )

    remaining = list(actual)
    for value, multiplicity in claimed:
        # `simplify(...) == 0` compared expression trees, so a correct
        # eigenvalue written in a form the CAS does not recognise as equal was
        # refuted as "not an eigenvalue". Undecided is neither a match nor a
        # mismatch, so it abstains.
        undecided_against = None
        for index, (found, algebraic, _) in enumerate(remaining):
            matches = decide_zero(found - value, seconds=seconds)
            if matches is True:
                if algebraic != multiplicity:
                    return refuted(
                        f"eigenvalue {render(found)} has algebraic multiplicity "
                        f"{algebraic}, the claim says {multiplicity}"
                    )
                remaining.pop(index)
                break
            if matches is None and undecided_against is None:
                undecided_against = found
        else:
            if undecided_against is not None:
                return abstained(
                    AbstentionReason.UNDECIDABLE,
                    f"SymPy could not decide whether {render(value)} equals the "
                    f"eigenvalue {render(undecided_against)}",
                )
            return refuted(
                f"{render(value)} is not an eigenvalue over {field.value}; "
                f"they are {[render(v) for v, _, _ in actual]}"
            )
    if remaining:
        return refuted(
            f"the claim misses {[render(v) for v, _, _ in remaining]}, which are also "
            f"eigenvalues over {field.value}"
        )
    return verified(
        f"the {len(claimed)} eigenvalues over {field.value} match, with their multiplicities"
    )


def check_characteristic_polynomial(
    matrix: MatrixBase,
    *,
    claimed: Basic,
    variable: Symbol,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """The characteristic polynomial, compared as an expression not as a string.

    ``det(A - x I)`` and ``det(x I - A)`` differ by a sign for odd sizes, and both
    are taught. The comparison therefore accepts either, since which convention
    the course uses is not what the claim is about.
    """
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    try:
        with time_limit(seconds):
            refuse_parametric(matrix)
            # `as_expr(variable)` rather than `charpoly(variable)`. Handed a
            # symbol, `charpoly` does **not** use it: it substitutes a generator
            # of its own, so the result came back in a plain `Symbol('t')` while
            # the claim was written in the declared `Symbol('t', rational=True)`.
            # SymPy treats those as different symbols, so `t - t` did not cancel
            # and a polynomial that matched exactly abstained. Declared symbols
            # always carry a field assumption (`symbols.py`), which made this the
            # normal case rather than a corner one.
            monic = matrix.charpoly(Dummy("lambda")).as_expr(variable)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the characteristic polynomial")
    except Exception as exc:
        return errored(f"the CAS failed computing the polynomial: {type(exc).__name__}: {exc}")

    direct = compare_scalars(monic, claimed, tolerance=tolerance, seconds=seconds)
    if direct.outcome is VerificationOutcome.VERIFIED:
        return direct
    flipped = compare_scalars(
        (-1) ** matrix.rows * monic, claimed, tolerance=tolerance, seconds=seconds
    )
    if flipped.outcome is VerificationOutcome.VERIFIED:
        return verified("matches the characteristic polynomial up to the sign convention")
    return direct


def check_eigenvectors(
    matrix: MatrixBase,
    eigenvalue: Basic,
    vectors: Sequence[MatrixBase],
    *,
    seconds: float,
) -> Verdict:
    """Each vector satisfies ``(A - lambda I)v = 0`` and is non-zero.

    No reference is consulted: an eigenvector is fixed only up to scaling, so any
    non-zero multiple is the same answer and comparing against a stored vector
    would refute correct work.
    """
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    if not vectors:
        return errored("no vectors were offered to check")
    try:
        with time_limit(seconds):
            refuse_parametric(matrix, *vectors)
            shifted = matrix - eigenvalue * eye(matrix.rows)
            for index, vector in enumerate(vectors):
                if vector.cols != 1 or vector.rows != matrix.rows:
                    return errored(
                        f"vector {index} must be a column of length {matrix.rows}, got "
                        f"shape {vector.shape}"
                    )
                if decide_zero_matrix(vector, seconds=seconds) is True:
                    return refuted(
                        f"vector {index} is the zero vector, which is never an eigenvector"
                    )
                residual = shifted * vector
                # Tri-state: `not None` is True, so an undecidable residual used
                # to refute an eigenvector the CAS had not ruled out.
                is_eigenvector = decide_zero_matrix(residual, seconds=seconds)
                if is_eigenvector is None:
                    return abstained(
                        AbstentionReason.UNDECIDABLE,
                        f"SymPy could not decide whether (A - lambda I)v is zero for vector "
                        f"{index}, so it is neither confirmed nor refuted as an eigenvector",
                    )
                if not is_eigenvector:
                    return refuted(
                        f"vector {index} is not an eigenvector for "
                        f"{render(eigenvalue)}: (A - lambda I)v = {render(residual.T)}"
                    )
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "the eigenvector check")
    except Exception as exc:
        return errored(f"the CAS failed checking the eigenvectors: {type(exc).__name__}: {exc}")
    return verified(f"all {len(vectors)} vectors are eigenvectors for {render(eigenvalue)}")


def check_diagonalisability(
    matrix: MatrixBase,
    *,
    claimed: bool,
    field: AlgebraicField,
    seconds: float,
) -> Verdict:
    """Diagonalisable **over the declared field**, from the definition.

    The eigenvalues lying in the field must account for the whole dimension, and
    each must have geometric multiplicity equal to its algebraic one. Deciding it
    this way rather than through SymPy's flag is what makes ``QQ`` work as well
    as ``RR``, and what keeps the answer tied to the field the claim declared.
    """
    if (problem := _square(matrix)) is not None:
        return errored(problem)
    try:
        with time_limit(seconds):
            refuse_parametric(matrix)
            data, undecided = _eigen_data(matrix, field)
    except ParametricError as exc:
        return _parametric(exc)
    except UnsupportedFieldError as exc:
        return abstained(AbstentionReason.UNPARSEABLE, str(exc))
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "the diagonalisability check")
    except Exception as exc:
        return errored(f"the CAS failed deciding diagonalisability: {type(exc).__name__}: {exc}")

    if undecided:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"SymPy could not decide whether every eigenvalue lies in {field.value}",
        )

    algebraic_total = sum(algebraic for _, algebraic, _ in data)
    defective = [
        (value, algebraic, geometric)
        for value, algebraic, geometric in data
        if algebraic != geometric
    ]
    actual = algebraic_total == matrix.rows and not defective

    if actual == claimed:
        if actual:
            return verified(f"the matrix is diagonalisable over {field.value}, as claimed")
        return verified(f"the matrix is not diagonalisable over {field.value}, as claimed")

    if actual:
        return refuted(f"the matrix is diagonalisable over {field.value}; the claim denies it")
    if algebraic_total != matrix.rows:
        return refuted(
            f"the eigenvalues in {field.value} account for only {algebraic_total} of "
            f"{matrix.rows} dimensions, so the matrix is not diagonalisable there"
        )
    value, algebraic, geometric = defective[0]
    return refuted(
        f"eigenvalue {render(value)} has algebraic multiplicity {algebraic} but only "
        f"{geometric} independent eigenvectors, so the matrix is not diagonalisable"
    )
