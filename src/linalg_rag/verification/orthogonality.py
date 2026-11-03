"""Inner products, orthogonality and projection (19.7% of the worked solutions).

**The bilinear form is declared, never assumed.** This is the rule the module is
built around. The GAL course does not use the standard dot product throughout ---
the exercise book works with general symmetric forms, and UGMathBench devotes a
whole topic to inner products --- so "are these vectors orthogonal?" has no
answer until the form is stated. Defaulting to the identity would silently answer
a *different* question from the one the exercise asked, and it would agree with
the reference often enough to look correct.

The form is a symmetric matrix ``G`` with ``<u, v> = u^T G v``. Symmetry is
checked, not assumed: an asymmetric ``G`` does not give ``<u, v> = <v, u>``, so
"orthogonal" would stop being a symmetric relation and the results would depend
on the order the claim happened to list its vectors.

Positive-definiteness is required only where a **norm** is involved. The course
also studies indefinite symmetric forms --- that is what the conics chapter is
about --- and orthogonality is perfectly meaningful there, while a norm is not:
``<v, v>`` can be negative, and a claimed length would be the square root of a
negative number. So the requirement is attached to the checks that need it
rather than to the form itself.

Value comparisons go through ``numeric.compare_scalars``, so the exactness
policy (D16) applies here too. That matters more here than elsewhere: norms are
full of square roots, and ``sqrt(2)`` against ``1.414`` is exactly the rounded
answer D16 abstains on rather than crediting or refuting.
"""

from __future__ import annotations

from collections.abc import Sequence

from sympy import Basic, Matrix, acos, eye, sqrt, zeros
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.numeric import (
    compare_matrices,
    compare_scalars,
    decide_zero,
    decide_zero_matrix,
)
from linalg_rag.verification.subspaces import (
    ParametricError,
    Subspace,
    check_is_basis,
    check_subspace_equality,
    image_of,
    kernel_of,
    refuse_parametric,
)
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, render, verified

__all__ = [
    "BilinearForm",
    "check_angle_value",
    "check_inner_product_value",
    "check_norm_value",
    "check_orthogonal_basis",
    "check_orthogonal_complement",
    "check_orthogonal_set",
    "check_projection",
    "orthogonal_complement",
    "standard_form",
]


# Carries the field the form is over (D18), for the reason `lies_in_field` gives.
class BilinearForm:
    """A symmetric bilinear form ``<u, v> = u^T G v`` on ``F^n``.

    Constructed explicitly, including for the standard dot product, so that a
    claim always records which form it was decided under.
    """

    def __init__(self, gram: MatrixBase) -> None:
        if gram.rows != gram.cols:
            raise ValueError(f"a bilinear form needs a square matrix, got {gram.shape}")
        if gram.rows < 1:
            raise ValueError("a bilinear form needs at least one dimension")
        refuse_parametric(gram)
        if gram != gram.T:
            raise ValueError(
                "the matrix of the form is not symmetric, so <u, v> and <v, u> would "
                "differ and orthogonality would depend on the order the vectors were "
                "listed in"
            )
        self.gram = gram
        self.dimension = int(gram.rows)

    def of(self, first: MatrixBase, second: MatrixBase) -> Basic:
        """``<first, second>``. Both must be column vectors of the right length."""
        for vector in (first, second):
            if vector.cols != 1 or vector.rows != self.dimension:
                raise ValueError(
                    f"the form acts on column vectors of length {self.dimension}, got "
                    f"shape {vector.shape}"
                )
        return (first.T * self.gram * second)[0, 0]

    @property
    def is_positive_definite(self) -> bool:
        return bool(self.gram.is_positive_definite)


def standard_form(dimension: int) -> BilinearForm:
    """The dot product on ``F^n``. Still constructed, never implied."""
    return BilinearForm(eye(dimension))


def _parametric(exc: ParametricError) -> Verdict:
    return abstained(AbstentionReason.UNDECIDABLE, str(exc))


def _timeout(seconds: float, what: str) -> Verdict:
    return abstained(AbstentionReason.TIMEOUT, f"{what} exceeded the {seconds}s budget")


def check_inner_product_value(
    first: MatrixBase,
    second: MatrixBase,
    form: BilinearForm,
    *,
    claimed: Basic,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """``<u, v>`` against a claimed value, under the exactness policy (D16)."""
    try:
        with time_limit(seconds):
            refuse_parametric(first, second)
            actual = form.of(first, second)
    except ParametricError as exc:
        return _parametric(exc)
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the inner product")
    except Exception as exc:
        return errored(f"the CAS failed computing the inner product: {type(exc).__name__}: {exc}")
    return compare_scalars(actual, claimed, tolerance=tolerance, seconds=seconds)


def check_norm_value(
    vector: MatrixBase,
    form: BilinearForm,
    *,
    claimed: Basic,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """``||v||`` against a claimed value.

    Refuses an indefinite form: without positive-definiteness ``<v, v>`` may be
    negative and the "length" would be imaginary. That is a fact about the form
    the claim was stated under, not about the vector, so it is an error rather
    than a refutation.
    """
    try:
        with time_limit(seconds):
            refuse_parametric(vector)
            if not form.is_positive_definite:
                return errored(
                    "the declared form is not positive definite, so it has no norm: "
                    "<v, v> can be negative. Orthogonality is still meaningful, a length "
                    "is not"
                )
            square = form.of(vector, vector)
    except ParametricError as exc:
        return _parametric(exc)
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the norm")
    except Exception as exc:
        return errored(f"the CAS failed computing the norm: {type(exc).__name__}: {exc}")

    # Compared squared, so that no square root has to be simplified into a form
    # SymPy can recognise. `sqrt(8)` and `2*sqrt(2)` are the same number and the
    # comparison should not depend on which one the student wrote.
    #
    # Squaring loses the sign, so a negative claim has to be caught first: a
    # claimed norm of -2 would otherwise verify against a true norm of 2.
    if claimed.is_negative is True:
        return refuted(f"a norm cannot be negative, the claim says {render(claimed)}")
    return compare_scalars(square, claimed**2, tolerance=tolerance, seconds=seconds)


def check_angle_value(
    first: MatrixBase,
    second: MatrixBase,
    form: BilinearForm,
    *,
    claimed: Basic,
    as_cosine: bool = False,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """The angle between two **vectors**, as ``arccos(<u,v> / (|u| |v|))``.

    With ``as_cosine`` the claim asserts the **cosine** instead, and the check
    stops one step earlier: same quantity, stated in the unit the corpus uses
    (D77). The claim declares which; nothing here infers it.

    Between vectors and not between lines, and with the sign kept. Both choices
    come from the corpus rather than from convention.

    The exercise book states that "the angle between two lines is the angle
    between their respective direction vectors" and computes, for one pair,
    ``arccos(-3 / (sqrt(6) sqrt(14)))`` --- a **negative** cosine, so an obtuse
    angle. Taking the absolute value, which is the more common textbook
    convention and gives the acute angle, would refute that answer.

    But an angle that keeps its sign is only well defined once the direction
    vectors are fixed, since a line's direction is determined up to sign and
    flipping it flips the cosine. So the claim supplies the vectors it means,
    which is exactly what the exercises do, instead of a line from which a
    direction would have to be chosen --- and choosing it here would decide the
    answer rather than check it.
    """
    try:
        with time_limit(seconds):
            refuse_parametric(first, second)
            if not form.is_positive_definite:
                return errored(
                    "an angle needs a positive definite form: without one the norms "
                    "in the denominator are not lengths"
                )
            inner = form.of(first, second)
            norms = sqrt(form.of(first, first)) * sqrt(form.of(second, second))
            # `norms == 0` compared expression trees, so a hidden-zero norm
            # slipped past and the undefined angle was then verified against
            # the claim.
            zero_norms = decide_zero(norms, seconds=seconds)
            if zero_norms is None:
                return abstained(
                    AbstentionReason.UNDECIDABLE,
                    "SymPy could not decide whether one of the vectors is zero, and the "
                    "angle with the zero vector is not defined",
                )
            if zero_norms:
                return errored("the angle with the zero vector is not defined")
            cosine = inner / norms
            actual = cosine if as_cosine else acos(cosine)
    except ParametricError as exc:
        return _parametric(exc)
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the angle")
    except Exception as exc:
        return errored(f"the CAS failed computing the angle: {type(exc).__name__}: {exc}")
    return compare_scalars(actual, claimed, tolerance=tolerance, seconds=seconds)


def check_orthogonal_set(
    vectors: Sequence[MatrixBase],
    form: BilinearForm,
    *,
    claimed_orthonormal: bool,
    seconds: float,
) -> Verdict:
    """Pairwise orthogonality, plus unit length when orthonormality is claimed.

    A set containing the zero vector is orthogonal --- vacuously --- but never
    orthonormal, and saying so explicitly beats letting the norm check produce a
    confusing message about zero.
    """
    try:
        with time_limit(seconds):
            if vectors:
                refuse_parametric(*vectors)
            for index, first in enumerate(vectors):
                for offset, second in enumerate(vectors[index + 1 :], start=index + 1):
                    product = form.of(first, second)
                    # `.simplify() != 0` compared expression trees, so a product
                    # that is exactly zero without displaying as `0` refuted an
                    # orthogonal pair.
                    vanishes = decide_zero(product, seconds=seconds)
                    if vanishes is None:
                        return abstained(
                            AbstentionReason.UNDECIDABLE,
                            f"SymPy could not decide whether vectors {index} and {offset} "
                            f"are orthogonal: their product is {render(product)}",
                        )
                    if not vanishes:
                        return refuted(
                            f"vectors {index} and {offset} are not orthogonal: "
                            f"their product is {render(product)}"
                        )
            if claimed_orthonormal:
                for index, vector in enumerate(vectors):
                    square = form.of(vector, vector)
                    unit = decide_zero(square - 1, seconds=seconds)
                    if unit is None:
                        return abstained(
                            AbstentionReason.UNDECIDABLE,
                            f"SymPy could not decide whether vector {index} has unit "
                            f"length: <v, v> = {render(square)}",
                        )
                    if not unit:
                        return refuted(
                            f"vector {index} does not have unit length: <v, v> = {render(square)}"
                        )
    except ParametricError as exc:
        return _parametric(exc)
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "the orthogonality check")
    except Exception as exc:
        return errored(f"the CAS failed deciding orthogonality: {type(exc).__name__}: {exc}")

    label = "orthonormal" if claimed_orthonormal else "pairwise orthogonal"
    return verified(f"the {len(vectors)} vectors are {label}, as claimed")


def check_orthogonal_basis(
    vectors: Sequence[MatrixBase],
    target: Subspace,
    form: BilinearForm,
    *,
    claimed_orthonormal: bool,
    seconds: float,
) -> Verdict:
    """An orthogonal (or orthonormal) basis of ``target``.

    This is what verifying a Gram--Schmidt output amounts to, and it is a
    composition rather than new mathematics: a basis of the same subspace (which
    already accepts any correct basis) that is additionally orthogonal. Nothing
    compares against the vectors Gram--Schmidt would have produced --- running it
    in a different order gives a different, equally correct answer.
    """
    basis = check_is_basis(list(vectors), target, seconds=seconds)
    if basis.outcome is not VerificationOutcome.VERIFIED:
        return basis
    orthogonal = check_orthogonal_set(
        vectors, form, claimed_orthonormal=claimed_orthonormal, seconds=seconds
    )
    if orthogonal.outcome is not VerificationOutcome.VERIFIED:
        return Verdict(
            outcome=orthogonal.outcome,
            abstention_reason=orthogonal.abstention_reason,
            detail=f"the vectors are a basis of the target but not orthogonal: {orthogonal.detail}",
        )
    label = "orthonormal" if claimed_orthonormal else "orthogonal"
    return verified(f"the vectors are an {label} basis of the target")


def orthogonal_complement(target: Subspace, form: BilinearForm) -> Subspace:
    """``W^perp``: the vectors the form sends to zero against all of ``W``.

    It is the kernel of ``B^T G``, which is why it needs no machinery of its own
    --- the subspace descriptors already cover it (D15).
    """
    refuse_parametric(target.generators, form.gram)
    if target.generators.cols == 0:
        # The complement of the zero subspace is the whole space.
        return Subspace(eye(form.dimension), form.dimension)
    return kernel_of(target.generators.T * form.gram)


def check_orthogonal_complement(
    target: Subspace, claimed: Subspace, form: BilinearForm, *, seconds: float
) -> Verdict:
    """``W^perp`` against a claimed subspace, compared as subspaces not as lists."""
    try:
        with time_limit(seconds):
            actual = orthogonal_complement(target, form)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the orthogonal complement")
    except Exception as exc:
        return errored(f"the CAS failed computing the complement: {type(exc).__name__}: {exc}")
    return check_subspace_equality(actual, claimed, seconds=seconds)


def check_projection(
    vector: MatrixBase,
    target: Subspace,
    form: BilinearForm,
    *,
    claimed: MatrixBase,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """The projection of ``v`` onto ``W``, which *is* unique unlike a basis.

    Computed as ``B (B^T G B)^{-1} B^T G v`` over a basis ``B`` of the target,
    taking the column space first so that a redundant generating set does not
    make the middle factor singular.
    """
    if claimed.cols != 1 or claimed.rows != target.ambient_dim:
        return errored(
            f"a projection is a column vector of length {target.ambient_dim}, got shape "
            f"{claimed.shape}"
        )
    try:
        with time_limit(seconds):
            refuse_parametric(vector, claimed, target.generators, form.gram)
            if target.generators.cols == 0:
                projection: MatrixBase = zeros(target.ambient_dim, 1)
            else:
                basis = image_of(target.generators).generators
                middle = basis.T * form.gram * basis
                # `det() == 0` compares expression trees, so a hidden-zero
                # determinant slipped past this gate into `.inv()`.
                degenerate = decide_zero(middle.det(), seconds=seconds)
                if degenerate is None:
                    return abstained(
                        AbstentionReason.UNDECIDABLE,
                        "SymPy could not decide whether the form is degenerate on the "
                        "target subspace, so the projection is not computed",
                    )
                if degenerate:
                    return errored(
                        "the form is degenerate on the target subspace, so the "
                        "projection is not defined"
                    )
                projection = basis * middle.inv() * basis.T * form.gram * vector
            residual = (projection - claimed).applyfunc(lambda e: e.simplify())
    except ParametricError as exc:
        return _parametric(exc)
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the projection")
    except Exception as exc:
        return errored(f"the CAS failed computing the projection: {type(exc).__name__}: {exc}")

    # `is_zero_matrix` is tri-state; only a definite True certifies. An
    # undecided residual falls through to the entrywise comparison below, which
    # is the path that knows how to abstain.
    if decide_zero_matrix(residual, seconds=seconds) is True:
        return verified("the claimed vector is the projection onto the target")
    # A projection has one right answer, so the entries are compared under the
    # same exactness policy as any other value (D16).
    return compare_matrices(
        Matrix(projection),
        Matrix(claimed),
        tolerance=tolerance,
        seconds=seconds,
        max_entries=max(1, target.ambient_dim),
    )
