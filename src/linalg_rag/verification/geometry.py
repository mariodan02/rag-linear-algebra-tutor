"""Analytic geometry: lines, planes and conics (23.2% and 3.5%).

Two of the five exercise-book chapters, and almost none of it needs new
machinery. A line is a point plus a one-dimensional direction, a plane a point
plus a two-dimensional one --- an **affine subspace**, which is a
:class:`~linalg_rag.verification.subspaces.Subspace` with a base point attached.
Incidence, parallelism, intersection and equality all follow from that, and the
cartesian form is nothing but the solution set of a linear system, which
:mod:`~linalg_rag.verification.systems` already decides.

The consequence worth stating: **a parametric and a cartesian description of the
same line both verify.** They are the same point set, and the exercises ask for
each interchangeably. Comparing coefficient lists would refute one of them, and
would also refute the same line written with a different base point or a scaled
direction vector --- all of which are correct answers.

**"Parallel" is partitioned, not assumed.** Textbooks disagree about whether
coincident lines count as parallel, and guessing would make the verifier agree
with the course roughly half the time on a term that appears in 41.9% of the
geometric solutions. So the relation is reported as one of four disjoint cases
--- coincident, parallel, incident, skew --- and mapping the course's wording
onto them is the claim's job, not this module's.

Perpendicularity needs a form, for the reason
:mod:`~linalg_rag.verification.orthogonality` gives: it is not defined until one
is declared.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from sympy import Basic, Integer, Matrix, Rational, simplify, sqrt
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.numeric import compare_scalars, decide_zero, decide_zero_matrix
from linalg_rag.verification.orthogonality import BilinearForm
from linalg_rag.verification.subspaces import (
    ParametricError,
    Subspace,
    UndecidableError,
    check_subspace_equality,
    image_of,
    intersection_of,
    kernel_of,
    refuse_parametric,
    span_of,
    sum_of,
)
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, render, verified

__all__ = [
    "AffineSubspace",
    "ConicType",
    "RelativePosition",
    "check_conic_canonical_form",
    "check_conic_type",
    "check_distance_value",
    "check_perpendicular",
    "check_point_incidence",
    "check_relative_position",
    "check_same_object",
    "classify_conic",
    "from_cartesian",
    "from_parametric",
    "intersection",
    "relative_position",
]


class RelativePosition(StrEnum):
    """How two affine subspaces sit relative to one another.

    Four disjoint cases, so that a claim can say which it means. ``PARALLEL``
    here excludes ``COINCIDENT``: many Italian textbooks call coincident lines
    parallel and many do not, and a verifier that picked one convention would
    silently disagree with the other half of the time.
    """

    COINCIDENT = "coincident"
    PARALLEL = "parallel"
    INCIDENT = "incident"
    SKEW = "skew"


class AffineSubspace:
    """``base + direction``: a point, a line, a plane, or all of ``F^n``."""

    def __init__(self, base: MatrixBase, direction: Subspace) -> None:
        if base.cols != 1:
            raise ValueError(f"the base point must be a column vector, got {base.shape}")
        if base.rows != direction.ambient_dim:
            raise ValueError(
                f"the base point lives in F^{base.rows} but the direction is in "
                f"F^{direction.ambient_dim}"
            )
        self.base = base
        self.direction = direction

    @property
    def ambient_dim(self) -> int:
        return self.direction.ambient_dim

    @property
    def dimension(self) -> int:
        """0 for a point, 1 for a line, 2 for a plane."""
        return self.direction.dimension

    def contains(self, point: MatrixBase, *, seconds: float) -> bool:
        """Whether ``point`` lies on this object. Raises when SymPy cannot say."""
        refuse_parametric(point, self.base, self.direction.generators)
        offset = point - self.base
        if self.direction.generators.cols == 0:
            # This object is a single point, so containment *is* "is the offset
            # zero" --- and `bool(offset.is_zero_matrix)` read an undecided
            # entry as False, refuting a point that does lie on the object.
            decided = decide_zero_matrix(offset, seconds=seconds)
            if decided is None:
                raise UndecidableError("whether the point coincides with this object")
            return decided
        base_rank = int(self.direction.generators.rank())
        extended = Matrix.hstack(self.direction.generators, offset)
        return int(extended.rank()) == base_rank


def from_parametric(
    point: MatrixBase, directions: Sequence[MatrixBase], ambient_dim: int
) -> AffineSubspace:
    """``P + span{v1, ...}``, the form the exercises write most often."""
    return AffineSubspace(point, span_of(list(directions), ambient_dim))


def from_cartesian(matrix: MatrixBase, rhs: MatrixBase) -> AffineSubspace | None:
    """The solution set of ``Ax = b``, or ``None`` when there is none.

    This is the whole of the cartesian form: a line in the plane is one equation,
    a line in space is two, a plane in space is one. Nothing here special-cases
    them, which is why a 2D line and a 3D plane take the same path.
    """
    refuse_parametric(matrix, rhs)
    augmented = Matrix.hstack(matrix, rhs)
    if int(matrix.rank()) != int(augmented.rank()):
        return None
    particular = matrix.gauss_jordan_solve(rhs)[0]
    # gauss_jordan_solve returns a parametrised family; setting its free
    # parameters to zero picks one point, and the kernel supplies the rest.
    free = particular.free_symbols - matrix.free_symbols - rhs.free_symbols
    base = particular.subs(dict.fromkeys(free, 0))
    return AffineSubspace(Matrix(base), kernel_of(matrix))


def _parametric(exc: ParametricError) -> Verdict:
    return abstained(AbstentionReason.UNDECIDABLE, str(exc))


def _timeout(seconds: float, what: str) -> Verdict:
    return abstained(AbstentionReason.TIMEOUT, f"{what} exceeded the {seconds}s budget")


def check_point_incidence(
    point: MatrixBase, target: AffineSubspace, *, claimed_on: bool, seconds: float
) -> Verdict:
    """Whether a point lies on a line or plane."""
    if point.cols != 1 or point.rows != target.ambient_dim:
        return errored(
            f"the point must be a column vector of length {target.ambient_dim}, got "
            f"shape {point.shape}"
        )
    try:
        with time_limit(seconds):
            actual = target.contains(point, seconds=seconds)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "the incidence check")
    except Exception as exc:
        return errored(f"the CAS failed deciding incidence: {type(exc).__name__}: {exc}")

    if actual == claimed_on:
        return verified(
            f"{render(point.T)} {'lies on' if actual else 'does not lie on'} the object, as claimed"
        )
    return refuted(
        f"{render(point.T)} {'lies on' if actual else 'does not lie on'} the object, "
        "contrary to the claim"
    )


def check_same_object(first: AffineSubspace, second: AffineSubspace, *, seconds: float) -> Verdict:
    """Two descriptions of the same point set.

    This is what makes a parametric answer and a cartesian one both verify, and
    what lets the base point and the direction vectors be chosen freely.
    """
    if first.ambient_dim != second.ambient_dim:
        return refuted(
            f"the objects live in different spaces: F^{first.ambient_dim} and "
            f"F^{second.ambient_dim}"
        )
    directions = check_subspace_equality(first.direction, second.direction, seconds=seconds)
    if directions.outcome is not VerificationOutcome.VERIFIED:
        return Verdict(
            outcome=directions.outcome,
            abstention_reason=directions.abstention_reason,
            detail=f"the directions differ: {directions.detail}",
        )
    try:
        with time_limit(seconds):
            joined = first.contains(second.base, seconds=seconds)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "comparing the objects")
    except Exception as exc:
        return errored(f"the CAS failed comparing the objects: {type(exc).__name__}: {exc}")

    if joined:
        return verified("the two descriptions denote the same object")
    return refuted("same direction, but the objects are parallel and distinct")


def relative_position(
    first: AffineSubspace, second: AffineSubspace, *, seconds: float
) -> RelativePosition:
    """Classify two affine subspaces into the four disjoint cases."""
    refuse_parametric(
        first.base, second.base, first.direction.generators, second.direction.generators
    )
    combined = sum_of(first.direction, second.direction)
    nested = combined.dimension in (first.dimension, second.dimension)
    offset = second.base - first.base
    # They meet exactly when the offset lies in the sum of the two directions.
    if combined.generators.cols == 0:
        # Two points meet exactly when they coincide, and `bool(None)` read an
        # undecided offset as "they do not", certifying PARALLEL for points
        # that are the same point.
        met = decide_zero_matrix(offset, seconds=seconds)
        if met is None:
            raise UndecidableError("whether the two points coincide")
        meets = met
    else:
        base_rank = int(combined.generators.rank())
        meets = int(Matrix.hstack(combined.generators, offset).rank()) == base_rank

    if nested and meets:
        # Nested directions and a shared point: one contains the other, and when
        # the dimensions agree they are the same object.
        if first.dimension == second.dimension:
            return RelativePosition.COINCIDENT
        return RelativePosition.INCIDENT
    if nested:
        return RelativePosition.PARALLEL
    if meets:
        return RelativePosition.INCIDENT
    return RelativePosition.SKEW


def check_relative_position(
    first: AffineSubspace,
    second: AffineSubspace,
    *,
    claimed: RelativePosition,
    seconds: float,
) -> Verdict:
    """The relation between two lines or planes, against a claimed one."""
    if first.ambient_dim != second.ambient_dim:
        return errored(
            f"the objects live in different spaces: F^{first.ambient_dim} and "
            f"F^{second.ambient_dim}"
        )
    try:
        with time_limit(seconds):
            actual = relative_position(first, second, seconds=seconds)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "classifying the relative position")
    except Exception as exc:
        return errored(f"the CAS failed classifying the position: {type(exc).__name__}: {exc}")

    if actual is claimed:
        return verified(f"the objects are {actual.value}, as claimed")
    return refuted(f"the objects are {actual.value}, the claim says {claimed.value}")


def check_perpendicular(
    first: AffineSubspace,
    second: AffineSubspace,
    form: BilinearForm,
    *,
    claimed_perpendicular: bool,
    seconds: float,
) -> Verdict:
    """Perpendicularity of the directions, under a declared form."""
    try:
        with time_limit(seconds):
            refuse_parametric(first.direction.generators, second.direction.generators)
            left = first.direction.generators
            right = second.direction.generators
            products = left.T * form.gram * right
            # `bool(...is_zero_matrix)` read an undecided product as "not
            # perpendicular" and refuted correct work; undecided abstains.
            decided = decide_zero_matrix(products, seconds=seconds)
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "the perpendicularity check")
    except Exception as exc:
        return errored(f"the CAS failed deciding perpendicularity: {type(exc).__name__}: {exc}")

    if decided is None:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            "SymPy could not decide whether every pairwise product vanishes, so "
            "perpendicularity is undecided",
        )
    actual = decided
    if actual == claimed_perpendicular:
        return verified(
            f"the directions are {'perpendicular' if actual else 'not perpendicular'}, as claimed"
        )
    return refuted(
        f"the directions are {'perpendicular' if actual else 'not perpendicular'}, "
        "contrary to the claim"
    )


def check_distance_value(
    first: AffineSubspace,
    second: AffineSubspace,
    form: BilinearForm,
    *,
    claimed: Basic,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """The distance between two lines, planes or points.

    One formula for every configuration: the distance is the length of the part
    of ``q - p`` that no direction of either object can absorb, that is, of its
    component orthogonal to ``U + W``. Point-to-plane, skew lines and parallel
    planes are the same computation with different direction spaces, so none of
    them is special-cased --- and objects that meet come out at zero without
    needing a separate branch.

    A positive definite form is required: a distance is a length.
    """
    if first.ambient_dim != second.ambient_dim:
        return errored(
            f"the objects live in different spaces: F^{first.ambient_dim} and "
            f"F^{second.ambient_dim}"
        )
    if form.dimension != first.ambient_dim:
        return errored(
            f"the declared form acts on F^{form.dimension} but the objects live in "
            f"F^{first.ambient_dim}"
        )
    try:
        with time_limit(seconds):
            refuse_parametric(
                first.base, second.base, first.direction.generators, second.direction.generators
            )
            if not form.is_positive_definite:
                return errored(
                    "a distance needs a positive definite form: without one it is not a length"
                )
            offset = second.base - first.base
            combined = sum_of(first.direction, second.direction)
            spanning = combined.generators
            if spanning.cols == 0:
                residual = offset
            else:
                basis = image_of(spanning).generators
                middle = basis.T * form.gram * basis
                degenerate = decide_zero(middle.det(), seconds=seconds)
                if degenerate is None:
                    raise UndecidableError("whether the form is degenerate on the directions")
                if degenerate:
                    return errored(
                        "the form is degenerate on the directions involved, so the "
                        "distance is not defined"
                    )
                residual = offset - basis * middle.inv() * basis.T * form.gram * offset
            actual = sqrt((residual.T * form.gram * residual)[0, 0])
    except ParametricError as exc:
        return _parametric(exc)
    except TimeLimitExceeded:
        return _timeout(seconds, "computing the distance")
    except Exception as exc:
        return errored(f"the CAS failed computing the distance: {type(exc).__name__}: {exc}")

    if claimed.is_negative is True:
        return refuted(f"a distance cannot be negative, the claim says {render(claimed)}")
    return compare_scalars(actual, claimed, tolerance=tolerance, seconds=seconds)


def intersection(
    first: AffineSubspace, second: AffineSubspace, *, seconds: float
) -> AffineSubspace | None:
    """Where two objects meet, or ``None`` when they do not.

    Solved as a single linear system in the two parameter vectors, so a line
    meeting a plane and two planes meeting in a line take the same path.
    """
    refuse_parametric(
        first.base, second.base, first.direction.generators, second.direction.generators
    )
    left = first.direction.generators
    right = second.direction.generators
    offset = second.base - first.base
    joined = Matrix.hstack(left, -right) if right.cols else left
    if joined.cols == 0:
        # Truthiness read an undecided offset as "they do not meet"; `None`
        # here means no intersection, so undecided must raise instead.
        met = decide_zero_matrix(offset, seconds=seconds)
        if met is None:
            raise UndecidableError("whether the two points coincide")
        return first if met else None

    augmented = Matrix.hstack(joined, offset)
    if int(joined.rank()) != int(augmented.rank()):
        return None
    solution = joined.gauss_jordan_solve(offset)[0]
    free = solution.free_symbols - joined.free_symbols - offset.free_symbols
    coefficients = Matrix(solution.subs(dict.fromkeys(free, 0)))
    meeting_point = first.base + left * coefficients[: left.cols, 0]

    # The direction of the intersection is the intersection of the directions.
    shared = intersection_of(first.direction, second.direction)
    return AffineSubspace(Matrix(meeting_point), shared)


# ---------------------------------------------------------------------------
# Conics
# ---------------------------------------------------------------------------


class ConicType(StrEnum):
    """Classification of a real conic, degeneracy included as an outcome.

    Degenerate cases are not errors: "the equation represents two intersecting
    lines" is a correct answer to an exercise, and the classification exercises
    in the corpus include them on purpose.
    """

    ELLIPSE = "ellipse"
    # Taught separately by the exercise book, whose canonical-form theorem lists
    # "ellisse immaginaria canonica: x^2/a^2 + y^2/b^2 = -1" beside the real one.
    # An earlier version collapsed the two, which would have marked "imaginary
    # ellipse" wrong on an exercise whose whole point is that the conic has no
    # real points.
    IMAGINARY_ELLIPSE = "imaginary_ellipse"
    PARABOLA = "parabola"
    HYPERBOLA = "hyperbola"
    DEGENERATE = "degenerate"


def _conic_matrices(coefficients: Sequence[Basic]) -> tuple[MatrixBase, MatrixBase]:
    """``(A, A33)`` for ``a x^2 + b xy + c y^2 + d x + e y + f = 0``."""
    a, b, c, d, e, f = coefficients
    half = Rational(1, 2)
    full = Matrix(
        [
            [a, b * half, d * half],
            [b * half, c, e * half],
            [d * half, e * half, f],
        ]
    )
    return full, full[:2, :2]


def classify_conic(coefficients: Sequence[Basic], *, seconds: float = 10.0) -> ConicType:
    """Classify by the invariants, the way the course does.

    ``det(A) = 0`` is degenerate; otherwise the sign of ``det(A33)`` separates
    ellipse, parabola and hyperbola.
    """
    if len(coefficients) != 6:
        raise ValueError(
            "a conic has six coefficients (a, b, c, d, e, f) for "
            "a x^2 + b xy + c y^2 + d x + e y + f"
        )
    full, minor = _conic_matrices(coefficients)
    refuse_parametric(full)
    # `det() == 0` compares expression trees, so a determinant that is zero
    # without displaying as `0` classified a degenerate conic as non-degenerate.
    # Both invariants are asked of the CAS, and an undecided one abstains.
    if (degenerate := decide_zero(full.det(), seconds=seconds)) is None:
        raise UndecidableError("whether the conic's determinant is zero")
    if degenerate:
        return ConicType.DEGENERATE
    minor_det = minor.det()
    if (parabolic := decide_zero(minor_det, seconds=seconds)) is None:
        raise UndecidableError("whether det(A33) is zero")
    if parabolic:
        return ConicType.PARABOLA
    if minor_det < 0:
        return ConicType.HYPERBOLA
    # Both ellipse cases have det(A33) > 0. They are told apart by the sign of
    # det(A) against the trace: same sign means the equation has no real
    # solutions at all.
    return ConicType.IMAGINARY_ELLIPSE if full.det() * minor.trace() > 0 else ConicType.ELLIPSE


def check_conic_type(
    coefficients: Sequence[Basic], *, claimed: ConicType, seconds: float
) -> Verdict:
    """The type of a conic, against a claimed one."""
    try:
        with time_limit(seconds):
            actual = classify_conic(coefficients, seconds=seconds)
    except ParametricError as exc:
        return _parametric(exc)
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "classifying the conic")
    except Exception as exc:
        return errored(f"the CAS failed classifying the conic: {type(exc).__name__}: {exc}")

    if actual is claimed:
        return verified(f"the conic is {actual.value}, as claimed")
    return refuted(f"the conic is {actual.value}, the claim says {claimed.value}")


def _zero(value: Basic, *, seconds: float) -> bool:
    """Whether ``value`` is zero, asked of the CAS and never read off its form.

    A coefficient written ``2 - 2`` is zero, and a structural ``!= 0`` would call
    it non-zero. Undecided raises, so the check abstains instead of guessing.
    """
    vanishes = decide_zero(value, seconds=seconds)
    if vanishes is None:
        raise UndecidableError("whether a coefficient of the conic is zero")
    return vanishes


def _is_canonical_shape(
    coefficients: Sequence[Basic], kind: ConicType, *, seconds: float
) -> str | None:
    """Whether an equation is written in one of the four canonical shapes.

    Needed because metric equivalence alone is not enough: a conic is trivially
    equivalent to itself, so without this the original equation would verify as
    its own canonical form.
    """
    a, b, c, d, e, f = (not _zero(x, seconds=seconds) for x in coefficients)
    if b:
        return "a canonical equation has no xy term"
    if kind is ConicType.PARABOLA:
        # The book writes `y = a x^2`, i.e. one pure square, one linear term in
        # the other variable, and no constant. Either variable may play either
        # role: which axis is called x is not fixed by the theorem.
        along_x = a and not c and not d and e and not f
        along_y = c and not a and not e and d and not f
        if not (along_x or along_y):
            return "a canonical parabola is `y = a x^2`: one square, one linear term, no constant"
        return None
    if d or e:
        return "a canonical central conic has no linear terms"
    if not f:
        return "a canonical central conic has a non-zero constant term"
    return None


def _metrically_equivalent(
    first: Sequence[Basic], second: Sequence[Basic], *, seconds: float
) -> bool:
    """Whether two conics differ by a rigid motion and a non-zero scale factor.

    Rigid motions leave ``det(A)`` and the eigenvalues of ``A33`` alone; scaling
    the equation by ``mu`` multiplies the eigenvalues by ``mu`` and ``det(A)`` by
    ``mu^3``. So the test is: is there a ``mu`` matching the eigenvalue multisets
    which also matches the determinants?

    Comparing this way rather than against a computed canonical form is what
    makes the check convention-free. The book's own algorithm ends with
    "effettuare le opportune semplificazioni per arrivare alla forma canonica
    desiderata" --- an under-determined step --- so any verifier that fixed one
    output would refute the equally correct answers that simplified differently,
    starting with the choice of which axis to call x.
    """
    full_a, minor_a = _conic_matrices(first)
    full_b, minor_b = _conic_matrices(second)
    eigen_a = sorted(minor_a.eigenvals(multiple=True), key=str)
    eigen_b = sorted(minor_b.eigenvals(multiple=True), key=str)
    if len(eigen_a) != len(eigen_b):
        return False

    # Both pairings of the two eigenvalues are tried, which is exactly what
    # absorbs the axis swap: x^2/4 + y^2/9 = 1 and x^2/9 + y^2/4 = 1 are the same
    # conic seen from two equally canonical frames.
    for pairing in ([0, 1], [1, 0]):
        candidates = set()
        for index, position in enumerate(pairing):
            if not _zero(eigen_b[position], seconds=seconds):
                candidates.add(simplify(eigen_a[index] / eigen_b[position]))
        for scale in candidates or {Integer(1)}:
            if _zero(scale, seconds=seconds):
                continue
            if not all(
                _zero(eigen_a[i] - scale * eigen_b[p], seconds=seconds)
                for i, p in enumerate(pairing)
            ):
                continue
            if _zero(full_a.det() - scale**3 * full_b.det(), seconds=seconds):
                return True
    return False


def check_conic_canonical_form(
    coefficients: Sequence[Basic],
    *,
    claimed: Sequence[Basic],
    seconds: float,
) -> Verdict:
    """Whether ``claimed`` is a canonical form of the conic ``coefficients``.

    Two conditions, and both are needed. The claimed equation must be *written*
    in one of the four canonical shapes the exercise book's theorem lists, and it
    must denote the *same* conic up to a rigid motion and a scale factor.
    Dropping the first would let the original verify as its own canonical form;
    dropping the second would accept any canonical equation at all.
    """
    if len(coefficients) != 6 or len(claimed) != 6:
        return errored(
            "a conic has six coefficients (a, b, c, d, e, f) for "
            "a x^2 + b xy + c y^2 + d x + e y + f"
        )
    try:
        with time_limit(seconds):
            original_kind = classify_conic(coefficients, seconds=seconds)
            if original_kind is ConicType.DEGENERATE:
                return errored(
                    "the conic is degenerate, and the canonical forms the course states "
                    "are for non-degenerate conics"
                )
            claimed_kind = classify_conic(claimed, seconds=seconds)
            if claimed_kind is not original_kind:
                return refuted(
                    f"the claimed equation is {claimed_kind.value} while the conic is "
                    f"{original_kind.value}"
                )
            if (problem := _is_canonical_shape(claimed, claimed_kind, seconds=seconds)) is not None:
                return refuted(f"the claimed equation is not in canonical form: {problem}")
            equivalent = _metrically_equivalent(coefficients, claimed, seconds=seconds)
    except ParametricError as exc:
        return _parametric(exc)
    except ValueError as exc:
        return errored(str(exc))
    except TimeLimitExceeded:
        return _timeout(seconds, "reducing the conic")
    except Exception as exc:
        return errored(f"the CAS failed reducing the conic: {type(exc).__name__}: {exc}")

    if equivalent:
        return verified(f"a canonical form of this {original_kind.value}")
    return refuted(
        "the claimed equation is canonical but is not this conic: no rotation and "
        "translation carries one onto the other"
    )
