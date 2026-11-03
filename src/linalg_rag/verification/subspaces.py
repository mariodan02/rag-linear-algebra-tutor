"""Property checks: the family with no unique answer.

D15's measurement found that the dominant question in the GAL corpus is not
"compute a number" but "exhibit an object" or "decide a property" --- basis and
dimension alone are 41.0% of the worked solutions, kernel and image 16.4%,
linear independence 11.9%. Those have **no unique answer**: any basis of `V` is a
basis of `V`. Comparing a student's basis against a reference one would refute
correct work, so nothing here consults a reference. The stated property is
decided directly.

One representation carries all of it. A subspace is held as a matrix whose
**columns** span it, and every form the grammar allows --- a span, a kernel, an
image, the solution set of a homogeneous system, a sum, an intersection ---
reduces to that. This is why kernel and image need no claim kinds of their own
(D15): `BASIS`, `DIMENSION`, `MEMBERSHIP` and `SUBSPACE_EQUALITY` accept a kernel
wherever they accept a span.

**Symbolic entries abstain, they do not compute.** This is the load-bearing rule
of the module. SymPy answers rank questions *generically*, silently assuming a
parameter avoids its degenerate values::

    Matrix([[k, 0], [0, 1]]).rank()   -> 2, but the rank is 1 when k = 0
    Matrix([[1, k], [k, 1]]).nullspace() -> [], but it is 1-dimensional at k = 1

Reporting the generic answer would be wrong exactly on the exercises that
*exist* to find the degenerate values --- the "discuss as k varies" problems,
4.2% of the GAL exercise statements. So a matrix carrying free symbols abstains
with the parameter named, and the discussion is left to instruments that can
represent a case split. Nothing here reports a rank it had to assume.
"""

from __future__ import annotations

from collections.abc import Sequence

from sympy import Matrix, zeros
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.numeric import decide_zero_matrix
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, render, verified

__all__ = [
    "ParametricError",
    "Subspace",
    "check_dimension",
    "check_independence",
    "check_is_basis",
    "check_membership",
    "check_spans",
    "check_subspace_equality",
    "columns_are_independent",
    "image_of",
    "intersection_of",
    "kernel_of",
    "refuse_parametric",
    "span_of",
    "sum_of",
]


class ParametricError(Exception):
    """A matrix carries free symbols, so rank questions have no single answer."""

    def __init__(self, symbols: Sequence[str]) -> None:
        self.symbols = tuple(symbols)
        super().__init__(
            f"the matrix depends on {sorted(self.symbols)}: rank, kernel and independence "
            "all change at the parameter's degenerate values, and SymPy answers them "
            "generically. Deciding this needs a case split the claim does not state"
        )


class UndecidableError(ParametricError):
    """SymPy could not decide a predicate the check needs, and neither may we.

    Raised where a helper computes a value rather than a verdict --- a conic
    classifier returns a `ConicType`, so it has no ABSTAINED to return --- and the
    underlying question came back undecided.

    A subclass of `ParametricError` on purpose: every check already catches that
    and maps it to ABSTAINED with `UNDECIDABLE`, which is exactly the right
    handling, so this needs no new catch site to be handled correctly. What it
    adds is a message that does not claim the matrix was parametric when it was
    not.
    """

    def __init__(self, question: str) -> None:
        Exception.__init__(
            self,
            f"SymPy could not decide {question}. Neither answer would be backed by "
            "anything, so the claim is not decided here",
        )
        self.symbols = ()


def refuse_parametric(*matrices: MatrixBase) -> None:
    """Raise if any matrix carries a free symbol. Shared, not re-derived.

    Every module that asks SymPy a rank question needs this same refusal, and a
    second copy would eventually disagree with this one about what counts as
    parametric --- at which point one of them would start reporting generic
    answers again.
    """
    found: set[str] = set()
    for matrix in matrices:
        found.update(str(s) for s in matrix.free_symbols)
    if found:
        raise ParametricError(sorted(found))


class Subspace:
    """A subspace of ``F^n``, held as a matrix whose columns span it.

    ``generators`` may be dependent and may be empty --- the zero subspace is a
    subspace, and a spanning set the student wrote down is not required to be a
    basis. Anything that needs a basis takes the column space at that point.
    """

    def __init__(self, generators: MatrixBase, ambient_dim: int) -> None:
        if ambient_dim < 1:
            raise ValueError(f"ambient dimension must be at least 1, got {ambient_dim}")
        if generators.rows != ambient_dim:
            raise ValueError(
                f"generators live in F^{generators.rows} but the ambient space is F^{ambient_dim}"
            )
        self.generators = generators
        self.ambient_dim = ambient_dim

    @property
    def dimension(self) -> int:
        """The rank of the generating set. Raises on parametric entries."""
        refuse_parametric(self.generators)
        if self.generators.cols == 0:
            return 0
        return int(self.generators.rank())

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"Subspace(dim<={self.generators.cols}, ambient={self.ambient_dim})"


# ---------------------------------------------------------------------------
# Constructors --- one per form the grammar allows
# ---------------------------------------------------------------------------


def span_of(vectors: Sequence[MatrixBase], ambient_dim: int) -> Subspace:
    """The span of column vectors."""
    if not vectors:
        return Subspace(zeros(ambient_dim, 0), ambient_dim)
    for vector in vectors:
        if vector.cols != 1:
            raise ValueError(f"span_of takes column vectors, got shape {vector.shape}")
    return Subspace(Matrix.hstack(*vectors), ambient_dim)


def kernel_of(matrix: MatrixBase) -> Subspace:
    """The kernel (null space) of ``matrix``, as a subspace of its domain."""
    refuse_parametric(matrix)
    basis = matrix.nullspace()
    ambient = matrix.cols
    if not basis:
        return Subspace(zeros(ambient, 0), ambient)
    return Subspace(Matrix.hstack(*basis), ambient)


def image_of(matrix: MatrixBase) -> Subspace:
    """The image (column space) of ``matrix``, as a subspace of its codomain."""
    refuse_parametric(matrix)
    basis = matrix.columnspace()
    ambient = matrix.rows
    if not basis:
        return Subspace(zeros(ambient, 0), ambient)
    return Subspace(Matrix.hstack(*basis), ambient)


def sum_of(first: Subspace, second: Subspace) -> Subspace:
    """``U + W``: generated by the union of the generating sets."""
    if first.ambient_dim != second.ambient_dim:
        raise ValueError("cannot add subspaces of different ambient spaces")
    if first.generators.cols == 0:
        return second
    if second.generators.cols == 0:
        return first
    return Subspace(Matrix.hstack(first.generators, second.generators), first.ambient_dim)


def intersection_of(first: Subspace, second: Subspace) -> Subspace:
    """``U ∩ W``.

    Computed as the set of ``U``-combinations that also lie in ``W``: solve
    ``[U | -W] z = 0`` and keep the ``U`` part of each solution. Doing it this
    way rather than by intersecting spanning sets is what makes it correct when
    the two generating sets share no vector but the subspaces do meet.
    """
    if first.ambient_dim != second.ambient_dim:
        raise ValueError("cannot intersect subspaces of different ambient spaces")
    refuse_parametric(first.generators, second.generators)
    if first.generators.cols == 0 or second.generators.cols == 0:
        return Subspace(zeros(first.ambient_dim, 0), first.ambient_dim)

    joined = Matrix.hstack(first.generators, -second.generators)
    combinations = joined.nullspace()
    if not combinations:
        return Subspace(zeros(first.ambient_dim, 0), first.ambient_dim)

    take = first.generators.cols
    vectors = [first.generators * combination[:take, 0] for combination in combinations]
    # Kept unless known to be zero: an undecided zero vector added to a spanning
    # set changes nothing it spans, whereas dropping a non-zero one would.
    nonzero = [v for v in vectors if v.is_zero_matrix is not True]
    if not nonzero:
        return Subspace(zeros(first.ambient_dim, 0), first.ambient_dim)
    return Subspace(Matrix.hstack(*nonzero), first.ambient_dim)


# ---------------------------------------------------------------------------
# Property checks --- no reference is ever consulted
# ---------------------------------------------------------------------------


def _parametric_abstention(exc: ParametricError) -> Verdict:
    return abstained(AbstentionReason.UNDECIDABLE, str(exc))


def _timeout_abstention(seconds: float, what: str) -> Verdict:
    return abstained(AbstentionReason.TIMEOUT, f"{what} exceeded the {seconds}s budget")


def columns_are_independent(matrix: MatrixBase) -> bool:
    """Rank equals the number of columns. Raises on parametric entries."""
    refuse_parametric(matrix)
    return bool(matrix.cols == 0 or int(matrix.rank()) == matrix.cols)


def check_independence(
    vectors: Sequence[MatrixBase], *, claimed_independent: bool, seconds: float
) -> Verdict:
    """Decide whether ``vectors`` are linearly independent.

    The empty set is independent by convention, and the check says so rather
    than treating it as a special case to reject.
    """
    try:
        with time_limit(seconds):
            # The empty set is independent by convention, and saying so beats
            # treating it as a case to reject.
            actual = True if not vectors else columns_are_independent(Matrix.hstack(*vectors))
    except ParametricError as exc:
        return _parametric_abstention(exc)
    except TimeLimitExceeded:
        return _timeout_abstention(seconds, "the independence check")
    except Exception as exc:
        return errored(f"the CAS failed deciding independence: {type(exc).__name__}: {exc}")

    if actual == claimed_independent:
        return verified(
            f"the {len(vectors)} vectors are {'independent' if actual else 'dependent'}, as claimed"
        )
    return refuted(
        f"the vectors are {'independent' if actual else 'dependent'}, "
        f"but the claim says {'independent' if claimed_independent else 'dependent'}"
    )


def check_spans(candidate: Sequence[MatrixBase], target: Subspace, *, seconds: float) -> Verdict:
    """Decide whether ``candidate`` spans ``target``.

    Spanning is mutual inclusion of column spaces, not a comparison of the two
    lists: a different set of vectors spanning the same subspace is a correct
    answer, and this is the check that has to know that.
    """
    try:
        with time_limit(seconds):
            spanned = span_of(list(candidate), target.ambient_dim)
            verdict = _same_column_space(spanned, target)
    except ParametricError as exc:
        return _parametric_abstention(exc)
    except TimeLimitExceeded:
        return _timeout_abstention(seconds, "the spanning check")
    except Exception as exc:
        return errored(f"the CAS failed deciding spanning: {type(exc).__name__}: {exc}")
    return verdict


def _same_column_space(first: Subspace, second: Subspace) -> Verdict:
    refuse_parametric(first.generators, second.generators)
    dim_first = first.dimension
    dim_second = second.dimension
    if first.generators.cols == 0 and second.generators.cols == 0:
        return verified("both subspaces are the zero subspace")
    joined = (
        Matrix.hstack(first.generators, second.generators)
        if first.generators.cols and second.generators.cols
        else (first.generators if first.generators.cols else second.generators)
    )
    dim_joined = int(joined.rank())
    if dim_first == dim_second == dim_joined:
        return verified(f"both subspaces have dimension {dim_first} and their sum does too")
    return refuted(
        f"the subspaces differ: dimensions {dim_first} and {dim_second}, "
        f"their sum has dimension {dim_joined}"
    )


def check_subspace_equality(first: Subspace, second: Subspace, *, seconds: float) -> Verdict:
    """``U = W``, decided by mutual inclusion rather than by comparing generators."""
    if first.ambient_dim != second.ambient_dim:
        return refuted(
            f"the subspaces live in different ambient spaces: F^{first.ambient_dim} "
            f"and F^{second.ambient_dim}"
        )
    try:
        with time_limit(seconds):
            return _same_column_space(first, second)
    except ParametricError as exc:
        return _parametric_abstention(exc)
    except TimeLimitExceeded:
        return _timeout_abstention(seconds, "the subspace equality check")
    except Exception as exc:
        return errored(f"the CAS failed deciding subspace equality: {type(exc).__name__}: {exc}")


def check_is_basis(candidate: Sequence[MatrixBase], target: Subspace, *, seconds: float) -> Verdict:
    """Decide whether ``candidate`` is a basis of ``target``.

    All three conditions are checked --- independent, spanning, and of the right
    cardinality --- because any two of them can hold while the claim is false
    (D15). Two independent vectors in a 3-dimensional space are independent and
    correctly counted against *their own* span, and still not a basis of the
    target.
    """
    try:
        with time_limit(seconds):
            spanned = span_of(list(candidate), target.ambient_dim)
            refuse_parametric(spanned.generators, target.generators)

            target_dim = target.dimension
            if len(candidate) != target_dim:
                return refuted(
                    f"a basis of a {target_dim}-dimensional subspace has {target_dim} "
                    f"vectors; the claim offers {len(candidate)}"
                )
            if not columns_are_independent(spanned.generators):
                return refuted(
                    f"the {len(candidate)} vectors are linearly dependent, so they are "
                    "not a basis of anything"
                )
            same = _same_column_space(spanned, target)
    except ParametricError as exc:
        return _parametric_abstention(exc)
    except TimeLimitExceeded:
        return _timeout_abstention(seconds, "the basis check")
    except Exception as exc:
        return errored(f"the CAS failed deciding the basis: {type(exc).__name__}: {exc}")

    if same.outcome is VerificationOutcome.VERIFIED:
        return verified(
            f"the {len(candidate)} vectors are independent and span the "
            f"{target_dim}-dimensional target"
        )
    return refuted(f"the vectors are independent but do not span the target: {same.detail}")


def check_membership(
    vector: MatrixBase, target: Subspace, *, claimed: bool, seconds: float
) -> Verdict:
    """Whether ``v in U`` holds, against what the step claimed (D61).

    `claimed` exists because a step may assert **non**-membership --- "(1,1,1)
    does not belong to W" is an ordinary exercise answer --- and without it that
    step had no formalisation at all: emitted as a membership claim it came back
    REFUTED, which is a false negative on a true statement. `POINT_INCIDENCE`,
    the same question about a line or a plane, has carried its `truth` since
    D15; this was the asymmetry, and the emission probe found it by watching a
    model add the operand the grammar lacked.
    """
    if vector.cols != 1:
        return errored(f"membership takes a column vector, got shape {vector.shape}")
    if vector.rows != target.ambient_dim:
        # A shape mismatch is a defect in the claim, not a false statement about
        # membership --- and with `claimed` false it would otherwise "confirm"
        # non-membership for the wrong reason.
        return errored(
            f"the vector lives in F^{vector.rows}, the subspace in F^{target.ambient_dim}"
        )
    try:
        with time_limit(seconds):
            refuse_parametric(vector, target.generators)
            if target.generators.cols == 0:
                # The zero subspace: membership *is* "is this vector zero", and
                # `bool(None)` turned an undecided entry into a refutation.
                decided = decide_zero_matrix(vector, seconds=seconds)
                if decided is None:
                    return abstained(
                        AbstentionReason.UNDECIDABLE,
                        "SymPy could not decide whether the vector is zero, so membership "
                        "of the zero subspace is undecided",
                    )
                inside = decided
            else:
                base_rank = int(target.generators.rank())
                extended = Matrix.hstack(target.generators, vector)
                inside = int(extended.rank()) == base_rank
    except ParametricError as exc:
        return _parametric_abstention(exc)
    except TimeLimitExceeded:
        return _timeout_abstention(seconds, "the membership check")
    except Exception as exc:
        return errored(f"the CAS failed deciding membership: {type(exc).__name__}: {exc}")

    where = "lies in" if inside else "does not lie in"
    if inside is claimed:
        return verified(f"{render(vector.T)} {where} the subspace, as claimed")
    return refuted(f"{render(vector.T)} {where} the subspace, against the claim")


def check_dimension(target: Subspace, *, claimed: int, seconds: float) -> Verdict:
    """The dimension of a subspace, in whichever form it was described."""
    if claimed < 0:
        return refuted(f"a dimension cannot be negative, the claim says {claimed}")
    try:
        with time_limit(seconds):
            actual = target.dimension
    except ParametricError as exc:
        return _parametric_abstention(exc)
    except TimeLimitExceeded:
        return _timeout_abstention(seconds, "the dimension computation")
    except Exception as exc:
        return errored(f"the CAS failed computing the dimension: {type(exc).__name__}: {exc}")

    if actual == claimed:
        return verified(f"the subspace has dimension {actual}, as claimed")
    return refuted(f"the subspace has dimension {actual}, the claim says {claimed}")
