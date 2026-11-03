"""Claims in, verdicts out, over generated matrices: a true claim verifies, a false one refutes.

`test_verification_dispatch.py` wires each kind to its check on a hand-picked
case, and `test_verification_invariants.py` checks identities between the
checks. Neither asks the question a refuted claim in the thesis rests on: **on
an input nobody chose, does the verifier say VERIFIED for the right value and
REFUTED for a wrong one?** Every case here builds the true value with arithmetic
of its own --- Leibniz's formula, elimination over `Fraction` --- rather than
with SymPy, so a defect the verifier shares with SymPy's routine for the same
question is not also in the expected answer.

Seeded per case, so a failure names a matrix anyone can regenerate (see the
invariants file for why the seed is a constant). Entries stay small and
integral: the subject is the dispatch and the check, not SymPy's simplifier.
"""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import pytest

from linalg_rag.types import ClaimKind, VerificationOutcome
from linalg_rag.verification.dispatch import Budgets, verify_claim
from linalg_rag.verification.schema import (
    ClaimEnvelope,
    EigenvalueSpec,
    SolutionSpec,
    SubspaceForm,
    SubspaceSpec,
)
from linalg_rag.verification.symbols import AlgebraicField, SymbolDeclaration, SymbolType

SEED = 20261004
CASES = 30
BUDGETS = Budgets(tolerance=None, seconds=20.0, max_entries=1000)
VERIFIED = VerificationOutcome.VERIFIED
REFUTED = VerificationOutcome.REFUTED

Grid = list[list[int]]


def rnd(case: int) -> random.Random:
    return random.Random(SEED * 1000 + case)


def grid(r: random.Random, rows: int, cols: int, span: int = 3) -> Grid:
    return [[r.randint(-span, span) for _ in range(cols)] for _ in range(rows)]


def text(m: Grid) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(str(x) for x in row) for row in m)


def ftext(m: list[list[Fraction]]) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(str(x) for x in row) for row in m)


def leibniz(m: Grid) -> int:
    """The determinant from its definition, independent of any elimination."""
    n = len(m)
    total = 0
    for perm in itertools.permutations(range(n)):
        inversions = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
        term = -1 if inversions % 2 else 1
        for i in range(n):
            term *= m[i][perm[i]]
        total += term
    return total


def rref(m: Grid) -> tuple[list[list[Fraction]], list[int]]:
    """Reduced row echelon form over the rationals, and the pivot columns."""
    a = [[Fraction(x) for x in row] for row in m]
    rows, cols = len(a), len(a[0])
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        pivot = next((i for i in range(r, rows) if a[i][c] != 0), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        a[r] = [x / a[r][c] for x in a[r]]
        for i in range(rows):
            if i != r and a[i][c] != 0:
                a[i] = [x - a[i][c] * y for x, y in zip(a[i], a[r], strict=True)]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return a, pivots


def rank(m: Grid) -> int:
    return len(rref(m)[1])


def inverse(m: Grid) -> list[list[Fraction]] | None:
    n = len(m)
    augmented = [row + [int(i == j) for j in range(n)] for i, row in enumerate(m)]
    reduced, pivots = rref(augmented)
    if pivots[:n] != list(range(n)):
        return None
    return [row[n:] for row in reduced]


def kernel_basis(m: Grid) -> list[list[Fraction]]:
    reduced, pivots = rref(m)
    cols = len(m[0])
    basis = []
    for free in (c for c in range(cols) if c not in pivots):
        v = [Fraction(0)] * cols
        v[free] = Fraction(1)
        for row, p in enumerate(pivots):
            v[p] = -reduced[row][free]
        basis.append(v)
    return basis


def times(m: Grid, v: list[int]) -> list[int]:
    return [sum(a * b for a, b in zip(row, v, strict=True)) for row in m]


def transpose(m: Grid) -> Grid:
    return [list(col) for col in zip(*m, strict=True)]


def outcome(
    kind: ClaimKind, field: AlgebraicField = AlgebraicField.QQ, **operands: object
) -> object:
    envelope = ClaimEnvelope(kind=kind, field=field, **operands)  # type: ignore[arg-type]
    return verify_claim(envelope, BUDGETS).outcome


cases = pytest.mark.parametrize("case", range(CASES))


@cases
def test_determinant(case: int) -> None:
    r = rnd(case)
    m = grid(r, n := r.randint(1, 4), n)
    det = leibniz(m)
    assert outcome(ClaimKind.DETERMINANT_VALUE, matrix=text(m), scalar=str(det)) is VERIFIED
    wrong = det + r.choice([-3, -2, -1, 1, 2, 3])
    assert outcome(ClaimKind.DETERMINANT_VALUE, matrix=text(m), scalar=str(wrong)) is REFUTED


@cases
def test_trace(case: int) -> None:
    r = rnd(case)
    m = grid(r, n := r.randint(1, 4), n)
    trace = sum(m[i][i] for i in range(n))
    assert outcome(ClaimKind.TRACE_VALUE, matrix=text(m), scalar=str(trace)) is VERIFIED
    assert outcome(ClaimKind.TRACE_VALUE, matrix=text(m), scalar=str(trace + 1)) is REFUTED


@cases
def test_rank_and_nullity_on_any_shape(case: int) -> None:
    r = rnd(case)
    rows, cols = r.randint(1, 4), r.randint(1, 4)
    # Low-rank products half the time, or nearly every matrix has full rank.
    if case % 2:
        inner = r.randint(1, min(rows, cols))
        a, b = grid(r, rows, inner, 2), grid(r, inner, cols, 2)
        m = [
            [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)] for i in range(rows)
        ]
    else:
        m = grid(r, rows, cols)
    true_rank = rank(m)
    for claimed in range(min(rows, cols) + 1):
        expected = VERIFIED if claimed == true_rank else REFUTED
        assert outcome(ClaimKind.RANK, matrix=text(m), integer=claimed) is expected
        nullity = cols - claimed
        assert outcome(ClaimKind.NULLITY, matrix=text(m), integer=nullity) is expected


@cases
def test_invertibility_and_inverse(case: int) -> None:
    r = rnd(case)
    n = r.randint(1, 4)
    # Entries in {-1, 0, 1} a third of the time, so that singular matrices are common.
    m = grid(r, n, n, 2 if case % 3 else 1)
    inv = inverse(m)
    invertible = leibniz(m) != 0
    assert (inv is not None) is invertible  # the two independent computations agree
    assert outcome(ClaimKind.INVERTIBILITY, matrix=text(m), truth=invertible) is VERIFIED
    assert outcome(ClaimKind.INVERTIBILITY, matrix=text(m), truth=not invertible) is REFUTED
    if inv is not None:
        assert (
            outcome(ClaimKind.MATRIX_INVERSE, matrix=text(m), second_matrix=ftext(inv)) is VERIFIED
        )
        i, j = r.randrange(n), r.randrange(n)
        inv[i][j] += 1
        assert (
            outcome(ClaimKind.MATRIX_INVERSE, matrix=text(m), second_matrix=ftext(inv)) is REFUTED
        )
    else:
        anything = grid(r, n, n)
        assert (
            outcome(ClaimKind.MATRIX_INVERSE, matrix=text(m), second_matrix=text(anything))
            is not VERIFIED
        )


def triangular(r: random.Random, n: int) -> Grid:
    m = grid(r, n, n)
    for i in range(n):
        for j in range(i):
            m[i][j] = 0
    return m


@cases
def test_eigenvalues_of_a_triangular_matrix(case: int) -> None:
    """The diagonal is the answer, so the expected multiset needs no solver at all."""
    r = rnd(case)
    n = r.randint(1, 4)
    m = triangular(r, n)
    if case % 2:  # conjugating by a permutation hides the triangle without moving the spectrum
        perm = list(range(n))
        r.shuffle(perm)
        m = [[m[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    diagonal = [m[i][i] for i in range(n)]
    counts: dict[int, int] = {}
    for value in diagonal:
        counts[value] = counts.get(value, 0) + 1
    pairs = list(counts.items())
    r.shuffle(pairs)
    spec = tuple(EigenvalueSpec(value=str(v), multiplicity=k) for v, k in pairs)
    assert (
        outcome(ClaimKind.EIGENVALUES, AlgebraicField.CC, matrix=text(m), eigenvalues=spec)
        is VERIFIED
    )

    # One eigenvalue moved off the spectrum: the multiset is wrong.
    value, multiplicity = pairs[0]
    moved = value + 10
    wrong = ((moved, multiplicity), *pairs[1:])
    spec = tuple(EigenvalueSpec(value=str(v), multiplicity=k) for v, k in wrong)
    assert (
        outcome(ClaimKind.EIGENVALUES, AlgebraicField.CC, matrix=text(m), eigenvalues=spec)
        is REFUTED
    )

    # The polynomial, in either sign convention, and one that is off by a constant.
    t = (SymbolDeclaration(name="t", type=SymbolType.SCALAR),)
    poly = "*".join(f"(t - ({d}))" for d in diagonal)
    for written in (poly, f"(-1)**{n}*{poly}"):
        assert (
            outcome(ClaimKind.CHARACTERISTIC_POLYNOMIAL, symbols=t, matrix=text(m), scalar=written)
            is VERIFIED
        )
    assert (
        outcome(
            ClaimKind.CHARACTERISTIC_POLYNOMIAL, symbols=t, matrix=text(m), scalar=f"{poly} + 1"
        )
        is REFUTED
    )


def span(n: int, vectors: Grid) -> SubspaceSpec:
    return SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=n, vectors=text(vectors))


@cases
def test_independence_dimension_and_membership(case: int) -> None:
    r = rnd(case)
    n, count = r.randint(1, 4), r.randint(1, 4)
    vectors = grid(r, count, n, 1 if case % 2 else 2)
    true_rank = rank(transpose(vectors))
    independent = true_rank == count
    assert (
        outcome(ClaimKind.LINEAR_INDEPENDENCE, vectors=text(vectors), truth=independent) is VERIFIED
    )
    assert (
        outcome(ClaimKind.LINEAR_INDEPENDENCE, vectors=text(vectors), truth=not independent)
        is REFUTED
    )

    assert outcome(ClaimKind.DIMENSION, subspace=span(n, vectors), integer=true_rank) is VERIFIED
    assert outcome(ClaimKind.DIMENSION, subspace=span(n, vectors), integer=true_rank + 1) is REFUTED

    # A combination of the spanning vectors belongs; a random vector belongs exactly
    # when adding it does not raise the rank.
    weights = [r.randint(-2, 2) for _ in range(count)]
    inside = [sum(w * v[i] for w, v in zip(weights, vectors, strict=True)) for i in range(n)]
    probe = [r.randint(-3, 3) for _ in range(n)]
    belongs = rank(transpose([*vectors, probe])) == true_rank
    for vector, truth in ((inside, True), (probe, belongs)):
        sub = span(n, vectors)
        assert (
            outcome(ClaimKind.MEMBERSHIP, vector=text([vector])[0], subspace=sub, truth=truth)
            is VERIFIED
        )
        assert (
            outcome(ClaimKind.MEMBERSHIP, vector=text([vector])[0], subspace=sub, truth=not truth)
            is REFUTED
        )


@cases
def test_row_equivalence(case: int) -> None:
    r = rnd(case)
    rows, cols = r.randint(1, 4), r.randint(1, 4)
    m = grid(r, rows, cols)
    reduced, _ = rref(m)
    # The same matrix twice is refused at construction (D60): it could not fail.
    if ftext(reduced) != text(m):
        assert (
            outcome(ClaimKind.ROW_EQUIVALENCE, matrix=text(m), second_matrix=ftext(reduced))
            is VERIFIED
        )
    other = grid(r, rows, cols)
    if other != m:
        expected = VERIFIED if rref(other)[0] == reduced else REFUTED
        assert (
            outcome(ClaimKind.ROW_EQUIVALENCE, matrix=text(m), second_matrix=text(other))
            is expected
        )


@cases
def test_solution_set(case: int) -> None:
    r = rnd(case)
    rows, cols = r.randint(1, 4), r.randint(1, 4)
    m = grid(r, rows, cols, 2)
    x0 = [r.randint(-2, 2) for _ in range(cols)]
    b = times(m, x0)
    basis = kernel_basis(m)
    true_set = SolutionSpec(
        is_consistent=True,
        particular=tuple(str(x) for x in x0),
        homogeneous=ftext(basis),
        homogeneous_is_basis=True,
    )
    rhs = tuple(str(x) for x in b)
    assert (
        outcome(ClaimKind.SOLUTION_SET, matrix=text(m), vector=rhs, solution=true_set) is VERIFIED
    )

    # A particular solution moved along a direction the matrix does not kill.
    for j in range(cols):
        step = [int(i == j) for i in range(cols)]
        if any(times(m, step)):
            moved = [x + s for x, s in zip(x0, step, strict=True)]
            wrong = true_set.model_copy(update={"particular": tuple(str(x) for x in moved)})
            assert (
                outcome(ClaimKind.SOLUTION_SET, matrix=text(m), vector=rhs, solution=wrong)
                is REFUTED
            )
            break

    # Saying it has no solution, when x0 is one.
    none = SolutionSpec(is_consistent=False)
    assert outcome(ClaimKind.SOLUTION_SET, matrix=text(m), vector=rhs, solution=none) is REFUTED


def unimodular(r: random.Random, n: int) -> Grid:
    """An integer matrix with an integer inverse: the identity after random row additions."""
    p = [[int(i == j) for j in range(n)] for i in range(n)]
    for _ in range(2 * n):
        i, j = r.sample(range(n), 2) if n > 1 else (0, 0)
        if i != j:
            factor = r.choice([-2, -1, 1, 2])
            p[i] = [a + factor * b for a, b in zip(p[i], p[j], strict=True)]
    return p


def product(a: Grid, b: Grid) -> Grid:
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


@cases
def test_eigenvectors(case: int) -> None:
    r = rnd(case)
    n = r.randint(1, 4)
    m = triangular(r, n)
    i = r.randrange(n)
    eigenvalue = m[i][i]
    shifted = [[m[a][b] - (eigenvalue if a == b else 0) for b in range(n)] for a in range(n)]
    basis = kernel_basis(shifted)
    assert basis  # an eigenvalue always has an eigenvector
    assert (
        outcome(
            ClaimKind.EIGENVECTORS, matrix=text(m), scalar=str(eigenvalue), vectors=ftext(basis)
        )
        is VERIFIED
    )
    for j in range(n):
        e = [int(k == j) for k in range(n)]
        if any(times(shifted, e)):
            assert (
                outcome(
                    ClaimKind.EIGENVECTORS,
                    matrix=text(m),
                    scalar=str(eigenvalue),
                    vectors=text([e]),
                )
                is REFUTED
            )
            break
    zero = [0] * n
    assert (
        outcome(
            ClaimKind.EIGENVECTORS, matrix=text(m), scalar=str(eigenvalue), vectors=text([zero])
        )
        is not VERIFIED
    )


@cases
def test_diagonalisability(case: int) -> None:
    """P D P^-1 is diagonalisable; P J P^-1 with a Jordan block is not, whatever P hides."""
    r = rnd(case)
    n = r.randint(2, 4)
    p = unimodular(r, n)
    p_inverse = [[int(x) for x in row] for row in inverse(p) or []]
    diagonal = [[r.randint(-3, 3) if i == j else 0 for j in range(n)] for i in range(n)]
    jordan = [row[:] for row in diagonal]
    jordan[1][1] = jordan[0][0]
    jordan[0][1] = 1
    for core, truth in ((diagonal, True), (jordan, False)):
        m = product(product(p, core), p_inverse)
        assert outcome(ClaimKind.DIAGONALISABILITY, matrix=text(m), truth=truth) is VERIFIED
        assert outcome(ClaimKind.DIAGONALISABILITY, matrix=text(m), truth=not truth) is REFUTED


@cases
def test_basis_and_spanning_set_of_a_span(case: int) -> None:
    r = rnd(case)
    n, count = r.randint(1, 4), r.randint(1, 4)
    vectors = grid(r, count, n, 1 if case % 2 else 2)
    _, pivots = rref(transpose(vectors))
    if not pivots:
        return  # the zero space: no basis to state
    sub = span(n, vectors)
    chosen = [vectors[i] for i in pivots]
    assert outcome(ClaimKind.BASIS, vectors=text(chosen), subspace=sub) is VERIFIED
    assert outcome(ClaimKind.SPANS, vectors=text(vectors), subspace=sub) is VERIFIED
    if len(pivots) < count:  # the whole dependent set spans but is not a basis
        assert outcome(ClaimKind.BASIS, vectors=text(vectors), subspace=sub) is REFUTED
    if len(chosen) > 1:  # one vector short of a basis neither spans nor is one
        assert outcome(ClaimKind.SPANS, vectors=text(chosen[:-1]), subspace=sub) is REFUTED
        assert outcome(ClaimKind.BASIS, vectors=text(chosen[:-1]), subspace=sub) is REFUTED


@cases
def test_scalar_equality_either_way(case: int) -> None:
    r = rnd(case)
    a, b = r.randint(-5, 5), r.randint(-5, 5)
    left, right = f"{a}*2/2", str(b)
    assert outcome(ClaimKind.EQUALITY, scalar=left, second_scalar=right, truth=a == b) is VERIFIED
    assert outcome(ClaimKind.EQUALITY, scalar=left, second_scalar=right, truth=a != b) is REFUTED
