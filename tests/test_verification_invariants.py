"""Mathematical invariants, checked over generated matrices.

The other test files use fixtures chosen by hand, which only catch the mistakes
someone thought to look for. These check identities that must hold for *every*
input, so a wrong implementation fails on a case nobody imagined --- Grassmann's
formula, rank-nullity, idempotence of a projection.

**Seeded, so a failure is reproducible.** The generator uses a fixed seed for
the same reason every experiment in this repository records one: a test that
fails on a matrix nobody can regenerate is a report, not a bug. The seed is a
constant rather than a parameter --- a random seed per run would turn a green
suite into weak evidence, since the case that fails would appear once and vanish.

Entries stay small and integral on purpose. These invariants are about the
linear algebra, not about how SymPy simplifies surds, and large entries would
trade coverage for runtime.
"""

from __future__ import annotations

import random

import pytest
from sympy import Matrix

from linalg_rag.types import VerificationOutcome
from linalg_rag.verification.geometry import from_cartesian, from_parametric, relative_position
from linalg_rag.verification.orthogonality import standard_form
from linalg_rag.verification.subspaces import (
    Subspace,
    check_subspace_equality,
    image_of,
    intersection_of,
    kernel_of,
    span_of,
    sum_of,
)
from linalg_rag.verification.systems import is_consistent

SEED = 20260807
SECONDS = 20.0


@pytest.fixture
def rnd() -> random.Random:
    return random.Random(SEED)


def matrix_of(rnd: random.Random, rows: int, cols: int) -> Matrix:
    return Matrix(rows, cols, lambda i, j: rnd.randint(-3, 3))


def vectors_of(rnd: random.Random, n: int, count: int) -> list[Matrix]:
    return [matrix_of(rnd, n, 1) for _ in range(count)]


def subspace_of(rnd: random.Random, n: int, count: int) -> Subspace:
    return span_of(vectors_of(rnd, n, count), n)


class TestDimensionIdentities:
    def test_grassmann_formula(self, rnd: random.Random) -> None:
        """dim(U + W) = dim U + dim W - dim(U ∩ W).

        This is the invariant that would catch an intersection computed by
        intersecting the *generating sets* rather than by solving, which is the
        natural wrong implementation.
        """
        for _ in range(40):
            n = rnd.choice([3, 4])
            first = subspace_of(rnd, n, rnd.randint(0, 3))
            second = subspace_of(rnd, n, rnd.randint(0, 3))
            assert sum_of(first, second).dimension == (
                first.dimension + second.dimension - intersection_of(first, second).dimension
            )

    def test_rank_nullity(self, rnd: random.Random) -> None:
        """rank(A) + nullity(A) = number of columns."""
        for _ in range(40):
            rows, cols = rnd.randint(1, 4), rnd.randint(1, 4)
            matrix = matrix_of(rnd, rows, cols)
            assert image_of(matrix).dimension + kernel_of(matrix).dimension == cols

    def test_intersection_is_contained_and_sum_contains(self, rnd: random.Random) -> None:
        for _ in range(30):
            n = 3
            first = subspace_of(rnd, n, rnd.randint(1, 2))
            second = subspace_of(rnd, n, rnd.randint(1, 2))
            meet = intersection_of(first, second)
            joined = sum_of(first, second)
            assert meet.dimension <= min(first.dimension, second.dimension)
            assert joined.dimension >= max(first.dimension, second.dimension)


class TestRelationProperties:
    def test_subspace_equality_is_reflexive(self, rnd: random.Random) -> None:
        for _ in range(25):
            n = rnd.choice([3, 4])
            target = subspace_of(rnd, n, rnd.randint(0, 3))
            assert (
                check_subspace_equality(target, target, seconds=SECONDS).outcome
                is VerificationOutcome.VERIFIED
            )

    def test_subspace_equality_is_symmetric(self, rnd: random.Random) -> None:
        for _ in range(25):
            n = rnd.choice([3, 4])
            first = subspace_of(rnd, n, rnd.randint(0, 3))
            second = subspace_of(rnd, n, rnd.randint(0, 3))
            assert (
                check_subspace_equality(first, second, seconds=SECONDS).outcome
                is check_subspace_equality(second, first, seconds=SECONDS).outcome
            )

    def test_relative_position_is_symmetric(self, rnd: random.Random) -> None:
        """ "a is skew to b" must not depend on which one is written first."""
        for _ in range(40):
            n = 3
            first = from_parametric(matrix_of(rnd, n, 1), vectors_of(rnd, n, rnd.randint(0, 2)), n)
            second = from_parametric(matrix_of(rnd, n, 1), vectors_of(rnd, n, rnd.randint(0, 2)), n)
            assert relative_position(first, second, seconds=SECONDS) is relative_position(
                second, first, seconds=SECONDS
            )


class TestProjection:
    def test_a_projection_is_idempotent_and_leaves_an_orthogonal_residual(
        self, rnd: random.Random
    ) -> None:
        """P(P(v)) = P(v), and v - P(v) is orthogonal to the whole target."""
        form = standard_form(3)
        checked = 0
        for _ in range(40):
            target = subspace_of(rnd, 3, rnd.randint(1, 2))
            if target.dimension == 0:
                continue
            basis = image_of(target.generators).generators
            middle = basis.T * form.gram * basis
            if middle.det() == 0:
                continue
            operator = basis * middle.inv() * basis.T * form.gram
            vector = matrix_of(rnd, 3, 1)
            projected = operator * vector
            assert (operator * projected - projected).is_zero_matrix
            assert (basis.T * form.gram * (vector - projected)).is_zero_matrix
            checked += 1
        assert checked > 10, "the generator produced too few usable cases to mean anything"


class TestSystems:
    def test_a_solvable_system_yields_a_point_that_solves_it(self, rnd: random.Random) -> None:
        """The base point from_cartesian picks must satisfy the system.

        This is where a free parameter leaking out of the solver would show up:
        the point would carry a tau symbol and fail to substitute back.
        """
        checked = 0
        for _ in range(40):
            rows, cols = rnd.randint(1, 3), rnd.randint(1, 3)
            matrix, rhs = matrix_of(rnd, rows, cols), matrix_of(rnd, rows, 1)
            if not is_consistent(matrix, rhs):
                continue
            affine = from_cartesian(matrix, rhs)
            assert affine is not None
            assert affine.base.free_symbols == set()
            assert (matrix * affine.base - rhs).is_zero_matrix
            checked += 1
        assert checked > 10, "the generator produced too few solvable systems"


class TestBudgetsAreReachable:
    """A bound nobody can trip is not a bound.

    ABSTAINED/TIMEOUT has to be producible, or the abstention breakdown would
    quietly never contain it and the limit would look like a guarantee.
    """

    def test_a_tiny_budget_abstains_rather_than_crashing(self) -> None:
        from linalg_rag.types import AbstentionReason
        from linalg_rag.verification.subspaces import check_dimension

        wide = Matrix(9, 9, lambda i, j: (i * 7 + j * 3) % 11)
        verdict = check_dimension(
            span_of([wide[:, j] for j in range(9)], 9), claimed=9, seconds=0.001
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.TIMEOUT
