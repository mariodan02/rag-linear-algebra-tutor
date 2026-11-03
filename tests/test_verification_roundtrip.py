"""Round-trip tests: compute the answer, then verify it.

The strongest statement this package makes is that it never refutes correct
work --- a basis chosen differently, a different particular solution, an
eigenvector scaled. Hand-written fixtures cover the cases someone imagined; these
generate an answer *and then hand it back to the checker*, over many inputs.

Both directions are checked, because each alone is easy to pass:

* a correct answer must never be REFUTED --- a checker that abstained on
  everything would satisfy this and be useless;
* a perturbed answer must never be VERIFIED --- a checker that refuted
  everything would satisfy this and refute every student.

**A caveat worth stating.** Where the answer is produced by the same primitive
the check consults, the round trip is partly self-confirming: if `rank` were
wrong, `check_dimension` and the expected value would be wrong together. It is
strongest for the checks whose deciding logic differs from the computing
logic --- a basis is *computed* by null-space extraction and *checked* by
independence plus spanning plus cardinality, and a solution set is computed by
elimination and checked by substitution.

Seeded, for the reason given in ``test_verification_invariants``.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest
from sympy import Dummy, Matrix, eye

from linalg_rag.types import VerificationOutcome
from linalg_rag.verification.eigen import check_eigenvalues, check_eigenvectors
from linalg_rag.verification.orthogonality import (
    check_orthogonal_complement,
    check_projection,
    orthogonal_complement,
    standard_form,
)
from linalg_rag.verification.subspaces import (
    check_dimension,
    check_is_basis,
    check_membership,
    image_of,
    kernel_of,
    span_of,
)
from linalg_rag.verification.symbols import AlgebraicField
from linalg_rag.verification.systems import (
    check_nullity,
    check_rank,
    check_solution_set,
    is_consistent,
)

SEED = 20260807
SECONDS = 20.0
VERIFIED = VerificationOutcome.VERIFIED


@pytest.fixture
def rnd() -> random.Random:
    return random.Random(SEED)


def matrix_of(rnd: random.Random, rows: int, cols: int) -> Matrix:
    return Matrix(rows, cols, lambda i, j: rnd.randint(-3, 3))


def columns_of(matrix: Matrix) -> list[Matrix]:
    return [matrix[:, j] for j in range(matrix.cols)]


def particular_solution(matrix: Matrix, rhs: Matrix) -> Matrix:
    solution = matrix.gauss_jordan_solve(rhs)[0]
    free = solution.free_symbols - matrix.free_symbols - rhs.free_symbols
    return Matrix(solution.subs(dict.fromkeys(free, 0)))


class TestCorrectAnswersAreNeverRefuted:
    def test_a_computed_kernel_basis_verifies(self, rnd: random.Random) -> None:
        for _ in range(25):
            n = rnd.choice([3, 4])
            matrix = matrix_of(rnd, rnd.randint(1, 3), n)
            kernel = kernel_of(matrix)
            basis = columns_of(kernel.generators)
            assert check_is_basis(basis, kernel, seconds=SECONDS).outcome is VERIFIED
            assert (
                check_dimension(kernel, claimed=kernel.dimension, seconds=SECONDS).outcome
                is VERIFIED
            )
            assert (
                check_rank(matrix, claimed=image_of(matrix).dimension, seconds=SECONDS).outcome
                is VERIFIED
            )
            assert (
                check_nullity(matrix, claimed=kernel.dimension, seconds=SECONDS).outcome is VERIFIED
            )

    def test_a_combination_of_the_generators_is_a_member(self, rnd: random.Random) -> None:
        checked = 0
        for _ in range(25):
            n = 3
            target = span_of([matrix_of(rnd, n, 1) for _ in range(2)], n)
            if target.generators.cols == 0:
                continue
            combination = target.generators * matrix_of(rnd, target.generators.cols, 1)
            assert (
                check_membership(combination, target, claimed=True, seconds=SECONDS).outcome
                is VERIFIED
            )
            checked += 1
        assert checked > 10

    def test_a_solved_system_verifies_against_itself(self, rnd: random.Random) -> None:
        """Computed by elimination, checked by substitution: genuinely different logic."""
        checked = 0
        for _ in range(30):
            rows, cols = rnd.randint(1, 3), rnd.randint(1, 3)
            matrix, rhs = matrix_of(rnd, rows, cols), matrix_of(rnd, rows, 1)
            if not is_consistent(matrix, rhs):
                continue
            kernel = kernel_of(matrix)
            assert (
                check_solution_set(
                    matrix,
                    rhs,
                    claimed_consistent=True,
                    particular=particular_solution(matrix, rhs),
                    homogeneous=columns_of(kernel.generators),
                    homogeneous_is_basis=True,
                    seconds=SECONDS,
                ).outcome
                is VERIFIED
            )
            checked += 1
        assert checked > 8

    def test_computed_eigenvalues_and_eigenvectors_verify(self, rnd: random.Random) -> None:
        for _ in range(20):
            n = rnd.choice([2, 3])
            matrix = matrix_of(rnd, n, n)
            roots = Counter(matrix.charpoly(Dummy("l")).all_roots())
            assert (
                check_eigenvalues(
                    matrix,
                    claimed=list(roots.items()),
                    field=AlgebraicField.CC,
                    seconds=SECONDS,
                ).outcome
                is VERIFIED
            )
            value = next(iter(roots))
            vectors = (matrix - value * eye(n)).nullspace()
            if vectors:
                assert (
                    check_eigenvectors(matrix, value, [vectors[0]], seconds=SECONDS).outcome
                    is VERIFIED
                )

    def test_a_computed_projection_and_complement_verify(self, rnd: random.Random) -> None:
        form = standard_form(3)
        checked = 0
        for _ in range(25):
            target = span_of([matrix_of(rnd, 3, 1) for _ in range(rnd.randint(1, 2))], 3)
            if target.dimension == 0:
                continue
            basis = image_of(target.generators).generators
            middle = basis.T * form.gram * basis
            if middle.det() == 0:
                continue
            vector = matrix_of(rnd, 3, 1)
            projected = Matrix(basis * middle.inv() * basis.T * form.gram * vector)
            assert (
                check_projection(
                    vector, target, form, claimed=projected, tolerance=None, seconds=SECONDS
                ).outcome
                is VERIFIED
            )
            assert (
                check_orthogonal_complement(
                    target, orthogonal_complement(target, form), form, seconds=SECONDS
                ).outcome
                is VERIFIED
            )
            checked += 1
        assert checked > 8


class TestPerturbedAnswersAreNeverVerified:
    """The other direction. A checker that refuted everything would pass the
    tests above and be worthless, so each of these takes a correct answer and
    breaks it in one specific way."""

    def test_an_off_by_one_dimension_or_rank_is_not_verified(self, rnd: random.Random) -> None:
        for _ in range(25):
            n = 3
            matrix = matrix_of(rnd, rnd.randint(1, 2), n)
            kernel = kernel_of(matrix)
            assert (
                check_dimension(kernel, claimed=kernel.dimension + 1, seconds=SECONDS).outcome
                is not VERIFIED
            )
            assert (
                check_rank(matrix, claimed=image_of(matrix).dimension + 1, seconds=SECONDS).outcome
                is not VERIFIED
            )

    def test_a_basis_with_a_dependent_vector_added_is_not_verified(
        self, rnd: random.Random
    ) -> None:
        checked = 0
        for _ in range(25):
            n = rnd.choice([3, 4])
            matrix = matrix_of(rnd, rnd.randint(1, 3), n)
            kernel = kernel_of(matrix)
            basis = columns_of(kernel.generators)
            if not basis:
                continue
            # A scaled copy: dependent, and one vector too many.
            assert (
                check_is_basis([*basis, basis[0] * 2], kernel, seconds=SECONDS).outcome
                is not VERIFIED
            )
            checked += 1
        assert checked > 8

    def test_a_basis_missing_a_vector_is_not_verified(self, rnd: random.Random) -> None:
        checked = 0
        for _ in range(25):
            n = rnd.choice([3, 4])
            matrix = matrix_of(rnd, rnd.randint(1, 2), n)
            kernel = kernel_of(matrix)
            basis = columns_of(kernel.generators)
            if len(basis) < 2:
                continue
            assert check_is_basis(basis[:-1], kernel, seconds=SECONDS).outcome is not VERIFIED
            checked += 1
        assert checked > 5

    def test_a_perturbed_particular_solution_is_not_verified(self, rnd: random.Random) -> None:
        checked = 0
        for _ in range(30):
            rows, cols = rnd.randint(1, 3), rnd.randint(1, 3)
            matrix, rhs = matrix_of(rnd, rows, cols), matrix_of(rnd, rows, 1)
            if not is_consistent(matrix, rhs):
                continue
            kernel = kernel_of(matrix)
            broken = particular_solution(matrix, rhs) + Matrix.ones(cols, 1)
            if (matrix * broken - rhs).is_zero_matrix:
                continue  # the perturbation landed on another solution
            assert (
                check_solution_set(
                    matrix,
                    rhs,
                    claimed_consistent=True,
                    particular=broken,
                    homogeneous=columns_of(kernel.generators),
                    homogeneous_is_basis=True,
                    seconds=SECONDS,
                ).outcome
                is not VERIFIED
            )
            checked += 1
        assert checked > 5

    def test_a_shifted_eigenvalue_is_not_verified(self, rnd: random.Random) -> None:
        for _ in range(20):
            n = rnd.choice([2, 3])
            matrix = matrix_of(rnd, n, n)
            roots = Counter(matrix.charpoly(Dummy("l")).all_roots())
            claimed = [(value + 1, multiplicity) for value, multiplicity in roots.items()]
            assert (
                check_eigenvalues(
                    matrix, claimed=claimed, field=AlgebraicField.CC, seconds=SECONDS
                ).outcome
                is not VERIFIED
            )

    def test_a_shifted_projection_is_not_verified(self, rnd: random.Random) -> None:
        form = standard_form(3)
        checked = 0
        for _ in range(25):
            target = span_of([matrix_of(rnd, 3, 1) for _ in range(rnd.randint(1, 2))], 3)
            if target.dimension == 0:
                continue
            basis = image_of(target.generators).generators
            middle = basis.T * form.gram * basis
            if middle.det() == 0:
                continue
            vector = matrix_of(rnd, 3, 1)
            projected = Matrix(basis * middle.inv() * basis.T * form.gram * vector)
            assert (
                check_projection(
                    vector,
                    target,
                    form,
                    claimed=projected + Matrix.ones(3, 1),
                    tolerance=None,
                    seconds=SECONDS,
                ).outcome
                is not VERIFIED
            )
            checked += 1
        assert checked > 8
