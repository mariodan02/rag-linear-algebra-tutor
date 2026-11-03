"""Linear systems. All fixtures synthetic.

A solution set has three parts and each can be right while another is wrong, so
most of these fix which part governs. As with bases, several exist to pin that a
*different* correct answer verifies: any particular solution will do, and any
spanning set of the kernel describes the same solutions.
"""

from __future__ import annotations

from sympy import Matrix, Symbol

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.systems import (
    check_consistency,
    check_nullity,
    check_rank,
    check_solution_set,
)

SECONDS = 10.0


def col(*entries: int) -> Matrix:
    return Matrix([[e] for e in entries])


# x + y = 2 with a free direction: solutions are (2,0) + t(1,-1).
UNDERDETERMINED = Matrix([[1, 1]])
UNDERDETERMINED_RHS = col(2)

# An inconsistent pair: x + y = 1 and x + y = 2.
INCONSISTENT = Matrix([[1, 1], [1, 1]])
INCONSISTENT_RHS = col(1, 2)

# A unique solution: x = 1, y = 2.
UNIQUE = Matrix([[1, 0], [0, 1]])
UNIQUE_RHS = col(1, 2)


class TestConsistency:
    def test_a_solvable_system_verifies(self) -> None:
        verdict = check_consistency(UNIQUE, UNIQUE_RHS, claimed_consistent=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_an_unsolvable_system_correctly_identified_verifies(self) -> None:
        verdict = check_consistency(
            INCONSISTENT, INCONSISTENT_RHS, claimed_consistent=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_claiming_an_unsolvable_system_is_solvable_is_refuted(self) -> None:
        verdict = check_consistency(
            INCONSISTENT, INCONSISTENT_RHS, claimed_consistent=True, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_mismatched_right_hand_side_is_an_error(self) -> None:
        verdict = check_consistency(UNIQUE, col(1, 2, 3), claimed_consistent=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.ERROR


class TestSolutionSet:
    def test_a_correct_full_description_verifies(self) -> None:
        verdict = check_solution_set(
            UNDERDETERMINED,
            UNDERDETERMINED_RHS,
            claimed_consistent=True,
            particular=col(2, 0),
            homogeneous=[col(1, -1)],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_different_particular_solution_is_equally_correct(self) -> None:
        """(0,2) solves it just as well as (2,0). A reference would refute this."""
        verdict = check_solution_set(
            UNDERDETERMINED,
            UNDERDETERMINED_RHS,
            claimed_consistent=True,
            particular=col(0, 2),
            homogeneous=[col(1, -1)],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_scaled_homogeneous_vector_is_equally_correct(self) -> None:
        verdict = check_solution_set(
            UNDERDETERMINED,
            UNDERDETERMINED_RHS,
            claimed_consistent=True,
            particular=col(2, 0),
            homogeneous=[col(-3, 3)],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_particular_solution_that_does_not_solve_is_refuted(self) -> None:
        verdict = check_solution_set(
            UNDERDETERMINED,
            UNDERDETERMINED_RHS,
            claimed_consistent=True,
            particular=col(5, 5),
            homogeneous=[col(1, -1)],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "does not satisfy" in verdict.detail

    def test_a_right_solution_with_a_wrong_homogeneous_part_is_refuted(self) -> None:
        """The common partly-correct shape: one part right, the other wrong."""
        verdict = check_solution_set(
            UNDERDETERMINED,
            UNDERDETERMINED_RHS,
            claimed_consistent=True,
            particular=col(2, 0),
            homogeneous=[col(1, 1)],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "homogeneous part is wrong" in verdict.detail

    def test_a_unique_solution_has_an_empty_homogeneous_part(self) -> None:
        verdict = check_solution_set(
            UNIQUE,
            UNIQUE_RHS,
            claimed_consistent=True,
            particular=col(1, 2),
            homogeneous=[],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_claiming_extra_free_directions_on_a_unique_solution_is_refuted(self) -> None:
        verdict = check_solution_set(
            UNIQUE,
            UNIQUE_RHS,
            claimed_consistent=True,
            particular=col(1, 2),
            homogeneous=[col(1, 0)],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_an_unsolvable_system_described_as_such_verifies(self) -> None:
        verdict = check_solution_set(
            INCONSISTENT,
            INCONSISTENT_RHS,
            claimed_consistent=False,
            particular=None,
            homogeneous=[],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_claim_that_contradicts_itself_is_refuted(self) -> None:
        """Says unsolvable, then offers a solution."""
        verdict = check_solution_set(
            INCONSISTENT,
            INCONSISTENT_RHS,
            claimed_consistent=False,
            particular=col(1, 0),
            homogeneous=[],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "no solutions and then describes some" in verdict.detail

    def test_solvable_but_no_solution_offered_is_refuted(self) -> None:
        verdict = check_solution_set(
            UNIQUE,
            UNIQUE_RHS,
            claimed_consistent=True,
            particular=None,
            homogeneous=[],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestBasisOnlyWhenClaimed:
    """A redundant spanning set describes the same solutions and must not be refuted."""

    def test_a_dependent_spanning_set_verifies_when_no_basis_was_claimed(self) -> None:
        verdict = check_solution_set(
            UNDERDETERMINED,
            UNDERDETERMINED_RHS,
            claimed_consistent=True,
            particular=col(2, 0),
            homogeneous=[col(1, -1), col(2, -2)],
            homogeneous_is_basis=False,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_same_set_is_refuted_when_a_basis_was_claimed(self) -> None:
        verdict = check_solution_set(
            UNDERDETERMINED,
            UNDERDETERMINED_RHS,
            claimed_consistent=True,
            particular=col(2, 0),
            homogeneous=[col(1, -1), col(2, -2)],
            homogeneous_is_basis=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestRankAndNullity:
    def test_rank_is_the_image_dimension(self) -> None:
        m = Matrix([[1, 1], [1, 1]])
        assert check_rank(m, claimed=1, seconds=SECONDS).outcome is VerificationOutcome.VERIFIED
        assert check_rank(m, claimed=2, seconds=SECONDS).outcome is VerificationOutcome.REFUTED

    def test_nullity_is_the_kernel_dimension(self) -> None:
        m = Matrix([[1, 1], [1, 1]])
        assert check_nullity(m, claimed=1, seconds=SECONDS).outcome is VerificationOutcome.VERIFIED

    def test_rank_nullity_holds_on_the_fixtures(self) -> None:
        """Not a theorem test --- a consistency check on the two wrappers."""
        m = Matrix([[1, 1], [1, 1]])
        assert check_rank(m, claimed=1, seconds=SECONDS).outcome is VerificationOutcome.VERIFIED
        assert check_nullity(m, claimed=1, seconds=SECONDS).outcome is VerificationOutcome.VERIFIED


class TestParametricAbstention:
    def test_a_parametric_system_abstains(self) -> None:
        """SymPy would answer generically; the exercise exists to find k."""
        k = Symbol("k", rational=True)
        verdict = check_consistency(
            Matrix([[1, k], [k, 1]]), col(1, 1), claimed_consistent=True, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE
        assert "k" in verdict.detail

    def test_a_parametric_rank_abstains(self) -> None:
        k = Symbol("k", rational=True)
        verdict = check_rank(Matrix([[k, 0], [0, 1]]), claimed=2, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.ABSTAINED
