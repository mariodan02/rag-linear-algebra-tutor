"""Property checks over subspaces. All fixtures synthetic.

The cases that carry the design are the ones where a *different* answer is still
a correct answer: any basis of V is a basis of V. A check that compared against a
reference basis would refute correct work, and several tests here exist purely to
pin that it does not.
"""

from __future__ import annotations

import pytest
from sympy import Matrix, Symbol

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.subspaces import (
    Subspace,
    check_dimension,
    check_independence,
    check_is_basis,
    check_membership,
    check_spans,
    check_subspace_equality,
    columns_are_independent,
    image_of,
    intersection_of,
    kernel_of,
    span_of,
    sum_of,
)

SECONDS = 10.0


def col(*entries: int) -> Matrix:
    return Matrix([[e] for e in entries])


E1, E2, E3 = col(1, 0, 0), col(0, 1, 0), col(0, 0, 1)


class TestNoUniqueAnswer:
    """The heart of it: a different basis is not a wrong basis."""

    def test_a_non_standard_basis_of_the_same_plane_verifies(self) -> None:
        plane = span_of([E1, E2], 3)
        # Same plane, different vectors. A reference comparison would refute it.
        theirs = [col(1, 1, 0), col(1, -1, 0)]
        verdict = check_is_basis(theirs, plane, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_spanning_set_in_a_different_order_still_spans(self) -> None:
        plane = span_of([E1, E2], 3)
        verdict = check_spans([E2, E1], plane, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_scaled_basis_verifies(self) -> None:
        line = span_of([col(1, 2, 3)], 3)
        verdict = check_is_basis([col(2, 4, 6)], line, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestBasis:
    def test_dependent_vectors_are_not_a_basis(self) -> None:
        plane = span_of([E1, E2], 3)
        verdict = check_is_basis([E1, col(2, 0, 0)], plane, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "dependent" in verdict.detail

    def test_too_few_vectors_are_not_a_basis(self) -> None:
        plane = span_of([E1, E2], 3)
        verdict = check_is_basis([E1], plane, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_independent_vectors_that_miss_the_target_are_refused(self) -> None:
        """Independent, correctly counted, and still not a basis of the target.

        This is why all three conditions are checked rather than two.
        """
        plane = span_of([E1, E2], 3)
        verdict = check_is_basis([E1, E3], plane, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "do not span" in verdict.detail


class TestKernelAndImage:
    def test_a_basis_of_a_kernel_verifies(self) -> None:
        """Kernel is an operand form, not a claim kind of its own (D15)."""
        m = Matrix([[1, 1], [1, 1]])
        verdict = check_is_basis([col(1, -1)], kernel_of(m), seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_kernel_dimension(self) -> None:
        m = Matrix([[1, 1], [1, 1]])
        assert (
            check_dimension(kernel_of(m), claimed=1, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_image_dimension_is_the_rank(self) -> None:
        m = Matrix([[1, 1], [1, 1]])
        assert (
            check_dimension(image_of(m), claimed=1, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_a_full_rank_matrix_has_the_zero_kernel(self) -> None:
        assert (
            check_dimension(kernel_of(Matrix([[1, 0], [0, 1]])), claimed=0, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )


class TestIndependence:
    def test_independent_vectors(self) -> None:
        verdict = check_independence([E1, E2], claimed_independent=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_dependent_vectors_claimed_independent_are_refuted(self) -> None:
        verdict = check_independence([E1, col(2, 0, 0)], claimed_independent=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_claiming_dependence_correctly_verifies(self) -> None:
        verdict = check_independence([E1, col(2, 0, 0)], claimed_independent=False, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_empty_set_is_independent(self) -> None:
        verdict = check_independence([], claimed_independent=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestMembershipAndEquality:
    def test_membership_in_a_span(self) -> None:
        plane = span_of([E1, E2], 3)
        assert (
            check_membership(col(3, 4, 0), plane, claimed=True, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_non_membership_is_refuted(self) -> None:
        plane = span_of([E1, E2], 3)
        assert (
            check_membership(col(0, 0, 1), plane, claimed=True, seconds=SECONDS).outcome
            is VerificationOutcome.REFUTED
        )

    def test_a_claim_of_non_membership_is_verified_when_it_holds(self) -> None:
        """D61: "v does not belong to W" is an ordinary answer, and without
        `claimed` it had no formalisation --- emitted as a membership claim it
        came back REFUTED, a false negative on a true step."""
        plane = span_of([E1, E2], 3)
        assert (
            check_membership(col(0, 0, 1), plane, claimed=False, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_a_claim_of_non_membership_is_refuted_when_the_vector_is_inside(self) -> None:
        plane = span_of([E1, E2], 3)
        assert (
            check_membership(col(3, 4, 0), plane, claimed=False, seconds=SECONDS).outcome
            is VerificationOutcome.REFUTED
        )

    def test_the_zero_vector_is_in_the_zero_subspace(self) -> None:
        zero = span_of([], 3)
        assert (
            check_membership(col(0, 0, 0), zero, claimed=True, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_equal_subspaces_from_different_generators(self) -> None:
        first = span_of([E1, E2], 3)
        second = span_of([col(1, 1, 0), col(1, -1, 0)], 3)
        assert (
            check_subspace_equality(first, second, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_different_subspaces_are_refuted(self) -> None:
        assert (
            check_subspace_equality(span_of([E1], 3), span_of([E2], 3), seconds=SECONDS).outcome
            is VerificationOutcome.REFUTED
        )

    def test_different_ambient_spaces_are_refuted_not_crashed(self) -> None:
        assert (
            check_subspace_equality(
                span_of([E1], 3), span_of([Matrix([[1], [0]])], 2), seconds=SECONDS
            ).outcome
            is VerificationOutcome.REFUTED
        )


class TestSumAndIntersection:
    def test_sum_of_two_lines_is_a_plane(self) -> None:
        combined = sum_of(span_of([E1], 3), span_of([E2], 3))
        assert (
            check_dimension(combined, claimed=2, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_intersection_of_two_distinct_planes_is_a_line(self) -> None:
        """Neither generating set contains the intersection vector.

        Intersecting the spanning *sets* would give the zero subspace here; this
        is the case that makes the solve-based construction necessary.
        """
        xy = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        diagonal = span_of([col(1, 1, 0), col(0, 0, 1)], 3)
        meet = intersection_of(xy, diagonal)
        assert (
            check_dimension(meet, claimed=1, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )
        assert (
            check_membership(col(2, 2, 0), meet, claimed=True, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_intersection_of_disjoint_lines_is_zero(self) -> None:
        meet = intersection_of(span_of([E1], 3), span_of([E2], 3))
        assert (
            check_dimension(meet, claimed=0, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )


class TestParametricAbstention:
    """SymPy answers rank questions generically. That silence is the hazard."""

    def test_a_parametric_matrix_abstains_instead_of_assuming(self) -> None:
        k = Symbol("k", rational=True)
        # rank() reports 2, but the rank is 1 at k = 0.
        parametric = span_of([col(1, 0, 0), Matrix([[0], [k], [0]])], 3)
        verdict = check_dimension(parametric, claimed=2, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE
        assert "k" in verdict.detail

    def test_parametric_independence_abstains(self) -> None:
        k = Symbol("k", rational=True)
        verdict = check_independence(
            [col(1, 0, 0), Matrix([[k], [0], [0]])],
            claimed_independent=True,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED

    def test_parametric_membership_abstains(self) -> None:
        k = Symbol("k", rational=True)
        verdict = check_membership(
            Matrix([[k], [0], [0]]), span_of([E1, E2], 3), claimed=True, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED

    def test_a_parametric_kernel_refuses_rather_than_returning_the_generic_one(self) -> None:
        from linalg_rag.verification.subspaces import ParametricError

        k = Symbol("k", rational=True)
        with pytest.raises(ParametricError, match="case split"):
            kernel_of(Matrix([[1, k], [k, 1]]))


class TestConstructionErrors:
    def test_generators_must_match_the_ambient_space(self) -> None:
        with pytest.raises(ValueError, match="ambient space"):
            Subspace(Matrix([[1], [0]]), 3)

    def test_span_requires_column_vectors(self) -> None:
        with pytest.raises(ValueError, match="column vectors"):
            span_of([Matrix([[1, 2]])], 2)

    def test_membership_requires_a_column_vector(self) -> None:
        verdict = check_membership(
            Matrix([[1, 2, 3]]), span_of([E1], 3), claimed=True, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ERROR

    def test_a_negative_claimed_dimension_is_refuted(self) -> None:
        verdict = check_dimension(span_of([E1], 3), claimed=-1, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestZeroSubspaceAndEmptySets:
    """Degenerate cases, pinned. The zero subspace is a subspace."""

    def test_the_empty_set_is_a_basis_of_the_zero_subspace(self) -> None:
        assert (
            check_is_basis([], span_of([], 3), seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_a_zero_vector_is_never_part_of_a_basis(self) -> None:
        target = span_of([col(0, 0, 0)], 3)
        assert (
            check_is_basis([col(0, 0, 0)], target, seconds=SECONDS).outcome
            is VerificationOutcome.REFUTED
        )

    def test_immutable_matrices_from_the_parser_work_throughout(self) -> None:
        """parse_matrix returns an ImmutableMatrix; these modules must accept it."""
        from sympy import ImmutableMatrix

        vectors = [ImmutableMatrix([[1], [0], [0]]), ImmutableMatrix([[0], [1], [0]])]
        target = span_of(vectors, 3)
        assert (
            check_is_basis(vectors, target, seconds=SECONDS).outcome is VerificationOutcome.VERIFIED
        )


class TestColumnsAreIndependentDirectly:
    def test_independent_columns(self) -> None:
        assert columns_are_independent(Matrix([[1, 0], [0, 1]])) is True

    def test_dependent_columns(self) -> None:
        assert columns_are_independent(Matrix([[1, 2], [2, 4]])) is False

    def test_no_columns_is_vacuously_independent(self) -> None:
        from sympy import zeros

        assert columns_are_independent(zeros(3, 0)) is True

    def test_a_parametric_matrix_refuses_rather_than_answering_generically(self) -> None:
        from linalg_rag.verification.subspaces import ParametricError, columns_are_independent

        k = Symbol("k", rational=True)
        with pytest.raises(ParametricError):
            columns_are_independent(Matrix([[k, 0], [0, 1]]))
