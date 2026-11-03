"""Lines, planes and conics. All fixtures synthetic.

The load-bearing cases are the ones where the *same object* is described two
different ways: parametric against cartesian, a different base point, a scaled
direction. All are correct answers, and comparing coefficient lists would refute
them.
"""

from __future__ import annotations

import pytest
from sympy import Integer, Matrix, Symbol

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.geometry import (
    AffineSubspace,
    ConicType,
    RelativePosition,
    check_conic_canonical_form,
    check_conic_type,
    check_perpendicular,
    check_point_incidence,
    check_relative_position,
    check_same_object,
    classify_conic,
    from_cartesian,
    from_parametric,
    intersection,
)
from linalg_rag.verification.orthogonality import standard_form
from linalg_rag.verification.subspaces import span_of

SECONDS = 15.0
DOT3 = standard_form(3)


def col(*entries: int) -> Matrix:
    return Matrix([[e] for e in entries])


class TestSameObjectManyDescriptions:
    def test_parametric_and_cartesian_describe_the_same_plane(self) -> None:
        """z = 0 as one equation, and as a point plus two directions."""
        cartesian = from_cartesian(Matrix([[0, 0, 1]]), col(0))
        assert cartesian is not None
        parametric = from_parametric(col(0, 0, 0), [col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_same_object(cartesian, parametric, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_different_base_point_on_the_same_line_verifies(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 1, 0)], 3)
        second = from_parametric(col(5, 5, 0), [col(1, 1, 0)], 3)
        assert (
            check_same_object(first, second, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_a_scaled_direction_vector_verifies(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 1, 0)], 3)
        second = from_parametric(col(0, 0, 0), [col(-3, -3, 0)], 3)
        assert (
            check_same_object(first, second, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )

    def test_parallel_but_distinct_lines_are_not_the_same_object(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(0, 1, 0), [col(1, 0, 0)], 3)
        verdict = check_same_object(first, second, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "parallel and distinct" in verdict.detail


class TestCartesianForm:
    def test_an_inconsistent_system_describes_nothing(self) -> None:
        assert from_cartesian(Matrix([[1, 1], [1, 1]]), col(1, 2)) is None

    def test_two_equations_in_space_give_a_line(self) -> None:
        line = from_cartesian(Matrix([[1, 0, 0], [0, 1, 0]]), col(0, 0))
        assert line is not None
        assert line.dimension == 1

    def test_one_equation_in_the_plane_gives_a_line(self) -> None:
        line = from_cartesian(Matrix([[1, 1]]), col(2))
        assert line is not None
        assert line.dimension == 1
        assert line.contains(col(2, 0), seconds=10.0)
        assert line.contains(col(0, 2), seconds=10.0)


class TestIncidence:
    def test_a_point_on_a_plane(self) -> None:
        plane = from_parametric(col(0, 0, 0), [col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_point_incidence(col(3, 4, 0), plane, claimed_on=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_point_off_the_plane_is_refuted_when_claimed_on(self) -> None:
        plane = from_parametric(col(0, 0, 0), [col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_point_incidence(col(0, 0, 1), plane, claimed_on=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_correctly_claiming_a_point_is_off_verifies(self) -> None:
        plane = from_parametric(col(0, 0, 0), [col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_point_incidence(col(0, 0, 1), plane, claimed_on=False, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_mismatched_dimension_is_an_error(self) -> None:
        plane = from_parametric(col(0, 0, 0), [col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_point_incidence(col(1, 2), plane, claimed_on=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.ERROR


class TestRelativePosition:
    def test_coincident_lines(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(2, 0, 0), [col(-1, 0, 0)], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.COINCIDENT, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_parallel_distinct_lines(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(0, 1, 0), [col(1, 0, 0)], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.PARALLEL, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_coincident_is_not_reported_as_parallel(self) -> None:
        """The four cases are disjoint; the claim says which convention it means."""
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(2, 0, 0), [col(1, 0, 0)], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.PARALLEL, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "coincident" in verdict.detail

    def test_incident_lines_meeting_at_the_origin(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(0, 0, 0), [col(0, 1, 0)], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.INCIDENT, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_skew_lines(self) -> None:
        """The x-axis and a line above it in the y direction never meet."""
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(0, 0, 1), [col(0, 1, 0)], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.SKEW, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_calling_skew_lines_parallel_is_refuted(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(0, 0, 1), [col(0, 1, 0)], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.PARALLEL, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestPerpendicular:
    def test_perpendicular_lines(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(0, 0, 0), [col(0, 1, 0)], 3)
        verdict = check_perpendicular(
            first, second, DOT3, claimed_perpendicular=True, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_non_perpendicular_lines_are_refuted(self) -> None:
        first = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        second = from_parametric(col(0, 0, 0), [col(1, 1, 0)], 3)
        verdict = check_perpendicular(
            first, second, DOT3, claimed_perpendicular=True, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestIntersection:
    def test_two_planes_meet_in_a_line(self) -> None:
        xy = from_cartesian(Matrix([[0, 0, 1]]), col(0))
        xz = from_cartesian(Matrix([[0, 1, 0]]), col(0))
        assert xy is not None and xz is not None
        meet = intersection(xy, xz, seconds=10.0)
        assert meet is not None
        assert meet.dimension == 1
        assert meet.contains(col(5, 0, 0), seconds=10.0)

    def test_a_line_meets_a_plane_in_a_point(self) -> None:
        plane = from_cartesian(Matrix([[0, 0, 1]]), col(0))
        line = from_parametric(col(1, 1, 1), [col(0, 0, 1)], 3)
        assert plane is not None
        meet = intersection(line, plane, seconds=10.0)
        assert meet is not None
        assert meet.dimension == 0
        assert meet.contains(col(1, 1, 0), seconds=10.0)

    def test_parallel_planes_do_not_meet(self) -> None:
        first = from_cartesian(Matrix([[0, 0, 1]]), col(0))
        second = from_cartesian(Matrix([[0, 0, 1]]), col(1))
        assert first is not None and second is not None
        assert intersection(first, second, seconds=10.0) is None


class TestConics:
    @pytest.mark.parametrize(
        ("coefficients", "expected"),
        [
            # x^2 + y^2 - 1 = 0
            ((1, 0, 1, 0, 0, -1), ConicType.ELLIPSE),
            # x^2 - y^2 - 1 = 0
            ((1, 0, -1, 0, 0, -1), ConicType.HYPERBOLA),
            # y^2 - x = 0
            ((0, 0, 1, -1, 0, 0), ConicType.PARABOLA),
            # x^2 - y^2 = 0, two intersecting lines
            ((1, 0, -1, 0, 0, 0), ConicType.DEGENERATE),
        ],
    )
    def test_classification_by_invariants(
        self, coefficients: tuple[int, ...], expected: ConicType
    ) -> None:
        verdict = check_conic_type(
            [Integer(c) for c in coefficients], claimed=expected, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_degenerate_is_an_outcome_not_an_error(self) -> None:
        verdict = check_conic_type(
            [Integer(c) for c in (1, 0, -1, 0, 0, 0)],
            claimed=ConicType.HYPERBOLA,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "degenerate" in verdict.detail

    def test_the_wrong_number_of_coefficients_is_an_error(self) -> None:
        verdict = check_conic_type(
            [Integer(1), Integer(0)], claimed=ConicType.ELLIPSE, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ERROR


class TestParametricAbstention:
    def test_a_parametric_line_abstains(self) -> None:
        k = Symbol("k", rational=True)
        first = AffineSubspace(col(0, 0, 0), span_of([Matrix([[k], [0], [0]])], 3))
        second = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.COINCIDENT, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE

    def test_a_parametric_conic_abstains(self) -> None:
        k = Symbol("k", rational=True)
        verdict = check_conic_type(
            [Integer(1), Integer(0), k, Integer(0), Integer(0), Integer(-1)],
            claimed=ConicType.ELLIPSE,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED


class TestEdgeCases:
    """Degenerate shapes, pinned so their behaviour is a decision not an accident."""

    def test_two_distinct_points_are_reported_parallel(self) -> None:
        """Odd-sounding but consistent: same (zero) direction, no intersection.

        Under the four-way partition that is what PARALLEL means. No exercise
        asks it, but leaving the answer undocumented would make it a surprise
        the first time a claim happens to produce it.
        """
        first = from_parametric(col(1, 2, 3), [], 3)
        second = from_parametric(col(9, 9, 9), [], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.PARALLEL, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_two_equal_points_are_coincident(self) -> None:
        first = from_parametric(col(1, 2, 3), [], 3)
        second = from_parametric(col(1, 2, 3), [], 3)
        verdict = check_relative_position(
            first, second, claimed=RelativePosition.COINCIDENT, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_line_inside_a_plane_is_incident(self) -> None:
        line = from_parametric(col(0, 0, 0), [col(1, 0, 0)], 3)
        plane = from_parametric(col(0, 0, 0), [col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_relative_position(
            line, plane, claimed=RelativePosition.INCIDENT, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_line_parallel_to_a_plane_and_off_it(self) -> None:
        line = from_parametric(col(0, 0, 1), [col(1, 0, 0)], 3)
        plane = from_parametric(col(0, 0, 0), [col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_relative_position(
            line, plane, claimed=RelativePosition.PARALLEL, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_trivial_equation_describes_the_whole_space(self) -> None:
        whole = from_cartesian(Matrix.zeros(1, 3), col(0))
        assert whole is not None
        assert whole.dimension == 3

    def test_the_solver_leaks_no_free_parameters_into_the_base_point(self) -> None:
        """gauss_jordan_solve returns a parametrised family; the tau symbols
        must not survive, or every later check would refuse the object as
        parametric."""
        underdetermined = from_cartesian(Matrix([[1, 1, 1, 1]]), col(4))
        assert underdetermined is not None
        assert underdetermined.base.free_symbols == set()
        assert underdetermined.direction.generators.free_symbols == set()
        assert underdetermined.contains(col(1, 1, 1, 1), seconds=10.0)
        assert not underdetermined.contains(col(0, 0, 0, 0), seconds=10.0)

    def test_intersection_leaks_no_free_parameters_either(self) -> None:
        first = from_cartesian(Matrix([[1, 0, 0, 0]]), col(1))
        second = from_cartesian(Matrix([[0, 1, 0, 0]]), col(2))
        assert first is not None and second is not None
        meet = intersection(first, second, seconds=10.0)
        assert meet is not None
        assert meet.base.free_symbols == set()
        assert meet.contains(col(1, 2, 5, 7), seconds=10.0)


class TestClassifyConicDirectly:
    """The classifier on its own, so the invariants are pinned independently of
    the claim wrapper around them."""

    @pytest.mark.parametrize(
        ("coefficients", "expected"),
        [
            ((1, 0, 1, 0, 0, -1), ConicType.ELLIPSE),
            ((1, 0, -1, 0, 0, -1), ConicType.HYPERBOLA),
            ((0, 0, 1, -1, 0, 0), ConicType.PARABOLA),
            ((1, 0, -1, 0, 0, 0), ConicType.DEGENERATE),
            ((1, 0, 1, 0, 0, 0), ConicType.DEGENERATE),
        ],
    )
    def test_the_invariants_decide(
        self, coefficients: tuple[int, ...], expected: ConicType
    ) -> None:
        assert classify_conic([Integer(c) for c in coefficients]) is expected

    def test_the_wrong_number_of_coefficients_raises(self) -> None:
        with pytest.raises(ValueError, match="six coefficients"):
            classify_conic([Integer(1)])


class TestCanonicalForm:
    """Checked by metric equivalence, not against a form chosen here.

    The exercise book's own algorithm ends with "effettuare le opportune
    semplificazioni per arrivare alla forma canonica desiderata" --- an
    under-determined step. Any verifier that fixed one output would refute the
    equally correct answers that simplified differently, starting with which axis
    is called x.
    """

    # x^2/4 + y^2/9 = 1, cleared of denominators.
    ELLIPSE = (9, 0, 4, 0, 0, -36)
    # 5x^2 + 4xy + 5y^2 - 9 = 0: the same kind of conic, rotated.
    ROTATED = (5, 4, 5, 0, 0, -9)

    def form(self, coefficients: tuple[int, ...]) -> list[Integer]:
        return [Integer(c) for c in coefficients]

    def test_a_rotated_conic_against_its_canonical_form(self) -> None:
        """A33 has eigenvalues 3 and 7, so the canonical form is 3x^2+7y^2-9=0."""
        verdict = check_conic_canonical_form(
            self.form(self.ROTATED), claimed=self.form((3, 0, 7, 0, 0, -9)), seconds=30
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_coefficient_that_is_zero_unsimplified_counts_as_zero(self) -> None:
        """A zero written as `2 - 2` is zero: the shape test asks the CAS rather
        than reading the expression's form, which would see an xy term."""
        from sympy import Add

        claimed = self.form((3, 0, 7, 0, 0, -9))
        claimed[1] = Add(Integer(2), Integer(-2), evaluate=False)
        verdict = check_conic_canonical_form(self.form(self.ROTATED), claimed=claimed, seconds=30)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_axes_may_be_swapped(self) -> None:
        """x^2/4 + y^2/9 = 1 and x^2/9 + y^2/4 = 1 are the same conic seen from
        two equally canonical frames."""
        verdict = check_conic_canonical_form(
            self.form(self.ELLIPSE), claimed=self.form((4, 0, 9, 0, 0, -36)), seconds=30
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_equation_may_be_scaled(self) -> None:
        verdict = check_conic_canonical_form(
            self.form(self.ELLIPSE), claimed=self.form((18, 0, 8, 0, 0, -72)), seconds=30
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_different_conic_is_refuted(self) -> None:
        verdict = check_conic_canonical_form(
            self.form(self.ELLIPSE), claimed=self.form((1, 0, 1, 0, 0, -1)), seconds=30
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_an_equation_that_is_not_canonical_is_refuted(self) -> None:
        """Without the shape check a conic would verify as its own canonical form."""
        with_linear = (1, 0, 1, -2, 0, 0)
        verdict = check_conic_canonical_form(
            self.form(with_linear), claimed=self.form(with_linear), seconds=30
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "no linear terms" in verdict.detail

    def test_a_degenerate_conic_has_no_canonical_form_here(self) -> None:
        verdict = check_conic_canonical_form(
            self.form((1, 0, -1, 0, 0, 0)), claimed=self.form((1, 0, -1, 0, 0, -1)), seconds=30
        )
        assert verdict.outcome is VerificationOutcome.ERROR
        assert "non-degenerate" in verdict.detail


class TestImaginaryEllipse:
    """The book's canonical-form theorem lists it separately from the real one."""

    def test_an_imaginary_ellipse_is_not_called_an_ellipse(self) -> None:
        assert (
            classify_conic([Integer(c) for c in (1, 0, 1, 0, 0, 1)]) is ConicType.IMAGINARY_ELLIPSE
        )

    def test_a_real_ellipse_still_is_one(self) -> None:
        assert classify_conic([Integer(c) for c in (1, 0, 1, 0, 0, -1)]) is ConicType.ELLIPSE

    def test_claiming_ellipse_for_an_imaginary_one_is_refuted(self) -> None:
        verdict = check_conic_type(
            [Integer(c) for c in (1, 0, 1, 0, 0, 1)],
            claimed=ConicType.ELLIPSE,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
