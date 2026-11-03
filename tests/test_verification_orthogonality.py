"""Inner products, orthogonality, projection. All fixtures synthetic.

The cases that carry the design are the ones where the *declared form* changes
the answer: the same two vectors are orthogonal under one form and not under
another, so a verifier that assumed the dot product would be confidently wrong.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from sympy import Integer, Matrix, Rational, Symbol, sqrt, sympify

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.orthogonality import (
    BilinearForm,
    check_angle_value,
    check_inner_product_value,
    check_norm_value,
    check_orthogonal_basis,
    check_orthogonal_complement,
    check_orthogonal_set,
    check_projection,
    standard_form,
)
from linalg_rag.verification.schema import ClaimEnvelope
from linalg_rag.verification.subspaces import span_of

SECONDS = 10.0


def col(*entries: int) -> Matrix:
    return Matrix([[e] for e in entries])


DOT2 = standard_form(2)
DOT3 = standard_form(3)
# A weighted form: <u, v> = u1*v1 + 2*u2*v2.
WEIGHTED = BilinearForm(Matrix([[1, 0], [0, 2]]))
# Indefinite (Minkowski-like). Orthogonality is meaningful, a norm is not.
INDEFINITE = BilinearForm(Matrix([[1, 0], [0, -1]]))


class TestTheFormIsDeclaredNotAssumed:
    """The same pair, two forms, two answers."""

    def test_orthogonal_under_the_dot_product(self) -> None:
        verdict = check_orthogonal_set(
            [col(2, 1), col(1, -2)], DOT2, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_same_pair_is_not_orthogonal_under_a_weighted_form(self) -> None:
        """Assuming the dot product would have verified this. It is false here."""
        verdict = check_orthogonal_set(
            [col(2, 1), col(1, -2)], WEIGHTED, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_pair_orthogonal_only_under_the_weighted_form(self) -> None:
        verdict = check_orthogonal_set(
            [col(2, 1), col(1, -1)], WEIGHTED, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestFormValidation:
    def test_an_asymmetric_matrix_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not symmetric"):
            BilinearForm(Matrix([[1, 2], [3, 1]]))

    def test_a_non_square_matrix_is_refused(self) -> None:
        with pytest.raises(ValueError, match="square"):
            BilinearForm(Matrix([[1, 0, 0], [0, 1, 0]]))

    def test_a_parametric_form_is_refused(self) -> None:
        from linalg_rag.verification.subspaces import ParametricError

        k = Symbol("k", rational=True)
        with pytest.raises(ParametricError):
            BilinearForm(Matrix([[1, 0], [0, k]]))


class TestInnerProductValue:
    def test_a_correct_value_verifies(self) -> None:
        verdict = check_inner_product_value(
            col(1, 2), col(3, 4), DOT2, claimed=Integer(11), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_weighted_form_gives_a_different_value(self) -> None:
        # 1*3 + 2*(2*4) = 19
        verdict = check_inner_product_value(
            col(1, 2), col(3, 4), WEIGHTED, claimed=Integer(19), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_value_is_refuted(self) -> None:
        verdict = check_inner_product_value(
            col(1, 2), col(3, 4), DOT2, claimed=Integer(12), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_mismatched_length_is_an_error(self) -> None:
        verdict = check_inner_product_value(
            col(1, 2, 3), col(3, 4), DOT2, claimed=Integer(1), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ERROR


class TestNorm:
    def test_an_exact_surd_verifies(self) -> None:
        verdict = check_norm_value(
            col(1, 1), DOT2, claimed=sqrt(2), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_an_equivalent_surd_written_differently_verifies(self) -> None:
        """sqrt(8) and 2*sqrt(2) are the same number."""
        verdict = check_norm_value(
            col(2, 2), DOT2, claimed=2 * sqrt(2), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_rounded_norm_abstains_under_a_declared_tolerance(self) -> None:
        """sqrt(2) against 1.414: rounded, not wrong (D16)."""
        verdict = check_norm_value(
            col(1, 1), DOT2, claimed=Rational(1414, 1000), tolerance=1e-3, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE

    def test_a_negative_claimed_norm_is_refuted(self) -> None:
        """Comparison is squared, so the sign has to be caught separately."""
        verdict = check_norm_value(
            col(1, 1), DOT2, claimed=Integer(-2), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "cannot be negative" in verdict.detail

    def test_an_indefinite_form_has_no_norm(self) -> None:
        verdict = check_norm_value(
            col(1, 1), INDEFINITE, claimed=Integer(0), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ERROR
        assert "positive definite" in verdict.detail

    def test_orthogonality_still_works_under_an_indefinite_form(self) -> None:
        """The conics chapter lives here: orthogonality is meaningful, length is not."""
        verdict = check_orthogonal_set(
            [col(1, 1), col(1, -1)], INDEFINITE, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED  # <(1,1),(1,-1)> = 1+1 = 2


class TestOrthonormal:
    def test_an_orthonormal_pair_verifies(self) -> None:
        half = Rational(1, 2)
        v1 = Matrix([[sqrt(2) * half], [sqrt(2) * half]])
        v2 = Matrix([[sqrt(2) * half], [-sqrt(2) * half]])
        verdict = check_orthogonal_set([v1, v2], DOT2, claimed_orthonormal=True, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_orthogonal_but_not_unit_is_refuted_when_orthonormal_claimed(self) -> None:
        verdict = check_orthogonal_set(
            [col(2, 0), col(0, 3)], DOT2, claimed_orthonormal=True, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "unit length" in verdict.detail

    def test_the_same_set_verifies_when_only_orthogonality_is_claimed(self) -> None:
        verdict = check_orthogonal_set(
            [col(2, 0), col(0, 3)], DOT2, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestOrthogonalBasis:
    def test_a_gram_schmidt_style_answer_verifies(self) -> None:
        """Any orthogonal basis of the target, not the one Gram-Schmidt would give."""
        plane = span_of([col(1, 0, 0), col(1, 1, 0)], 3)
        verdict = check_orthogonal_basis(
            [col(1, 0, 0), col(0, 1, 0)], plane, DOT3, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_different_orthogonal_basis_of_the_same_plane_also_verifies(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_orthogonal_basis(
            [col(1, 1, 0), col(1, -1, 0)], plane, DOT3, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_basis_that_is_not_orthogonal_is_refuted(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_orthogonal_basis(
            [col(1, 0, 0), col(1, 1, 0)], plane, DOT3, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "not orthogonal" in verdict.detail

    def test_orthogonal_vectors_that_are_not_a_basis_of_the_target_are_refuted(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_orthogonal_basis(
            [col(1, 0, 0), col(0, 0, 1)], plane, DOT3, claimed_orthonormal=False, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestComplementAndProjection:
    def test_the_complement_of_a_plane_is_the_normal_line(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        claimed = span_of([col(0, 0, 1)], 3)
        verdict = check_orthogonal_complement(plane, claimed, DOT3, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_scaled_normal_describes_the_same_complement(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_orthogonal_complement(
            plane, span_of([col(0, 0, -5)], 3), DOT3, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_complement_is_refuted(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_orthogonal_complement(
            plane, span_of([col(1, 0, 0)], 3), DOT3, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_projection_onto_a_plane(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_projection(
            col(1, 2, 3), plane, DOT3, claimed=col(1, 2, 0), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_projection_is_refuted(self) -> None:
        plane = span_of([col(1, 0, 0), col(0, 1, 0)], 3)
        verdict = check_projection(
            col(1, 2, 3), plane, DOT3, claimed=col(1, 2, 3), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_redundant_generating_set_does_not_break_the_projection(self) -> None:
        """The middle factor would be singular without taking a basis first."""
        plane = span_of([col(1, 0, 0), col(0, 1, 0), col(1, 1, 0)], 3)
        verdict = check_projection(
            col(1, 2, 3), plane, DOT3, claimed=col(1, 2, 0), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_projection_onto_the_zero_subspace_is_zero(self) -> None:
        verdict = check_projection(
            col(1, 2, 3),
            span_of([], 3),
            DOT3,
            claimed=col(0, 0, 0),
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestTheAngleDeclaresItsUnit:
    """D77: the corpus asserts the cosine, so the claim can say so.

    Five of the ten refuted `angle_value` claims on the first HPC GAL run were
    correct steps holding a cosine in a field that meant an angle. The prompt was
    not ambiguous --- it said "angle" and gave `pi/2` --- so this is a hole in the
    vocabulary and not a hole in the instructions, which is the shape of D57,
    D59, D61 and D66.
    """

    def test_a_cosine_declared_as_one_verifies(self) -> None:
        first, second = Matrix([3, 5]), Matrix([-1, 1])
        verdict = check_angle_value(
            first,
            second,
            standard_form(2),
            claimed=sympify("sqrt(17)/17"),
            as_cosine=True,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_same_cosine_undeclared_is_refuted(self) -> None:
        """The falsification, and the behaviour that must NOT change: without the
        declaration the scalar is an angle in radians, so a cosine is a false
        claim. This is what every run before D77 did, which is why no past figure
        moves."""
        first, second = Matrix([3, 5]), Matrix([-1, 1])
        verdict = check_angle_value(
            first,
            second,
            standard_form(2),
            claimed=sympify("sqrt(17)/17"),
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_the_angle_still_verifies_as_an_angle(self) -> None:
        first, second = Matrix([1, 0]), Matrix([0, 1])
        verdict = check_angle_value(
            first,
            second,
            standard_form(2),
            claimed=sympify("pi/2"),
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_cosine_is_still_refuted(self) -> None:
        """Declaring the unit must not turn the check into one that accepts
        anything: four of the ten refutations were real errors, and they stay."""
        first, second = Matrix([3, 5]), Matrix([-1, 1])
        verdict = check_angle_value(
            first,
            second,
            standard_form(2),
            claimed=sympify("-sqrt(17)/17"),
            as_cosine=True,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestTheUnitIsOnlyMeaningfulOnAnAngle:
    def test_another_kind_refuses_it(self) -> None:
        """Same rule as a surplus operand: a modifier a kind does not read is a
        sign the claim means something else, and accepting it silently would let
        a norm declare itself a cosine and be checked as if it had not."""
        with pytest.raises(ValidationError, match="only meaningful on angle_value"):
            ClaimEnvelope.model_validate(
                {
                    "kind": "norm_value",
                    "field": "QQ",
                    "symbols": [],
                    "vector": ["3", "4"],
                    "form": [["1", "0"], ["0", "1"]],
                    "scalar": "5",
                    "scalar_is": "cosine",
                }
            )

    def test_the_angle_accepts_it(self) -> None:
        claim = ClaimEnvelope.model_validate(
            {
                "kind": "angle_value",
                "field": "QQ",
                "symbols": [],
                "vectors": [["3", "5"], ["-1", "1"]],
                "form": [["1", "0"], ["0", "1"]],
                "scalar": "sqrt(17)/17",
                "scalar_is": "cosine",
            }
        )
        assert claim.scalar_is == "cosine"

    def test_absent_means_angle(self) -> None:
        """The compatibility property D77 rests on: every claim written before
        the field meant an angle, so no past run changes."""
        claim = ClaimEnvelope.model_validate(
            {
                "kind": "angle_value",
                "field": "QQ",
                "symbols": [],
                "vectors": [["1", "0"], ["0", "1"]],
                "form": [["1", "0"], ["0", "1"]],
                "scalar": "pi/2",
            }
        )
        assert claim.scalar_is is None
