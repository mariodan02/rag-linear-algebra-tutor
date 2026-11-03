"""Claims in, verdicts out. All fixtures synthetic.

This is the first place the whole chain runs: a claim written the way the
generator would write it, resolved through the leaf parser, routed by kind, and
decided. Everything below the surface has its own tests; these check that the
pieces are wired to each other.
"""

from __future__ import annotations

import pytest

from linalg_rag.types import AbstentionReason, ClaimKind, VerificationOutcome
from linalg_rag.verification.dispatch import (
    HANDLERS,
    Budgets,
    supported_claim_kinds,
    verify_claim,
    verify_claims,
)
from linalg_rag.verification.schema import (
    REQUIRED_OPERANDS,
    ClaimEnvelope,
    EigenvalueSpec,
    ObjectSpec,
    SolutionSpec,
    SubspaceForm,
    SubspaceSpec,
)
from linalg_rag.verification.symbols import AlgebraicField, SymbolDeclaration, SymbolType

BUDGETS = Budgets(tolerance=None, seconds=20.0, max_entries=1000)
VERIFIED = VerificationOutcome.VERIFIED
REFUTED = VerificationOutcome.REFUTED
ABSTAINED = VerificationOutcome.ABSTAINED

SPAN = SubspaceForm.SPAN


def claim(kind: ClaimKind, **operands: object) -> ClaimEnvelope:
    return ClaimEnvelope(kind=kind, field=AlgebraicField.QQ, **operands)  # type: ignore[arg-type]


def span(ambient: int, *vectors: tuple[str, ...]) -> SubspaceSpec:
    return SubspaceSpec(form=SPAN, ambient_dim=ambient, vectors=vectors)


class TestWiring:
    def test_every_kind_with_a_shape_has_a_handler(self) -> None:
        """The table of shapes and the table of handlers must agree.

        A kind with a declared shape and no handler would validate and then
        abstain as unsupported --- confusing, and it would show up in the
        abstention breakdown as a gap that is really an oversight.
        """
        assert set(REQUIRED_OPERANDS) == set(HANDLERS)

    def test_supported_kinds_are_reported(self) -> None:
        assert ClaimKind.RANK in supported_claim_kinds()
        assert ClaimKind.OTHER not in supported_claim_kinds()

    def test_the_budgets_have_no_defaults(self) -> None:
        with pytest.raises(TypeError):
            Budgets(tolerance=None, seconds=1.0)  # type: ignore[call-arg]

    def test_a_non_positive_budget_is_refused(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            Budgets(tolerance=None, seconds=0.0, max_entries=10)


class TestValueClaims:
    def test_rank(self) -> None:
        matrix = (("1", "1"), ("1", "1"))
        assert verify_claim(claim(ClaimKind.RANK, matrix=matrix, integer=1), BUDGETS).outcome is (
            VERIFIED
        )
        assert verify_claim(claim(ClaimKind.RANK, matrix=matrix, integer=2), BUDGETS).outcome is (
            REFUTED
        )

    def test_determinant_accepts_a_parameter(self) -> None:
        """A determinant is a polynomial in the parameter: no case split needed."""
        parametric = ClaimEnvelope(
            kind=ClaimKind.DETERMINANT_VALUE,
            field=AlgebraicField.QQ,
            symbols=(SymbolDeclaration(name="k", type=SymbolType.SCALAR),),
            matrix=(("k", "0"), ("0", "1")),
            scalar="k",
        )
        assert verify_claim(parametric, BUDGETS).outcome is VERIFIED

    def test_invertibility_abstains_on_the_same_matrix(self) -> None:
        """Whether it is invertible depends on k, so this one needs a case split."""
        parametric = ClaimEnvelope(
            kind=ClaimKind.INVERTIBILITY,
            field=AlgebraicField.QQ,
            symbols=(SymbolDeclaration(name="k", type=SymbolType.SCALAR),),
            matrix=(("k", "0"), ("0", "1")),
            truth=True,
        )
        verdict = verify_claim(parametric, BUDGETS)
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE

    def test_matrix_equality_and_inverse(self) -> None:
        assert (
            verify_claim(
                claim(
                    ClaimKind.MATRIX_INVERSE,
                    matrix=(("2", "0"), ("0", "4")),
                    second_matrix=(("1/2", "0"), ("0", "1/4")),
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_a_decimal_inverse_still_verifies(self) -> None:
        """0.5 is read as an exact rational, so it matches 1/2 (D16)."""
        assert (
            verify_claim(
                claim(
                    ClaimKind.MATRIX_INVERSE,
                    matrix=(("2", "0"), ("0", "4")),
                    second_matrix=(("0.5", "0"), ("0", "0.25")),
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_eigenvalues_in_any_order(self) -> None:
        for order in (("1", "2"), ("2", "1")):
            spec = tuple(EigenvalueSpec(value=v, multiplicity=1) for v in order)
            assert (
                verify_claim(
                    ClaimEnvelope(
                        kind=ClaimKind.EIGENVALUES,
                        field=AlgebraicField.CC,
                        matrix=(("1", "0"), ("0", "2")),
                        eigenvalues=spec,
                    ),
                    BUDGETS,
                ).outcome
                is VERIFIED
            )

    def test_the_characteristic_polynomial_infers_its_variable(self) -> None:
        envelope = ClaimEnvelope(
            kind=ClaimKind.CHARACTERISTIC_POLYNOMIAL,
            field=AlgebraicField.QQ,
            symbols=(SymbolDeclaration(name="t", type=SymbolType.SCALAR),),
            matrix=(("1", "0"), ("0", "2")),
            scalar="t**2 - 3*t + 2",
        )
        assert verify_claim(envelope, BUDGETS).outcome is VERIFIED

    def test_a_polynomial_in_two_variables_is_unparseable(self) -> None:
        envelope = ClaimEnvelope(
            kind=ClaimKind.CHARACTERISTIC_POLYNOMIAL,
            field=AlgebraicField.QQ,
            symbols=(
                SymbolDeclaration(name="t", type=SymbolType.SCALAR),
                SymbolDeclaration(name="u", type=SymbolType.SCALAR),
            ),
            matrix=(("1", "0"), ("0", "2")),
            scalar="t*u",
        )
        verdict = verify_claim(envelope, BUDGETS)
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE


class TestPropertyClaims:
    def test_a_basis_of_a_kernel(self) -> None:
        kernel = SubspaceSpec(
            form=SubspaceForm.KERNEL, ambient_dim=2, matrix=(("1", "1"), ("1", "1"))
        )
        assert (
            verify_claim(
                claim(ClaimKind.BASIS, vectors=(("1", "-1"),), subspace=kernel), BUDGETS
            ).outcome
            is VERIFIED
        )

    def test_a_different_basis_of_the_same_plane_verifies(self) -> None:
        plane = span(3, ("1", "0", "0"), ("0", "1", "0"))
        assert (
            verify_claim(
                claim(ClaimKind.BASIS, vectors=(("1", "1", "0"), ("1", "-1", "0")), subspace=plane),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_membership_and_dimension(self) -> None:
        plane = span(3, ("1", "0", "0"), ("0", "1", "0"))
        assert (
            verify_claim(
                claim(ClaimKind.MEMBERSHIP, vector=("3", "4", "0"), subspace=plane, truth=True),
                BUDGETS,
            ).outcome
            is VERIFIED
        )
        assert (
            verify_claim(claim(ClaimKind.DIMENSION, subspace=plane, integer=2), BUDGETS).outcome
            is VERIFIED
        )

    def test_a_solution_set(self) -> None:
        envelope = claim(
            ClaimKind.SOLUTION_SET,
            matrix=(("1", "1"),),
            vector=("2",),
            solution=SolutionSpec(
                is_consistent=True,
                particular=("2", "0"),
                homogeneous=(("1", "-1"),),
                homogeneous_is_basis=True,
            ),
        )
        assert verify_claim(envelope, BUDGETS).outcome is VERIFIED

    def test_diagonalisability_follows_the_declared_field(self) -> None:
        rotation = (("0", "-1"), ("1", "0"))
        over_reals = ClaimEnvelope(
            kind=ClaimKind.DIAGONALISABILITY,
            field=AlgebraicField.RR,
            matrix=rotation,
            truth=False,
        )
        over_complex = ClaimEnvelope(
            kind=ClaimKind.DIAGONALISABILITY,
            field=AlgebraicField.CC,
            matrix=rotation,
            truth=True,
        )
        assert verify_claim(over_reals, BUDGETS).outcome is VERIFIED
        assert verify_claim(over_complex, BUDGETS).outcome is VERIFIED

    def test_an_orthogonal_set_under_a_declared_form(self) -> None:
        pair = (("2", "1"), ("1", "-2"))
        dot = (("1", "0"), ("0", "1"))
        weighted = (("1", "0"), ("0", "2"))
        assert (
            verify_claim(
                claim(ClaimKind.ORTHOGONAL_SET, vectors=pair, form=dot, truth=False), BUDGETS
            ).outcome
            is VERIFIED
        )
        assert (
            verify_claim(
                claim(ClaimKind.ORTHOGONAL_SET, vectors=pair, form=weighted, truth=False), BUDGETS
            ).outcome
            is REFUTED
        )


class TestGeometryClaims:
    def test_a_plane_written_two_ways(self) -> None:
        cartesian = ObjectSpec(ambient_dim=3, matrix=(("0", "0", "1"),), rhs=("0",))
        parametric = ObjectSpec(
            ambient_dim=3, point=("0", "0", "0"), directions=(("1", "0", "0"), ("0", "1", "0"))
        )
        assert (
            verify_claim(
                claim(ClaimKind.PLANE_EQUATION, object=cartesian, second_object=parametric),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_relative_position_by_name(self) -> None:
        first = ObjectSpec(ambient_dim=3, point=("0", "0", "0"), directions=(("1", "0", "0"),))
        second = ObjectSpec(ambient_dim=3, point=("0", "1", "0"), directions=(("1", "0", "0"),))
        assert (
            verify_claim(
                claim(
                    ClaimKind.RELATIVE_POSITION,
                    object=first,
                    second_object=second,
                    label="parallel",
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_an_unknown_label_is_unparseable_not_refuted(self) -> None:
        first = ObjectSpec(ambient_dim=3, point=("0", "0", "0"), directions=(("1", "0", "0"),))
        # Two DIFFERENT lines: the same one twice is an echo, refused at
        # construction since D104, and this test is about the label, not that.
        second = ObjectSpec(ambient_dim=3, point=("0", "1", "0"), directions=(("1", "0", "0"),))
        verdict = verify_claim(
            claim(
                ClaimKind.RELATIVE_POSITION,
                object=first,
                second_object=second,
                label="quasi-parallel",
            ),
            BUDGETS,
        )
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE

    def test_conic_classification(self) -> None:
        assert (
            verify_claim(
                claim(
                    ClaimKind.CONIC_CLASSIFICATION,
                    coefficients=("1", "0", "1", "0", "0", "-1"),
                    label="ellipse",
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )


class TestRefusals:
    def test_an_unsupported_kind_abstains_and_says_so(self) -> None:
        verdict = verify_claim(claim(ClaimKind.OTHER), BUDGETS)
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNSUPPORTED_CLAIM_KIND

    def test_an_undeclared_symbol_abstains_as_unparseable(self) -> None:
        verdict = verify_claim(
            claim(ClaimKind.RANK, matrix=(("det", "0"), ("0", "1")), integer=2), BUDGETS
        )
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE

    def test_a_prime_field_abstains(self) -> None:
        envelope = ClaimEnvelope(
            kind=ClaimKind.RANK,
            field=AlgebraicField.GF,
            symbols=(SymbolDeclaration(name="x", type=SymbolType.SCALAR),),
            matrix=(("1", "0"), ("0", "1")),
            integer=2,
        )
        assert verify_claim(envelope, BUDGETS).outcome is ABSTAINED

    def test_several_claims_are_decided_independently(self) -> None:
        """Nothing is combined here: that is worst_outcome's job, at the step."""
        verdicts = verify_claims(
            [
                claim(ClaimKind.RANK, matrix=(("1", "1"), ("1", "1")), integer=1),
                claim(ClaimKind.RANK, matrix=(("1", "1"), ("1", "1")), integer=2),
                claim(ClaimKind.OTHER),
            ],
            BUDGETS,
        )
        assert [v.outcome for v in verdicts] == [VERIFIED, REFUTED, ABSTAINED]


class TestTheLastThreeKinds:
    """Angle, distance and the matrix of a linear map."""

    DOT3 = (("1", "0", "0"), ("0", "1", "0"), ("0", "0", "1"))

    def test_an_obtuse_angle_verifies_because_the_course_keeps_the_sign(self) -> None:
        """The exercise book computes arccos(-3/(sqrt(6) sqrt(14))).

        Taking the absolute value, which is the commoner convention and yields
        the acute angle, would refute that answer.
        """
        verdict = verify_claim(
            claim(
                ClaimKind.ANGLE_VALUE,
                vectors=(("1", "1", "2"), ("1", "-2", "-3")),
                form=self.DOT3,
                scalar="acos(-7/(sqrt(6)*sqrt(14)))",
            ),
            BUDGETS,
        )
        assert verdict.outcome is VERIFIED

    def test_the_acute_convention_would_be_refuted(self) -> None:
        """The same pair with the sign dropped. Assuming the commoner convention
        would have made this the accepted answer and the corpus's the wrong one."""
        assert (
            verify_claim(
                claim(
                    ClaimKind.ANGLE_VALUE,
                    vectors=(("1", "1", "2"), ("1", "-2", "-3")),
                    form=self.DOT3,
                    scalar="acos(7/(sqrt(6)*sqrt(14)))",
                ),
                BUDGETS,
            ).outcome
            is REFUTED
        )

    def test_distance_from_a_point_to_a_plane(self) -> None:
        plane = ObjectSpec(
            ambient_dim=3,
            point=("0", "0", "0"),
            directions=(("1", "0", "0"), ("0", "1", "0")),
        )
        point = ObjectSpec(ambient_dim=3, point=("0", "0", "5"))
        assert (
            verify_claim(
                claim(
                    ClaimKind.DISTANCE_VALUE,
                    object=point,
                    second_object=plane,
                    form=self.DOT3,
                    scalar="5",
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_skew_lines_have_a_positive_distance(self) -> None:
        first = ObjectSpec(ambient_dim=3, point=("0", "0", "0"), directions=(("1", "0", "0"),))
        second = ObjectSpec(ambient_dim=3, point=("0", "0", "1"), directions=(("0", "1", "0"),))
        assert (
            verify_claim(
                claim(
                    ClaimKind.DISTANCE_VALUE,
                    object=first,
                    second_object=second,
                    form=self.DOT3,
                    scalar="1",
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_intersecting_lines_are_at_distance_zero(self) -> None:
        first = ObjectSpec(ambient_dim=3, point=("0", "0", "0"), directions=(("1", "0", "0"),))
        second = ObjectSpec(ambient_dim=3, point=("0", "0", "0"), directions=(("0", "1", "0"),))
        assert (
            verify_claim(
                claim(
                    ClaimKind.DISTANCE_VALUE,
                    object=first,
                    second_object=second,
                    form=self.DOT3,
                    scalar="0",
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_a_negative_distance_is_refuted(self) -> None:
        first = ObjectSpec(ambient_dim=3, point=("0", "0", "0"), directions=(("1", "0", "0"),))
        second = ObjectSpec(ambient_dim=3, point=("0", "0", "1"), directions=(("0", "1", "0"),))
        assert (
            verify_claim(
                claim(
                    ClaimKind.DISTANCE_VALUE,
                    object=first,
                    second_object=second,
                    form=self.DOT3,
                    scalar="-1",
                ),
                BUDGETS,
            ).outcome
            is REFUTED
        )

    def test_the_matrix_of_a_map_in_declared_bases(self) -> None:
        """Doubling, read off in the basis {(1,1), (0,1)}, is still doubling."""
        assert (
            verify_claim(
                claim(
                    ClaimKind.LINEAR_MAP_MATRIX,
                    matrix=(("2", "0"), ("0", "2")),
                    vectors=(("1", "1"), ("0", "1")),
                    second_vectors=(("1", "1"), ("0", "1")),
                    second_matrix=(("2", "0"), ("0", "2")),
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_a_singular_declared_basis_is_an_error_not_a_refutation(self) -> None:
        verdict = verify_claim(
            claim(
                ClaimKind.LINEAR_MAP_MATRIX,
                matrix=(("1", "0"), ("0", "1")),
                vectors=(("1", "0"), ("2", "0")),
                second_vectors=(("1", "0"), ("0", "1")),
                second_matrix=(("1", "0"), ("0", "1")),
            ),
            BUDGETS,
        )
        assert verdict.outcome is VerificationOutcome.ERROR
        assert "not a basis" in verdict.detail

    def test_a_canonical_form_through_the_dispatch(self) -> None:
        """5x^2+4xy+5y^2-9=0 is a rotated ellipse; its canonical form is
        3x^2+7y^2-9=0, from the eigenvalues of the quadratic part."""
        assert (
            verify_claim(
                claim(
                    ClaimKind.CONIC_CANONICAL_FORM,
                    coefficients=("5", "4", "5", "0", "0", "-9"),
                    second_coefficients=("3", "0", "7", "0", "0", "-9"),
                ),
                BUDGETS,
            ).outcome
            is VERIFIED
        )

    def test_only_the_catch_all_kind_remains_unsupported(self) -> None:
        """Everything the grammar names is now decided, except OTHER --- which
        exists precisely to route what the grammar cannot express."""
        from linalg_rag.types import ClaimKind as K

        assert set(K) - supported_claim_kinds() == {K.OTHER}
        verdict = verify_claim(claim(ClaimKind.OTHER), BUDGETS)
        assert verdict.abstention_reason is AbstentionReason.UNSUPPORTED_CLAIM_KIND


class TestAnEqualityMayBeAssertedFalse:
    """D68: a reductio is an ordinary move, and the grammar could not make it."""

    def _verdict(self, payload: dict[str, object]):  # type: ignore[no-untyped-def]
        return verify_claim(ClaimEnvelope.model_validate(payload), BUDGETS)

    def _payload(self, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "kind": ClaimKind.EQUALITY.value,
            "field": "QQ",
            "scalar": "0",
            "second_scalar": "3",
        }
        return {**base, **overrides}

    def test_deriving_a_contradiction_verifies_when_declared_false(self) -> None:
        """`0 = 3` is how a solution shows a system inconsistent. The step is
        correct *because* the equality fails, and the CAS used to refute it."""
        assert self._verdict(self._payload(truth=False)).outcome is VERIFIED

    def test_without_the_operand_it_still_asserts_equality(self) -> None:
        """Optional, so every claim written before D68 keeps its meaning."""
        assert self._verdict(self._payload()).outcome is VerificationOutcome.REFUTED

    def test_a_false_claim_of_inequality_is_refuted(self) -> None:
        assert (
            self._verdict(self._payload(scalar="2*3", second_scalar="6", truth=False)).outcome
            is VerificationOutcome.REFUTED
        )

    def test_an_abstention_does_not_flip(self) -> None:
        """If the CAS cannot decide whether they are equal, it cannot decide
        whether they differ --- inverting an abstention would manufacture a
        verdict out of an absence."""
        verdict = self._verdict(
            self._payload(
                symbols=[{"name": "x", "type": "scalar"}],
                scalar="x",
                second_scalar="1",
                truth=False,
            )
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED


class TestTheMislabelledReductionIsNotGuessedAt:
    """D68: a detection was written for this and withdrawn as unsound."""

    def test_a_false_equality_between_invertible_matrices_is_still_refuted(self) -> None:
        """The case that killed the idea. Every invertible n x n matrix reduces
        to the identity, so any two are row-equivalent --- a rule that abstained
        on "unequal but row-equivalent" would have hidden every genuine
        refutation between invertible matrices.
        """
        verdict = verify_claim(
            ClaimEnvelope.model_validate(
                {
                    "kind": ClaimKind.MATRIX_EQUALITY.value,
                    "field": "QQ",
                    "matrix": [["1", "2"], ["3", "4"]],
                    "second_matrix": [["1", "2"], ["3", "5"]],
                }
            ),
            BUDGETS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
