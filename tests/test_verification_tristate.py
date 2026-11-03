"""SymPy's three-valued predicates, read as three values.

`is_zero`, `is_zero_matrix` and a structural `det() != 0` each have a third
answer: *undecided*. Reading them as booleans is one bug wearing several
disguises, and it was found in six places at once:

* `check_invertibility` branched on `det() != 0`, which compares expression
  **trees**. A determinant that is exactly zero without displaying as `0`
  certified a **singular matrix as invertible** --- a false VERIFIED, which is
  the worst outcome this package can produce;
* `is_zero_matrix` was read through `not x` or `bool(x)` in the solution-set,
  membership, eigenvector and projection checks, so `None` became `False` and a
  correct answer was **refuted for being hard to simplify**;
* the conic classifier compared `det() == 0` structurally and called a
  degenerate conic non-degenerate.

Every fixture here is an expression SymPy *can* place but does not place by
inspection, so each test fails on the code as it was. `sqrt(2)+sqrt(3)` and
`sqrt(5+2*sqrt(6))` are equal; the difference is exactly zero and prints as
something else, which is the whole point.
"""

from __future__ import annotations

import pytest
from sympy import ImmutableMatrix, Integer, Matrix, sqrt

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.numeric import decide_zero, decide_zero_matrix

VERIFIED = VerificationOutcome.VERIFIED
REFUTED = VerificationOutcome.REFUTED
ABSTAINED = VerificationOutcome.ABSTAINED

#: Exactly zero, and SymPy does not say so until asked to simplify.
HIDDEN_ZERO = sqrt(2) + sqrt(3) - sqrt(5 + 2 * sqrt(6))


class TestTheHelperItself:
    def test_a_hidden_zero_is_decided_true(self) -> None:
        assert HIDDEN_ZERO != 0, "the fixture must not be structurally zero, or it proves nothing"
        assert decide_zero(HIDDEN_ZERO, seconds=10.0) is True

    def test_a_genuine_non_zero_is_decided_false(self) -> None:
        assert decide_zero(Integer(3), seconds=10.0) is False

    def test_a_matrix_of_hidden_zeros_is_decided_true(self) -> None:
        """`Matrix.is_zero` is not the predicate --- `is_zero_matrix` is --- and
        reading the wrong one refuted two identical matrices once already."""
        assert decide_zero_matrix(Matrix([[HIDDEN_ZERO], [0]]), seconds=10.0) is True

    def test_a_scalar_is_refused_rather_than_silently_wrong(self) -> None:
        with pytest.raises(TypeError, match="expects a matrix"):
            decide_zero_matrix(Integer(0), seconds=10.0)  # type: ignore[arg-type]


class TestInvertibility:
    """The false VERIFIED. This is the one that matters most."""

    def singular(self) -> ImmutableMatrix:
        """Determinant exactly zero, structurally non-zero."""
        return ImmutableMatrix([[HIDDEN_ZERO, 1], [0, 1]])

    def test_a_singular_matrix_claimed_invertible_is_not_certified(self) -> None:
        from linalg_rag.verification.matrices import check_invertibility

        verdict = check_invertibility(self.singular(), claimed=True, seconds=10.0)
        assert verdict.outcome is not VERIFIED, (
            "a singular matrix was certified invertible: the CAS knew the determinant "
            "was zero and was never asked"
        )
        assert verdict.outcome is REFUTED

    def test_the_same_matrix_claimed_singular_verifies(self) -> None:
        from linalg_rag.verification.matrices import check_invertibility

        assert check_invertibility(self.singular(), claimed=False, seconds=10.0).outcome is VERIFIED

    def test_an_ordinary_invertible_matrix_still_verifies(self) -> None:
        """The control: the fix must not abstain on everything."""
        from linalg_rag.verification.matrices import check_invertibility

        identity = ImmutableMatrix([[1, 0], [0, 1]])
        assert check_invertibility(identity, claimed=True, seconds=10.0).outcome is VERIFIED


class TestSolutionSet:
    def test_an_undecidable_residual_abstains_rather_than_refuting(self) -> None:
        """A correct particular solution whose residual SymPy cannot place must
        not be refuted: that reports the instrument's limit as the student's
        error, which is exactly what D2 forbids."""
        from linalg_rag.verification.systems import check_solution_set

        # x = 1 solves [1]·x = [1]; the residual is written so it is zero but not
        # obviously so.
        matrix = Matrix([[1]])
        rhs = Matrix([[sqrt(2) + sqrt(3)]])
        particular = Matrix([[sqrt(5 + 2 * sqrt(6))]])
        verdict = check_solution_set(
            matrix,
            rhs,
            claimed_consistent=True,
            particular=particular,
            homogeneous=[],
            homogeneous_is_basis=False,
            seconds=10.0,
        )
        assert verdict.outcome is not REFUTED, "a correct solution was refuted for being hard"
        assert verdict.outcome is VERIFIED


class TestMembershipOfTheZeroSubspace:
    def test_a_hidden_zero_vector_is_in_the_zero_subspace(self) -> None:
        """`bool(None)` made this a refutation."""
        from linalg_rag.verification.subspaces import check_membership, span_of

        zero_subspace = span_of([], 2)
        vector = Matrix([[HIDDEN_ZERO], [0]])
        verdict = check_membership(vector, zero_subspace, claimed=True, seconds=10.0)
        assert verdict.outcome is VERIFIED

    def test_a_non_zero_vector_is_still_refuted(self) -> None:
        from linalg_rag.verification.subspaces import check_membership, span_of

        verdict = check_membership(Matrix([[1], [0]]), span_of([], 2), claimed=True, seconds=10.0)
        assert verdict.outcome is REFUTED


class TestEigenvectors:
    def test_an_eigenvector_written_awkwardly_is_not_refuted(self) -> None:
        """(A - lambda I)v is zero; whether SymPy sees that by inspection is a
        fact about the notation, not about the mathematics."""
        from linalg_rag.verification.eigen import check_eigenvectors

        matrix = Matrix([[2, 0], [0, 2]])
        vector = Matrix([[sqrt(2) + sqrt(3)], [sqrt(5 + 2 * sqrt(6))]])
        verdict = check_eigenvectors(matrix, eigenvalue=Integer(2), vectors=[vector], seconds=10.0)
        assert verdict.outcome is not REFUTED
        assert verdict.outcome is VERIFIED


class TestAffineGeometry:
    """`bool(...is_zero_matrix)` in four places of `geometry.py`, each reading
    an undecided offset or product as False. The fixture is exactly zero
    (cos identity) but stays undecided even after `simplify`, so on the code as
    it was every check below came back REFUTED against correct work."""

    def undecided_zero(self):  # type: ignore[no-untyped-def]
        from sympy import Rational, cos, pi, simplify

        value = cos(pi / 9) - cos(Rational(2, 9) * pi) - cos(Rational(4, 9) * pi)
        assert simplify(value).is_zero is None, (
            "the fixture must stay undecided after simplify, or it proves nothing"
        )
        return value

    def point(self, *coordinates):  # type: ignore[no-untyped-def]
        from linalg_rag.verification.geometry import AffineSubspace
        from linalg_rag.verification.subspaces import span_of

        return AffineSubspace(Matrix([list(coordinates)]).T, span_of([], len(coordinates)))

    def test_an_undecided_incidence_abstains_rather_than_refuting(self) -> None:
        from linalg_rag.verification.geometry import check_point_incidence

        verdict = check_point_incidence(
            Matrix([[self.undecided_zero()], [0]]), self.point(0, 0), claimed_on=True, seconds=10.0
        )
        assert verdict.outcome is not REFUTED, "a point on the object was refuted for being hard"
        assert verdict.outcome is ABSTAINED

    def test_an_undecided_perpendicularity_abstains_rather_than_refuting(self) -> None:
        from sympy import eye

        from linalg_rag.verification.geometry import AffineSubspace, check_perpendicular
        from linalg_rag.verification.orthogonality import BilinearForm
        from linalg_rag.verification.subspaces import span_of

        first = AffineSubspace(Matrix([[0], [0]]), span_of([Matrix([[1], [0]])], 2))
        second = AffineSubspace(
            Matrix([[0], [0]]), span_of([Matrix([[self.undecided_zero()], [1]])], 2)
        )
        verdict = check_perpendicular(
            first, second, BilinearForm(eye(2)), claimed_perpendicular=True, seconds=10.0
        )
        assert verdict.outcome is not REFUTED, "perpendicular directions were refuted"
        assert verdict.outcome is ABSTAINED

    def test_two_undecidedly_coincident_points_abstain_rather_than_parallel(self) -> None:
        from linalg_rag.verification.geometry import RelativePosition, check_relative_position

        verdict = check_relative_position(
            self.point(0, 0),
            self.point(self.undecided_zero(), 0),
            claimed=RelativePosition.COINCIDENT,
            seconds=10.0,
        )
        assert verdict.outcome is not REFUTED, "coincident points were classified parallel"
        assert verdict.outcome is ABSTAINED

    def test_an_undecided_point_intersection_raises_rather_than_missing(self) -> None:
        """`None` from `intersection` means "they do not meet", so an undecided
        offset must raise instead of returning it."""
        from linalg_rag.verification.geometry import intersection
        from linalg_rag.verification.subspaces import UndecidableError

        with pytest.raises(UndecidableError):
            intersection(self.point(0, 0), self.point(self.undecided_zero(), 0), seconds=10.0)


class TestSyntacticComparisons:
    """`.simplify() != 0` and `norms == 0` compare expression trees, which is
    the `det() != 0` bug in other clothes. The fixture is exactly zero but
    undecided even after `simplify`, so each site below refuted correct work
    --- or, for the angle, verified an undefined one --- on the code as it was."""

    def undecided_zero(self):  # type: ignore[no-untyped-def]
        from sympy import Rational, cos, pi, simplify

        value = cos(pi / 9) - cos(Rational(2, 9) * pi) - cos(Rational(4, 9) * pi)
        assert simplify(value).is_zero is None, (
            "the fixture must stay undecided after simplify, or it proves nothing"
        )
        return value

    def test_an_undecided_product_abstains_rather_than_refuting(self) -> None:
        from sympy import eye

        from linalg_rag.verification.orthogonality import BilinearForm, check_orthogonal_set

        vectors = [Matrix([[1], [0]]), Matrix([[self.undecided_zero()], [1]])]
        verdict = check_orthogonal_set(
            vectors, BilinearForm(eye(2)), claimed_orthonormal=False, seconds=10.0
        )
        assert verdict.outcome is not REFUTED, "an orthogonal pair was refuted for being hard"
        assert verdict.outcome is ABSTAINED

    def test_an_undecided_unit_length_abstains_rather_than_refuting(self) -> None:
        from sympy import eye, sqrt

        from linalg_rag.verification.orthogonality import BilinearForm, check_orthogonal_set

        unit = Matrix([[sqrt(1 + self.undecided_zero())], [0]])  # length exactly 1
        verdict = check_orthogonal_set(
            [unit], BilinearForm(eye(2)), claimed_orthonormal=True, seconds=10.0
        )
        assert verdict.outcome is not REFUTED, "a unit vector was refuted for being hard"
        assert verdict.outcome is ABSTAINED

    def test_an_angle_with_a_hidden_zero_vector_is_not_verified(self) -> None:
        """`norms == 0` compared trees, so the undefined angle with a hidden
        zero vector slipped past the guard and was VERIFIED against a claim
        built from the same expression."""
        from sympy import acos, eye, sqrt

        from linalg_rag.verification.orthogonality import BilinearForm, check_angle_value

        zero = Matrix([[self.undecided_zero()], [0]])
        other = Matrix([[1], [0]])
        inner = (zero.T * other)[0, 0]
        norms = sqrt((zero.T * zero)[0, 0])
        verdict = check_angle_value(
            zero,
            other,
            BilinearForm(eye(2)),
            claimed=acos(inner / norms),
            tolerance=None,
            seconds=10.0,
        )
        assert verdict.outcome is not VERIFIED, "an undefined angle was certified"
        assert verdict.outcome is ABSTAINED

    def test_an_eigenvalue_written_awkwardly_abstains_rather_than_refuting(self) -> None:
        from sympy import Integer

        from linalg_rag.verification.eigen import AlgebraicField, check_eigenvalues

        verdict = check_eigenvalues(
            Matrix([[2, 0], [0, 3]]),
            claimed=[(2 + self.undecided_zero(), 1), (Integer(3), 1)],
            field=AlgebraicField.RR,
            seconds=10.0,
        )
        assert verdict.outcome is not REFUTED, "a correct eigenvalue was called not-an-eigenvalue"
        assert verdict.outcome is ABSTAINED

    def test_a_genuinely_wrong_eigenvalue_is_still_refuted(self) -> None:
        from sympy import Integer

        from linalg_rag.verification.eigen import AlgebraicField, check_eigenvalues

        verdict = check_eigenvalues(
            Matrix([[2, 0], [0, 3]]),
            claimed=[(Integer(5), 1), (Integer(3), 1)],
            field=AlgebraicField.RR,
            seconds=10.0,
        )
        assert verdict.outcome is REFUTED


class TestSingularityGatesBeforeInv:
    """`det() == 0` before `.inv()` compares expression trees. A determinant
    that is exactly zero but undecided slipped past the gate: the projection
    check errored with the CAS's own message, and the linear-map check
    inverted a singular basis and REFUTED the claim with the garbage."""

    def undecided_zero(self):  # type: ignore[no-untyped-def]
        from sympy import Rational, cos, pi, simplify

        value = cos(pi / 9) - cos(Rational(2, 9) * pi) - cos(Rational(4, 9) * pi)
        assert simplify(value).is_zero is None, (
            "the fixture must stay undecided after simplify, or it proves nothing"
        )
        return value

    def hidden_singular(self) -> Matrix:
        """Symmetric, determinant exactly zero, and the zero is undecided."""
        return Matrix([[1, 1], [1, 1 + self.undecided_zero()]])

    def test_a_hidden_singular_basis_abstains_rather_than_refuting(self) -> None:
        from sympy import eye

        from linalg_rag.verification.matrices import check_linear_map_matrix

        verdict = check_linear_map_matrix(
            eye(2),
            domain_basis=self.hidden_singular(),
            codomain_basis=eye(2),
            claimed=eye(2),
            tolerance=None,
            seconds=10.0,
            max_entries=64,
        )
        assert verdict.outcome is not REFUTED, "a singular basis was inverted and refuted the claim"
        assert verdict.outcome is ABSTAINED

    def test_a_hidden_degenerate_form_abstains_in_the_projection(self) -> None:
        from linalg_rag.verification.orthogonality import BilinearForm, check_projection
        from linalg_rag.verification.subspaces import span_of

        verdict = check_projection(
            Matrix([[1], [1]]),
            span_of([Matrix([[1], [0]]), Matrix([[0], [1]])], 2),
            BilinearForm(self.hidden_singular()),
            claimed=Matrix([[1], [1]]),
            tolerance=None,
            seconds=10.0,
        )
        assert verdict.outcome is ABSTAINED

    def test_an_ordinary_singular_basis_is_still_an_error(self) -> None:
        from sympy import eye

        from linalg_rag.verification.matrices import check_linear_map_matrix

        verdict = check_linear_map_matrix(
            eye(2),
            domain_basis=Matrix([[1, 2], [2, 4]]),
            codomain_basis=eye(2),
            claimed=eye(2),
            tolerance=None,
            seconds=10.0,
            max_entries=64,
        )
        assert verdict.outcome.value == "error"
        assert "singular" in (verdict.detail or "")


class TestConicClassification:
    def test_a_degenerate_conic_is_not_called_an_ellipse(self) -> None:
        """`det(A) == 0` compared expression trees, so a conic whose determinant
        is zero without displaying as `0` was classified non-degenerate."""
        from linalg_rag.verification.geometry import ConicType, classify_conic

        # x^2 + y^2 + f = 0 with f exactly 0: a degenerate conic (a point).
        coefficients = [Integer(1), Integer(0), Integer(1), Integer(0), Integer(0), HIDDEN_ZERO]
        assert classify_conic(coefficients, seconds=10.0) is ConicType.DEGENERATE


class TestTheFieldRefusalFires:
    """The other false VERIFIED: a claim over GF(p) decided over the rationals."""

    def test_a_claim_over_gf_with_no_symbols_is_refused(self) -> None:
        """The refusal sat in the per-declaration builder, so a purely numeric
        claim --- the commonest shape there is --- never reached it."""
        from linalg_rag.verification.symbols import (
            AlgebraicField,
            SymbolTable,
            UnsupportedFieldError,
        )

        with pytest.raises(UnsupportedFieldError, match="GF"):
            SymbolTable([], field=AlgebraicField.GF)

    def test_it_reaches_the_verifier_as_an_abstention(self) -> None:
        import json

        from linalg_rag.types import ClaimKind, ClaimSyntax, FormalClaim
        from linalg_rag.verification.sympy_tool import SympyVerifier

        verifier = SympyVerifier(tolerance=None, seconds=10.0, max_entries=100)
        claim = FormalClaim(
            claim_id="gf",
            kind=ClaimKind.EQUALITY,
            expression=json.dumps(
                {"kind": "equality", "field": "GF", "scalar": "2+3", "second_scalar": "5"}
            ),
            syntax=ClaimSyntax.CLAIM_JSON,
        )
        result = verifier.verify(claim)
        assert result.outcome is ABSTAINED
        assert result.abstention_reason is AbstentionReason.UNPARSEABLE

    def test_the_supported_fields_still_work(self) -> None:
        from linalg_rag.verification.symbols import AlgebraicField, SymbolTable

        for field in (AlgebraicField.ZZ, AlgebraicField.QQ, AlgebraicField.RR, AlgebraicField.CC):
            assert SymbolTable([], field=field).field is field


class TestTheGuardsActuallyRun:
    """D14 describes four guards checking every parse. They were reachable only
    from their own tests: nothing in `src/` called `run_guards`, so a bad reading
    surfaced downstream as an ERROR from whichever check tripped over it --- and
    ERROR outranks ABSTAINED, so it governed the step."""

    def envelope(self, payload: dict[str, object]):  # type: ignore[no-untyped-def]
        from linalg_rag.verification.schema import ClaimEnvelope

        return ClaimEnvelope.model_validate(payload)

    def test_a_matrix_symbol_in_a_scalar_slot_abstains(self) -> None:
        """Shape conformity: a declared matrix used where a scalar belongs is a
        misread claim, not a false one."""
        from linalg_rag.verification.dispatch import Budgets, verify_claim

        claim = self.envelope(
            {
                "kind": "equality",
                "field": "QQ",
                "symbols": [{"name": "A", "type": "matrix", "rows": 2, "cols": 2}],
                "scalar": "A",
                "second_scalar": "0",
            }
        )
        verdict = verify_claim(claim, Budgets(tolerance=None, seconds=10.0, max_entries=100))
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE

    def test_the_guard_name_travels_in_the_detail(self) -> None:
        """D14's convention: the guard is named in `detail` rather than as a new
        AbstentionReason, so the abstention rate stays decomposable."""
        from linalg_rag.verification.schema import ClaimError, resolve_scalar
        from linalg_rag.verification.symbols import (
            AlgebraicField,
            SymbolDeclaration,
            SymbolTable,
            SymbolType,
        )

        table = SymbolTable(
            [SymbolDeclaration(name="A", type=SymbolType.MATRIX, rows=2, cols=2)],
            field=AlgebraicField.QQ,
        )
        with pytest.raises(ClaimError, match="guards"):
            resolve_scalar("A", table)

    def test_an_ordinary_scalar_still_passes(self) -> None:
        """The control: gating the only door must not close it."""
        from linalg_rag.verification.schema import resolve_scalar
        from linalg_rag.verification.symbols import AlgebraicField, SymbolTable

        assert resolve_scalar("35/2", SymbolTable([], field=AlgebraicField.QQ)) is not None


class TestTheDeclaredFieldReadsTheSameWayEverywhere:
    def test_zz_abstains_on_eigenvalues_as_gf_does_on_arithmetic(self) -> None:
        """Two situations, one meaning: the instrument cannot work over the
        declared ring. One used to error and the other abstain, and ERROR
        outranks ABSTAINED under D3."""
        from linalg_rag.verification.eigen import check_diagonalisability
        from linalg_rag.verification.symbols import AlgebraicField

        verdict = check_diagonalisability(
            Matrix([[2, 0], [0, 3]]), claimed=True, field=AlgebraicField.ZZ, seconds=10.0
        )
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE
