"""Eigenvalues, eigenvectors, diagonalisability. All fixtures synthetic.

The rotation matrix appears repeatedly on purpose: it is diagonalisable over the
complex numbers and not over the reals, SymPy's default answers the first, and
the course asks the second. Most of these tests exist to pin that the declared
field decides the answer.
"""

from __future__ import annotations

import pytest
from sympy import I, Integer, Matrix, Rational, Symbol, sqrt

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.eigen import (
    check_characteristic_polynomial,
    check_diagonalisability,
    check_eigenvalues,
    check_eigenvectors,
    lies_in_field,
)
from linalg_rag.verification.symbols import AlgebraicField

SECONDS = 20.0
LAMBDA = Symbol("lambda")


def col(*entries: int) -> Matrix:
    return Matrix([[e] for e in entries])


# 90-degree rotation: eigenvalues +/- i, so diagonalisable over CC but not RR.
ROTATION = Matrix([[0, -1], [1, 0]])
# A defective matrix: one eigenvalue, not enough eigenvectors, over any field.
DEFECTIVE = Matrix([[1, 1], [0, 1]])
# Distinct rational eigenvalues 1 and 2.
SIMPLE = Matrix([[1, 0], [0, 2]])
# Irrational eigenvalues (3 +/- sqrt(5))/2: real, not rational.
IRRATIONAL = Matrix([[1, 1], [1, 2]])


class TestTheFieldDecides:
    def test_the_rotation_is_diagonalisable_over_the_complex_numbers(self) -> None:
        verdict = check_diagonalisability(
            ROTATION, claimed=True, field=AlgebraicField.CC, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_rotation_is_not_diagonalisable_over_the_reals(self) -> None:
        """SymPy's default says True. The course asks about the reals."""
        verdict = check_diagonalisability(
            ROTATION, claimed=False, field=AlgebraicField.RR, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_claiming_the_rotation_diagonalisable_over_the_reals_is_refuted(self) -> None:
        verdict = check_diagonalisability(
            ROTATION, claimed=True, field=AlgebraicField.RR, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "account for only" in verdict.detail

    def test_irrational_eigenvalues_diagonalise_over_the_reals(self) -> None:
        verdict = check_diagonalisability(
            IRRATIONAL, claimed=True, field=AlgebraicField.RR, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_but_not_over_the_rationals(self) -> None:
        """A real-only flag cannot see this: real, but not rational."""
        verdict = check_diagonalisability(
            IRRATIONAL, claimed=False, field=AlgebraicField.QQ, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_non_field_abstains_rather_than_erroring(self) -> None:
        """This asserted ERROR until the inconsistency showed: a claim over
        GF(p) abstains, and a claim over ZZ is the same situation --- the
        instrument cannot work over the declared ring, and the claim itself may
        be perfectly sound.

        ERROR was worse than a mislabel. It outranks ABSTAINED in
        `worst_outcome`, so one ZZ declaration made an otherwise sound step an
        error, and under D3 that governed the whole solution."""
        verdict = check_diagonalisability(
            SIMPLE, claimed=True, field=AlgebraicField.ZZ, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE
        assert "declare QQ, RR or CC" in verdict.detail


class TestDefective:
    def test_a_defective_matrix_is_not_diagonalisable_anywhere(self) -> None:
        for field in (AlgebraicField.QQ, AlgebraicField.RR, AlgebraicField.CC):
            verdict = check_diagonalisability(
                DEFECTIVE, claimed=False, field=field, seconds=SECONDS
            )
            assert verdict.outcome is VerificationOutcome.VERIFIED, field

    def test_claiming_otherwise_names_the_multiplicity_gap(self) -> None:
        verdict = check_diagonalisability(
            DEFECTIVE, claimed=True, field=AlgebraicField.CC, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "independent eigenvectors" in verdict.detail


class TestEigenvalues:
    def test_correct_eigenvalues_in_any_order(self) -> None:
        """Order is not part of the claim (D15)."""
        for claimed in (
            [(Integer(1), 1), (Integer(2), 1)],
            [(Integer(2), 1), (Integer(1), 1)],
        ):
            verdict = check_eigenvalues(
                SIMPLE, claimed=claimed, field=AlgebraicField.QQ, seconds=SECONDS
            )
            assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_multiplicity_is_refuted(self) -> None:
        verdict = check_eigenvalues(
            DEFECTIVE, claimed=[(Integer(1), 1)], field=AlgebraicField.QQ, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "multiplicity" in verdict.detail

    def test_the_correct_multiplicity_verifies(self) -> None:
        verdict = check_eigenvalues(
            DEFECTIVE, claimed=[(Integer(1), 2)], field=AlgebraicField.QQ, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_missing_eigenvalue_is_refuted(self) -> None:
        verdict = check_eigenvalues(
            SIMPLE, claimed=[(Integer(1), 1)], field=AlgebraicField.QQ, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "misses" in verdict.detail

    def test_an_invented_eigenvalue_is_refuted(self) -> None:
        verdict = check_eigenvalues(
            SIMPLE,
            claimed=[(Integer(1), 1), (Integer(2), 1), (Integer(3), 1)],
            field=AlgebraicField.QQ,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_surd_written_differently_still_matches(self) -> None:
        """(3 - sqrt(5))/2 however the student chose to write it."""
        claimed = [
            (Rational(3, 2) - sqrt(5) / 2, 1),
            ((3 + sqrt(5)) / 2, 1),
        ]
        verdict = check_eigenvalues(
            IRRATIONAL, claimed=claimed, field=AlgebraicField.RR, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_rotation_has_no_real_eigenvalues(self) -> None:
        verdict = check_eigenvalues(ROTATION, claimed=[], field=AlgebraicField.RR, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_rotation_has_two_complex_ones(self) -> None:
        verdict = check_eigenvalues(
            ROTATION, claimed=[(I, 1), (-I, 1)], field=AlgebraicField.CC, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestEigenvectors:
    def test_an_eigenvector_verifies(self) -> None:
        verdict = check_eigenvectors(SIMPLE, Integer(2), [col(0, 1)], seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_any_non_zero_multiple_is_the_same_answer(self) -> None:
        """Eigenvectors are fixed only up to scaling; no reference is consulted."""
        verdict = check_eigenvectors(SIMPLE, Integer(2), [col(0, -7)], seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_zero_vector_is_never_an_eigenvector(self) -> None:
        verdict = check_eigenvectors(SIMPLE, Integer(2), [col(0, 0)], seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "zero vector" in verdict.detail

    def test_a_vector_for_the_wrong_eigenvalue_is_refuted(self) -> None:
        verdict = check_eigenvectors(SIMPLE, Integer(2), [col(1, 0)], seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_mismatched_length_is_an_error(self) -> None:
        verdict = check_eigenvectors(SIMPLE, Integer(2), [col(1, 0, 0)], seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.ERROR


class TestCharacteristicPolynomial:
    def test_the_monic_convention_verifies(self) -> None:
        verdict = check_characteristic_polynomial(
            SIMPLE,
            claimed=(LAMBDA - 1) * (LAMBDA - 2),
            variable=LAMBDA,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_an_expanded_form_verifies_too(self) -> None:
        verdict = check_characteristic_polynomial(
            SIMPLE,
            claimed=LAMBDA**2 - 3 * LAMBDA + 2,
            variable=LAMBDA,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_other_sign_convention_verifies_on_an_odd_size(self) -> None:
        """det(A - xI) and det(xI - A) differ by a sign for odd n; both are taught."""
        matrix = Matrix([[2]])
        verdict = check_characteristic_polynomial(
            matrix, claimed=2 - LAMBDA, variable=LAMBDA, tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_polynomial_is_refuted(self) -> None:
        verdict = check_characteristic_polynomial(
            SIMPLE,
            claimed=LAMBDA**2 - 3 * LAMBDA + 5,
            variable=LAMBDA,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestParametricAbstention:
    def test_parametric_eigenvalues_abstain(self) -> None:
        k = Symbol("k", rational=True)
        verdict = check_eigenvalues(
            Matrix([[k, 0], [0, 1]]),
            claimed=[(k, 1), (Integer(1), 1)],
            field=AlgebraicField.QQ,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE

    def test_parametric_diagonalisability_abstains(self) -> None:
        """At k = 1 the multiplicity changes; SymPy answers generically."""
        k = Symbol("k", rational=True)
        verdict = check_diagonalisability(
            Matrix([[k, 0], [0, 1]]), claimed=True, field=AlgebraicField.QQ, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED


class TestAlgebraicEigenvalues:
    """Above 4x4, eigenvects() returns nested radicals SymPy cannot classify.

    The module used to abstain on every such matrix -- an over-abstention, which
    understates what the CAS can decide and would inflate the reported
    abstention rate. Roots now come from the characteristic polynomial, where
    root isolation decides reality exactly.
    """

    FIVE = Matrix([[i * j % 7 for j in range(5)] for i in range(5)])
    SIX = Matrix([[(i * j + i + j) % 5 for j in range(6)] for i in range(6)])

    def test_a_five_by_five_does_not_abstain(self) -> None:
        verdict = check_diagonalisability(
            self.FIVE, claimed=True, field=AlgebraicField.RR, seconds=SECONDS
        )
        assert verdict.outcome is not VerificationOutcome.ABSTAINED

    def test_a_six_by_six_does_not_abstain(self) -> None:
        verdict = check_diagonalisability(
            self.SIX, claimed=True, field=AlgebraicField.RR, seconds=SECONDS
        )
        assert verdict.outcome is not VerificationOutcome.ABSTAINED

    def test_irrational_algebraic_eigenvalues_are_not_rational(self) -> None:
        """CRootOf reports is_rational as unknown; an irreducible factor of
        degree >= 2 has no rational root, so the answer is decidable."""
        verdict = check_diagonalisability(
            self.SIX, claimed=False, field=AlgebraicField.QQ, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_rational_eigenvalue_is_still_found(self) -> None:
        """Claiming no rational eigenvalues is wrong: 0 is one."""
        verdict = check_eigenvalues(self.FIVE, claimed=[], field=AlgebraicField.QQ, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_repeated_root_still_needs_its_null_space(self) -> None:
        """The shortcut applies only to simple roots; defective matrices differ."""
        defective = Matrix([[1, 1, 0], [0, 1, 0], [0, 0, 2]])
        assert (
            check_diagonalisability(
                defective, claimed=False, field=AlgebraicField.QQ, seconds=SECONDS
            ).outcome
            is VerificationOutcome.VERIFIED
        )
        diagonalisable = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 2]])
        assert (
            check_diagonalisability(
                diagonalisable, claimed=True, field=AlgebraicField.QQ, seconds=SECONDS
            ).outcome
            is VerificationOutcome.VERIFIED
        )


class TestGeneratorAssumptions:
    """`charpoly` strips the assumptions off the symbol it is handed.

    Given `Symbol('t', rational=True)` it returns an expression in plain
    `Symbol('t')`, and SymPy treats those as different symbols -- so `t - t`
    does not cancel and a polynomial that matched exactly used to abstain.
    Declared symbols always carry a field assumption, so this was the normal
    case rather than a corner one.
    """

    def test_a_polynomial_in_a_declared_symbol_verifies(self) -> None:
        declared = Symbol("t", rational=True)
        verdict = check_characteristic_polynomial(
            SIMPLE,
            claimed=declared**2 - 3 * declared + 2,
            variable=declared,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_plain_symbol_still_works(self) -> None:
        plain = Symbol("t")
        verdict = check_characteristic_polynomial(
            SIMPLE,
            claimed=plain**2 - 3 * plain + 2,
            variable=plain,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_polynomial_in_a_declared_symbol_is_still_refuted(self) -> None:
        """The fix must not turn the check into one that accepts anything."""
        declared = Symbol("t", rational=True)
        verdict = check_characteristic_polynomial(
            SIMPLE,
            claimed=declared**2 - 3 * declared + 7,
            variable=declared,
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestLiesInFieldDirectly:
    """Exercised on its own, not only through the diagonalisability check.

    It encodes the CRootOf reasoning, which is the subtlest inference in the
    module, and a bug here would surface as an abstention rather than as a wrong
    answer -- the kind that reads as a limit of symbolic verification.
    """

    def test_the_complex_field_admits_everything(self) -> None:
        for value in (Integer(2), Rational(1, 3), sqrt(5), I):
            assert lies_in_field(value, AlgebraicField.CC) is True

    def test_the_reals_exclude_the_imaginary_unit(self) -> None:
        assert lies_in_field(I, AlgebraicField.RR) is False
        assert lies_in_field(sqrt(5), AlgebraicField.RR) is True

    def test_the_rationals_exclude_a_surd(self) -> None:
        assert lies_in_field(sqrt(5), AlgebraicField.QQ) is False
        assert lies_in_field(Rational(3, 2), AlgebraicField.QQ) is True

    def test_an_algebraic_root_is_decided_rather_than_unknown(self) -> None:
        """CRootOf reports is_rational as unknown; an irreducible factor of
        degree at least two has no rational root, so the answer is decidable."""
        from sympy import Poly, Symbol

        root = Poly(Symbol("x") ** 5 - Symbol("x") - 1, Symbol("x")).all_roots()[0]
        assert lies_in_field(root, AlgebraicField.RR) is True
        assert lies_in_field(root, AlgebraicField.QQ) is False

    def test_a_non_field_raises_rather_than_guessing(self) -> None:
        """`UnsupportedFieldError`, the same exception the GF(p) refusal raises,
        so the two read alike at every level rather than one erroring and one
        abstaining for the same reason."""
        from linalg_rag.verification.symbols import UnsupportedFieldError

        with pytest.raises(UnsupportedFieldError, match="declare QQ, RR or CC"):
            lies_in_field(Integer(1), AlgebraicField.ZZ)
