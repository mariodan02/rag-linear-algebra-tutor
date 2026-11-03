"""The claim that says "these values and no others", and what it refuses.

The defect that produced this kind: "dire per quali valori di h ..." had no
representation, so the only formalisation the grammar allowed substituted each
value found and asserted it separately. Every such claim is true, and a solution
finding one root of two would verify on its single true claim --- a VERIFIED
covering half the question, through a gap in the grammar rather than through any
check being wrong. Latent rather than live: D48's emission subset excludes
`MEMBERSHIP` too, so no generator could reach it yet.

`test_an_incomplete_answer_is_refuted` is the test that would have caught it and
is the reason this file exists. The rest guard the ways a set comparison can go
wrong quietly: equal values written differently, an undecidable comparison
defaulting to unequal, and a condition whose solution is not a finite set.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from sympy import Integer, Rational, Symbol, exp, sin

from linalg_rag.types import (
    AbstentionReason,
    ClaimKind,
    ClaimSyntax,
    FormalClaim,
    VerificationOutcome,
    VerificationResult,
)
from linalg_rag.verification.dispatch import Budgets, supported_claim_kinds, verify_claim
from linalg_rag.verification.parameters import check_parameter_values
from linalg_rag.verification.schema import ANSWER_OPERAND, ClaimEnvelope, Operand
from linalg_rag.verification.symbols import AlgebraicField, SymbolDeclaration, SymbolType

SECONDS = 15.0
BUDGETS = Budgets(seconds=SECONDS, max_entries=1024, tolerance=None)
H = Symbol("h", real=True)


def check(vanishing: list, claimed: list, field: AlgebraicField = AlgebraicField.RR):
    return check_parameter_values(
        vanishing, parameter=H, claimed=claimed, field=field, seconds=SECONDS
    )


class TestTheDefectItself:
    """The whole point: an answer that is right as far as it goes is not right."""

    def test_an_incomplete_answer_is_refuted(self) -> None:
        """`h(h + 4/3) = 0` holds for 0 and -4/3. Claiming only 0 is the case the
        old formalisation scored VERIFIED, because it asserted `u(0) in V(0)`
        and nothing else."""
        verdict = check([H * (H + Rational(4, 3))], [Integer(0)])
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "incomplete" in verdict.detail

    def test_the_complete_answer_verifies(self) -> None:
        verdict = check([H * (H + Rational(4, 3))], [Integer(0), Rational(-4, 3)])
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_order_does_not_matter(self) -> None:
        """The answer is a set. `{0, -4/3}` and `{-4/3, 0}` are the same answer,
        and refuting one of them would score a correct solution wrong for how it
        was written down."""
        verdict = check([H * (H + Rational(4, 3))], [Rational(-4, 3), Integer(0)])
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_value_repeated_is_the_same_set(self) -> None:
        """No multiplicity here, unlike eigenvalues: a value either satisfies the
        condition or it does not."""
        verdict = check([H * (H + 1)], [Integer(0), Integer(-1), Integer(0)])
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestTheOtherDirection:
    def test_a_value_that_does_not_solve_is_refuted(self) -> None:
        verdict = check([H * (H + 1)], [Integer(0), Integer(-1), Integer(5)])
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "does not hold" in verdict.detail

    def test_both_failures_at_once_are_reported_together(self) -> None:
        verdict = check([H * (H + 1)], [Integer(5)])
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "omits" in verdict.detail and "adds" in verdict.detail

    def test_an_empty_claim_against_a_solvable_condition_is_refuted(self) -> None:
        """ "No value works" is a real answer and a wrong one here."""
        verdict = check([H - 2], [])
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_an_empty_claim_against_an_unsatisfiable_condition_verifies(self) -> None:
        verdict = check([H**2 + 1], [])
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestEqualityIsDecidedNotRead:
    def test_the_same_value_written_differently_still_matches(self) -> None:
        """`-4/3` and `-(8/6)` are one value and two trees. Membership by `in`
        over a list would call the second answer incomplete."""
        verdict = check([H * (H + Rational(4, 3))], [Integer(0), -Rational(8, 6)])
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_an_unsimplified_claim_still_matches(self) -> None:
        verdict = check([H - 2], [Integer(8) / Integer(4)])
        assert verdict.outcome is VerificationOutcome.VERIFIED


class TestSeveralConditionsAtOnce:
    def test_the_answer_is_the_intersection(self) -> None:
        """Every expression must vanish simultaneously, so a value solving only
        one of them is not a solution."""
        verdict = check([H * (H - 1), H * (H - 2)], [Integer(0)])
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_a_value_solving_only_one_condition_is_refuted(self) -> None:
        verdict = check([H * (H - 1), H * (H - 2)], [Integer(0), Integer(1)])
        assert verdict.outcome is VerificationOutcome.REFUTED


class TestWhatItRefusesToDecide:
    """Every refusal here abstains. None of them may refute: a claim the CAS
    cannot decide is not a claim that is false (D2)."""

    def test_a_second_free_symbol_abstains(self) -> None:
        """With `k` left in, "the values of h" is a family, not a set."""
        verdict = check([H * Symbol("k", real=True) - 1], [Integer(1)])
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE
        assert "k" in verdict.detail

    def test_an_infinite_solution_set_abstains(self) -> None:
        """`0 = 0` holds everywhere. There is no listed answer to compare against
        and calling the claim wrong would be inventing a verdict."""
        verdict = check([Integer(0)], [Integer(1)])
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE

    def test_a_transcendental_condition_abstains_rather_than_refutes(self) -> None:
        """`solveset` returns a ConditionSet or an infinite family here. The
        outcome that must never appear is REFUTED."""
        verdict = check([sin(H) - Rational(1, 3)], [Integer(0)])
        assert verdict.outcome in {
            VerificationOutcome.ABSTAINED,
            VerificationOutcome.ERROR,
        }

    def test_an_unsupported_field_abstains(self) -> None:
        """ZZ is refused rather than solved over the rationals: an integer-only
        sweep is a different question, and answering it as if it were the
        rational one would be silent."""
        verdict = check([H * (H + 1)], [Integer(0), Integer(-1)], field=AlgebraicField.ZZ)
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert "ZZ" in verdict.detail

    def test_no_condition_at_all_is_an_error(self) -> None:
        """Not an abstention: a claim with nothing to satisfy is malformed, and
        every value satisfies it vacuously."""
        verdict = check([], [Integer(0)])
        assert verdict.outcome is VerificationOutcome.ERROR


class TestTheFieldIsHonoured:
    def test_an_irrational_root_is_absent_over_the_rationals(self) -> None:
        """`h^2 = 2` has no rational solution, so the empty claim is right over
        QQ and wrong over RR. A check that ignored the declared field would
        answer one of the two questions without saying which."""
        assert check([H**2 - 2], [], AlgebraicField.QQ).outcome is VerificationOutcome.VERIFIED
        assert check([H**2 - 2], [], AlgebraicField.RR).outcome is VerificationOutcome.REFUTED

    def test_a_complex_root_is_absent_over_the_reals(self) -> None:
        assert check([H**2 + 1], [], AlgebraicField.RR).outcome is VerificationOutcome.VERIFIED
        assert check([H**2 + 1], [], AlgebraicField.CC).outcome is VerificationOutcome.REFUTED


class TestItNeverRaises:
    """A check that raises produces no verdict at all, which under D3 is worse
    than any verdict it might have produced."""

    def test_an_exotic_condition_still_returns_a_verdict(self) -> None:
        verdict = check([exp(H) + H**H], [Integer(1)])
        assert verdict.outcome in set(VerificationOutcome)


class TestThroughTheEnvelope:
    """The wiring, end to end: schema, symbol table, dispatch, verdict.

    Checking the function alone would leave the claim unreachable --- the shape
    table could omit an operand, or the handler could be missing from `HANDLERS`,
    and the kind would validate and then abstain as unsupported.
    """

    def envelope(self, **operands: object) -> ClaimEnvelope:
        return ClaimEnvelope(
            kind=ClaimKind.PARAMETER_VALUES,
            field=AlgebraicField.RR,
            symbols=(SymbolDeclaration(name="h", type=SymbolType.SCALAR),),
            **operands,  # type: ignore[arg-type]
        )

    def test_a_complete_answer_verifies_through_dispatch(self) -> None:
        verdict = verify_claim(
            self.envelope(parameter="h", vanishing=("h*(h + 4/3)",), parameter_set=("0", "-4/3")),
            BUDGETS,
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_an_incomplete_answer_is_refuted_through_dispatch(self) -> None:
        verdict = verify_claim(
            self.envelope(parameter="h", vanishing=("h*(h + 4/3)",), parameter_set=("0",)),
            BUDGETS,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_an_undeclared_parameter_abstains(self) -> None:
        """The closed namespace applies here as everywhere: a symbol nobody
        declared is not silently created (D14)."""
        verdict = verify_claim(
            self.envelope(parameter="q", vanishing=("h - 1",), parameter_set=("1",)),
            BUDGETS,
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED

    def test_a_parameter_that_is_not_a_symbol_abstains(self) -> None:
        """`parameter` names the thing to solve for. A number there is a
        malformed claim, and solving for it would raise inside SymPy and surface
        as ERROR --- which outranks ABSTAINED under D3 and would govern the step.
        """
        verdict = verify_claim(
            self.envelope(parameter="2", vanishing=("h - 1",), parameter_set=("1",)),
            BUDGETS,
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE

    def test_the_kind_is_registered_as_supported(self) -> None:
        assert ClaimKind.PARAMETER_VALUES in supported_claim_kinds()

    def test_the_answer_operand_is_the_set_of_values(self) -> None:
        """D28: the operand carrying the asserted answer is declared, not
        inferred. Here it is the set, never the condition it satisfies."""
        assert ANSWER_OPERAND[ClaimKind.PARAMETER_VALUES] is Operand.PARAMETER_SET

    def test_a_claim_missing_the_set_is_refused_at_construction(self) -> None:
        with pytest.raises(ValidationError):
            self.envelope(parameter="h", vanishing=("h - 1",))


class TestTheParameterMayBeOmittedWhenThereIsNoChoice:
    """D57 as amended: nothing is guessed where nothing can be chosen.

    Measured, not hypothetical --- the emission probe has seen this model name
    `vanishing` and `parameter_set` correctly and leave `parameter` out in every
    run since the kind was documented, and the schema threw the claim away.
    """

    def _verify(self, payload: dict[str, object]) -> VerificationResult:
        from linalg_rag.verification.schema import ClaimEnvelope
        from linalg_rag.verification.sympy_tool import SympyVerifier

        envelope = ClaimEnvelope.model_validate(payload)
        claim = FormalClaim(
            claim_id="p",
            kind=envelope.kind,
            expression=envelope.model_dump_json(exclude_none=True),
            syntax=ClaimSyntax.CLAIM_JSON,
        )
        return SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024).verify(claim)

    def _payload(self, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "kind": "parameter_values",
            "field": "QQ",
            "symbols": [{"name": "k", "type": "scalar"}],
            "vanishing": ["-(k-1)**2*(k+1)"],
            "parameter_set": ["1", "-1"],
        }
        return {**base, **overrides}

    def test_one_symbol_in_the_conditions_is_the_parameter(self) -> None:
        assert self._verify(self._payload()).outcome is VerificationOutcome.VERIFIED

    def test_declaring_it_explicitly_still_works_and_agrees(self) -> None:
        """The operand is not deprecated: it stays the documented way, and the
        tolerance is a safety net rather than an invitation."""
        assert self._verify(self._payload(parameter="k")).outcome is VerificationOutcome.VERIFIED

    def test_two_symbols_abstain_rather_than_pick_one(self) -> None:
        """D57's objection, left standing exactly where it bites: with a choice
        available, choosing would decide which question is being answered."""
        verdict = self._verify(
            self._payload(
                symbols=[{"name": "h", "type": "scalar"}, {"name": "a", "type": "scalar"}],
                vanishing=["h**2 - a"],
                parameter_set=["2"],
            )
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert "exactly one symbol" in verdict.detail

    def test_an_incomplete_answer_is_still_refuted_without_the_operand(self) -> None:
        """The completeness the kind exists to assert does not depend on how the
        parameter arrived."""
        verdict = self._verify(self._payload(parameter_set=["1"]))
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "incomplete" in verdict.detail

    def test_an_operand_the_kind_does_not_take_is_still_surplus(self) -> None:
        """Optional is not the same as unchecked: the surplus rule is what
        catches a claim describing something else."""
        from pydantic import ValidationError

        from linalg_rag.verification.schema import ClaimEnvelope

        with pytest.raises(ValidationError, match="does not take"):
            ClaimEnvelope.model_validate(self._payload(matrix=[["1"]]))
