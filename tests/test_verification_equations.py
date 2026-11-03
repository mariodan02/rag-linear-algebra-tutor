"""Equation equivalence, and the line between abstaining and refuting.

This kind exists because `EQUALITY` reads a step of solving as an identity.
"8z = 88" is false as an identity and the CAS said so --- abstaining on 89 GAL
claims and, on `h**2 = -1`, **refuting a correct step**. What is pinned here is
mostly the conservatism: a kind added to remove false refutations that produced
its own would be worse than the abstentions it replaced.
"""

from __future__ import annotations

import json
from typing import ClassVar

import pytest
from sympy import Symbol, sympify

from linalg_rag.types import AbstentionReason, ClaimKind, ClaimSyntax, FormalClaim
from linalg_rag.types import VerificationOutcome as Outcome
from linalg_rag.verification.equations import check_equation_equivalence
from linalg_rag.verification.sympy_tool import SympyVerifier

SECONDS = 10.0


def eq(left: str, right: str) -> tuple:  # type: ignore[type-arg]
    return (sympify(left), sympify(right))


def check(first: tuple, second: tuple, name: str = "x"):  # type: ignore[type-arg,no-untyped-def]
    return check_equation_equivalence(first, second, [Symbol(name)], seconds=SECONDS)


class TestTheCaseItWasBuiltFor:
    def test_a_step_of_solving_verifies_without_solving(self) -> None:
        """`8z = 88` and `z = 11` differ by a factor of 8. No solver runs, and
        nothing depends on one being able to."""
        verdict = check(eq("8*z", "88"), eq("z", "11"), name="z")
        assert verdict.outcome is Outcome.VERIFIED
        assert "constant factor" in (verdict.detail or "")

    def test_the_false_refutation_from_the_gal_run_now_verifies(self) -> None:
        """`h**2 = -1` was refuted in the 2026-09-06 GAL run, as an identity,
        and the step was correct: the determinant vanishes exactly there. Stated
        as the equivalence it is, it verifies."""
        verdict = check(eq("h**2 + 1", "0"), eq("h**2", "-1"), name="h")
        assert verdict.outcome is Outcome.VERIFIED


class TestItStillRefutesWhatIsActuallyWrong:
    def test_a_wrong_solution_is_refuted(self) -> None:
        verdict = check(eq("2*x", "4"), eq("x", "3"))
        assert verdict.outcome is Outcome.REFUTED

    def test_losing_a_solution_is_refuted(self) -> None:
        """Dividing `x**2 = x` by `x` drops the root at zero. It is the classic
        error of the step this kind checks, and a kind that missed it would be
        certifying the mistake it was built to see."""
        verdict = check(eq("x**2", "x"), eq("x", "1"))
        assert verdict.outcome is Outcome.REFUTED
        assert "{0, 1}" in (verdict.detail or "")


class TestWhereItRefusesToCommit:
    """The conservatism, which is the whole design.

    A kind introduced to remove false refutations must not manufacture its own,
    so it commits only from an explicit finite solution set and abstains from
    everything else.
    """

    def test_an_unsolved_equation_abstains_rather_than_refuting(self) -> None:
        """When `solveset` cannot solve it returns a `ConditionSet`, and "the
        answers differ" cannot then be told from "the solver could not
        follow"."""
        verdict = check(eq("cos(x) + x**5 - log(x)", "0"), eq("x", "1"))
        assert verdict.outcome is Outcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE

    def test_a_vacuous_second_equation_abstains(self) -> None:
        """`0 = 0` constrains nothing, so every equation is 'equivalent' to it
        and the check would pass for any step at all."""
        verdict = check(eq("x", "5"), eq("0", "0"))
        assert verdict.outcome is Outcome.ABSTAINED


XYZ = [Symbol("x"), Symbol("y"), Symbol("z")]


class TestInSeveralUnknowns:
    """D134. One equation in several unknowns has a family of solutions, so only
    one rule decides it: proportional residuals verify. Nothing refutes, because
    two different equations may be a correct step of substitution."""

    def test_the_step_that_found_the_gap_verifies(self) -> None:
        # gal-p012-b, GPT-5.2: "Dalla prima equazione x-y+z=0 si ricava z=y-x."
        verdict = check_equation_equivalence(
            eq("x - y + z", "0"), eq("z", "y - x"), XYZ, seconds=SECONDS
        )
        assert verdict.outcome is Outcome.VERIFIED

    def test_a_scaled_equation_verifies(self) -> None:
        verdict = check_equation_equivalence(
            eq("2*x + 4*y", "10"), eq("x + 2*y", "5"), XYZ[:2], seconds=SECONDS
        )
        assert verdict.outcome is Outcome.VERIFIED

    def test_a_step_of_substitution_abstains_rather_than_refutes(self) -> None:
        # gal-p001-c, Nemotron: x2 = -3 - x3 substituted into the first equation.
        # Refuted by the rule this replaced; the step is correct.
        verdict = check_equation_equivalence(
            eq("x1 + 2*x2 + 2*x3", "1"),
            eq("x1 - 6", "1"),
            [Symbol("x1"), Symbol("x2"), Symbol("x3")],
            seconds=SECONDS,
        )
        assert verdict.outcome is Outcome.ABSTAINED
        assert "substitution" in verdict.detail

    def test_a_wrong_rearrangement_abstains_too(self) -> None:
        # z = x - y is a sign slip, but not proportional looks the same as a
        # substitution: the price of never refuting a true step.
        verdict = check_equation_equivalence(
            eq("x - y + z", "0"), eq("z", "x - y"), XYZ, seconds=SECONDS
        )
        assert verdict.outcome is Outcome.ABSTAINED

    def test_no_unknown_at_all_is_equality_s_question(self) -> None:
        verdict = check_equation_equivalence(eq("1", "1"), eq("2", "2"), [], seconds=SECONDS)
        assert verdict.outcome is Outcome.ABSTAINED


class TestThroughTheEnvelope:
    def verify(self, payload: dict):  # type: ignore[no-untyped-def,type-arg]
        verifier = SympyVerifier(tolerance=None, seconds=SECONDS, max_entries=1024)
        return verifier.verify(
            FormalClaim(
                claim_id="c1",
                kind=ClaimKind.EQUATION_EQUIVALENCE,
                syntax=ClaimSyntax.CLAIM_JSON,
                expression=json.dumps(payload),
            )
        )

    BASE: ClassVar[dict[str, object]] = {
        "kind": "equation_equivalence",
        "field": "QQ",
        "symbols": [{"name": "z", "type": "scalar"}],
    }

    def test_the_same_equation_twice_is_refused_at_construction(self) -> None:
        """D60's rule, on the one operand that holds both sides. Two identical
        equations are trivially equivalent, so the claim cannot fail and would
        report VERIFIED for a step nothing checked --- worse than a wrong-kind
        refutation, which is at least visible."""
        result = self.verify({**self.BASE, "equations": [["8*z", "88"], ["8*z", "88"]]})
        assert result.outcome is Outcome.ABSTAINED

    def test_the_claim_gpt_5_2_wrote_verifies_end_to_end(self) -> None:
        """gal-p012-b, run 57e20dd00ce5, step 5, verbatim: it abstained as
        `unsupported_claim_kind` before D134."""
        result = self.verify(
            {
                "kind": "equation_equivalence",
                "field": "RR",
                "symbols": [{"name": n, "type": "scalar"} for n in ("x", "y", "z")],
                "equations": [["x - y + z", "0"], ["z", "y - x"]],
            }
        )
        assert result.outcome is Outcome.VERIFIED

    def test_three_equations_abstain_rather_than_taking_the_first_two(self) -> None:
        result = self.verify({**self.BASE, "equations": [["z", "1"], ["z", "2"], ["z", "3"]]})
        assert result.outcome is Outcome.ABSTAINED
        assert "exactly two" in (result.detail or "")

    def test_an_undeclared_name_still_abstains(self) -> None:
        """The D14 guard is not weakened by a new kind: a leaf may only use names
        the claim declared."""
        result = self.verify({**self.BASE, "equations": [["8*q", "88"], ["q", "11"]]})
        assert result.outcome is Outcome.ABSTAINED

    @pytest.mark.parametrize(
        ("equations", "expected"),
        [
            ([["8*z", "88"], ["z", "11"]], Outcome.VERIFIED),
            ([["8*z", "88"], ["z", "12"]], Outcome.REFUTED),
        ],
    )
    def test_the_two_decided_outcomes_reach_the_caller(self, equations, expected) -> None:  # type: ignore[no-untyped-def]
        assert self.verify({**self.BASE, "equations": equations}).outcome is expected
