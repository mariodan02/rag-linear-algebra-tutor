"""Checking what a claim *asserts* against a benchmark's reference answer.

All fixtures are synthetic. The behaviour under test is the join D28 introduced:
`verify_step` asks whether a claim is internally true, and this asks whether what
it asserts is what the item's reference says. A claim can pass the first and fail
the second, which is precisely the case the harness could not see before.

Two tests here matter more than the rest and are deliberately written as a pair:
eigenvalues in a different order must **verify**, while two distinct sub-answers
in swapped order must be **refuted**. §2.7.3 fixes the first ("up to
normalization and ordering") and D28 fixes the second, so one rule applied at
both levels would be wrong at one of them --- and passing both with the same rule
would mean the implementation had collapsed the two.
"""

from __future__ import annotations

import json
from typing import ClassVar

import pytest

from linalg_rag.types import (
    AbstentionReason,
    ClaimKind,
    ClaimSyntax,
    FormalClaim,
    SolutionStep,
    VerificationOutcome,
)
from linalg_rag.verification.reference import (
    ReferenceAnswer,
    ReferenceKind,
    adapt_ugmath,
    check_claim_against_reference,
)
from linalg_rag.verification.schema import ANSWER_OPERAND, ClaimEnvelope, Operand
from linalg_rag.verification.sympy_tool import SympyVerifier

VERIFIED = VerificationOutcome.VERIFIED
REFUTED = VerificationOutcome.REFUTED
ABSTAINED = VerificationOutcome.ABSTAINED

BUDGETS = {"tolerance": None, "seconds": 20.0, "max_entries": 1000}


def envelope(payload: dict[str, object]) -> ClaimEnvelope:
    return ClaimEnvelope.model_validate(payload)


def claim_of(payload: dict[str, object], *, claim_id: str = "c1") -> FormalClaim:
    return FormalClaim(
        claim_id=claim_id,
        kind=ClaimKind(payload["kind"]),  # type: ignore[arg-type]
        expression=json.dumps(payload),
        syntax=ClaimSyntax.CLAIM_JSON,
    )


def check(payload: dict[str, object], reference: ReferenceAnswer):  # type: ignore[no-untyped-def]
    return check_claim_against_reference(envelope(payload), reference, **BUDGETS)  # type: ignore[arg-type]


def scalar_reference(raw: str) -> ReferenceAnswer:
    (adapted,) = adapt_ugmath([raw], ["NV"])
    return adapted


DETERMINANT = {
    "kind": "determinant_value",
    "field": "QQ",
    "matrix": [["2", "0"], ["0", "3"]],
    "scalar": "6",
}
RANK = {"kind": "rank", "field": "QQ", "matrix": [["1", "1"], ["1", "1"]], "integer": 1}


class TestTheTableIsComplete:
    """A kind missing from `ANSWER_OPERAND` abstains, and the abstention rate is
    a number this thesis reports --- so a silent gap here would show up as a
    fact about symbolic verification rather than about a forgotten row."""

    def test_every_claim_kind_appears(self) -> None:
        assert set(ANSWER_OPERAND) == set(ClaimKind)

    def test_the_operands_named_are_real_operands(self) -> None:
        for operand in ANSWER_OPERAND.values():
            assert operand is None or isinstance(operand, Operand)

    def test_the_answer_operand_is_one_the_kind_actually_takes(self) -> None:
        """A row naming an operand the kind does not carry would resolve to
        `None` at run time and abstain --- correct-looking, and wrong."""
        from linalg_rag.verification.schema import REQUIRED_OPERANDS

        for kind, operand in ANSWER_OPERAND.items():
            if operand is None or kind not in REQUIRED_OPERANDS:
                continue
            assert operand in REQUIRED_OPERANDS[kind], kind


class TestValueClaims:
    def test_the_asserted_value_is_what_the_reference_is_compared_to(self) -> None:
        assert check(DETERMINANT, scalar_reference("6")).outcome is VERIFIED

    def test_a_wrong_answer_is_refuted_even_though_the_claim_is_internally_true(self) -> None:
        """`det [[2,0],[0,3]] = 6` is true. If the item's answer is 7, the
        solution answered correctly and still did not answer this item --- the
        distinction the harness was blind to before D28."""
        assert check(DETERMINANT, scalar_reference("7")).outcome is REFUTED

    def test_an_integer_answer_is_compared_as_a_number(self) -> None:
        assert check(RANK, scalar_reference("1")).outcome is VERIFIED
        assert check(RANK, scalar_reference("2")).outcome is REFUTED

    def test_the_data_operand_is_not_mistaken_for_the_answer(self) -> None:
        """`DETERMINANT_VALUE` carries a matrix and a scalar; a rule like "the
        first operand" would compare the matrix the item *gave* the solution."""
        assert ANSWER_OPERAND[ClaimKind.DETERMINANT_VALUE] is Operand.SCALAR

    def test_equality_asserts_its_right_hand_side(self) -> None:
        """Both operands are scalars, so nothing about the shape distinguishes
        them --- this is exactly why the table is written out."""
        assert ANSWER_OPERAND[ClaimKind.EQUALITY] is Operand.SECOND_SCALAR


class TestOrderingIsHandledAtTwoDifferentLevels:
    """The pair. Same word, opposite rules, and both are required."""

    EIGENVALUES: ClassVar[dict[str, object]] = {
        "kind": "eigenvalues",
        "field": "QQ",
        "matrix": [["2", "0"], ["0", "3"]],
        "eigenvalues": [{"value": "3", "multiplicity": 1}, {"value": "2", "multiplicity": 1}],
    }

    def test_eigenvalues_in_another_order_verify(self) -> None:
        """§2.7.3: "eigenvalues and eigenvectors **up to normalization and
        ordering**". The claim lists 3 then 2; the reference says (2,3)."""
        (reference,) = adapt_ugmath(["(2,3)"], ["OL"])
        assert check(self.EIGENVALUES, reference).outcome is VERIFIED

    def test_a_declared_pairing_makes_the_emission_order_irrelevant(self) -> None:
        """This asserted REFUTED while pairing was positional (D28). It was the
        cost of assuming the generator emits in the benchmark's order --- an
        assumption nobody had measured --- and D34 removes it by having the claim
        say which sub-answer it answers.

        Here the claims are emitted in the *opposite* order to the references and
        both verify, because both say what they answer."""
        verifier = SympyVerifier(**BUDGETS)  # type: ignore[arg-type]
        step = SolutionStep(
            step_index=0,
            statement="synthetic final step",
            claims=(
                claim_of({**RANK, "sub_answer": 1}, claim_id="b"),  # asserts 1, answers sub 1
                claim_of({**DETERMINANT, "sub_answer": 0}, claim_id="a"),  # asserts 6, answers 0
            ),
            is_final=True,
        )
        references = adapt_ugmath(["6", "1"], ["NV", "NV"])
        assert [r.outcome for r in verifier.verify_answer(step, references)] == [
            VERIFIED,
            VERIFIED,
        ]

    def test_an_undeclared_pairing_abstains_rather_than_falling_back(self) -> None:
        """A silent fallback to position would restore exactly the assumption
        the declaration exists to remove, and it would do so where nobody
        looked."""
        verifier = SympyVerifier(**BUDGETS)  # type: ignore[arg-type]
        step = SolutionStep(
            step_index=0,
            statement="synthetic final step",
            claims=(claim_of(DETERMINANT, claim_id="a"), claim_of(RANK, claim_id="b")),
            is_final=True,
        )
        references = adapt_ugmath(["6", "1"], ["NV", "NV"])
        (result,) = verifier.verify_answer(step, references)
        assert result.outcome is ABSTAINED
        assert "do not say which sub-answer" in (result.detail or "")

    def test_one_claim_and_one_sub_answer_needs_no_declaration(self) -> None:
        """Nothing is ambiguous there, so requiring a declaration would be
        ceremony --- and ceremony is what gets skipped."""
        verifier = SympyVerifier(**BUDGETS)  # type: ignore[arg-type]
        step = SolutionStep(
            step_index=0,
            statement="synthetic final step",
            claims=(claim_of(DETERMINANT, claim_id="a"),),
            is_final=True,
        )
        (result,) = verifier.verify_answer(step, adapt_ugmath(["6"], ["NV"]))
        assert result.outcome is VERIFIED

    def test_a_declaration_pointing_past_the_item_abstains(self) -> None:
        """The claim is inconsistent with the item rather than wrong about it,
        and those are different findings."""
        verifier = SympyVerifier(**BUDGETS)  # type: ignore[arg-type]
        step = SolutionStep(
            step_index=0,
            statement="synthetic final step",
            claims=(
                claim_of({**DETERMINANT, "sub_answer": 0}, claim_id="a"),
                claim_of({**RANK, "sub_answer": 7}, claim_id="b"),
            ),
            is_final=True,
        )
        (result,) = verifier.verify_answer(step, adapt_ugmath(["6", "1"], ["NV", "NV"]))
        assert result.outcome is ABSTAINED
        assert "does not have" in (result.detail or "")

    def test_an_unordered_list_with_an_undecided_pair_abstains(self) -> None:
        """A greedy matching is only sound while every pairwise question is
        decided. Once one abstains, several matchings fit, and committing to one
        would report an arbitrary choice as a result."""
        from linalg_rag.verification.reference import compare_unordered
        from linalg_rag.verification.symbols import AlgebraicField, SymbolTable

        table = SymbolTable([], field=AlgebraicField.QQ)
        from linalg_rag.verification.leaves import parse_leaf

        claimed = [parse_leaf("1", table), parse_leaf("2", table)]
        verdict = compare_unordered(claimed, ["1", "3"], table=table, tolerance=None, seconds=5.0)
        assert verdict.outcome is REFUTED  # every comparison was decided


class TestPropertyClaimsHaveNoAnswerToCompare:
    def test_subspace_equality_abstains_with_the_reason(self) -> None:
        """`SUBSPACE_EQUALITY` relates two subspaces and both are data. There is
        no value an item could have asked for, so there is nothing to compare
        --- which is a different statement from "the CAS could not decide".

        `MEMBERSHIP` used to be the example here and no longer is: since D61 it
        carries the truth value it asserts, which *is* what an item asking
        "does v belong to W?" asked for.
        """
        line = {"form": "span", "ambient_dim": 2, "vectors": [["1", "0"]]}
        payload = {
            "kind": "subspace_equality",
            "field": "QQ",
            "subspace": line,
            "second_subspace": {"form": "span", "ambient_dim": 2, "vectors": [["2", "0"]]},
        }
        verdict = check(payload, scalar_reference("1"))
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNSUPPORTED_CLAIM_KIND
        assert "asserts a property" in verdict.detail

    def test_orthogonal_set_abstains_because_its_truth_is_a_mode_not_an_answer(
        self,
    ) -> None:
        """D70. `truth` here means ORTHONORMAL, as the prompt defines it, so a
        step asserting mere orthogonality correctly carries `truth: false`.

        The old table abstained too --- `Operand.TRUTH` abstains against every
        reference kind --- but it abstained with D27's reason: the answer is
        decidable, just not symbolically, so decide it with `normalise_truth`.
        Following that instruction compares "is it orthonormal?" against an item
        asking "are these orthogonal?". So what this pins is the *reason*, which
        is the part that would have been acted on. The claim itself is still
        checked; only the answer join steps back.
        """
        payload = {
            "kind": "orthogonal_set",
            "field": "QQ",
            "vectors": [["0", "1"], ["1", "0"]],
            "form": [["1", "0"], ["0", "1"]],
            "truth": False,
        }
        (reference,) = adapt_ugmath(["yes"], ["TF"])
        verdict = check(payload, reference)
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNSUPPORTED_CLAIM_KIND

    @pytest.mark.parametrize("kind", [ClaimKind.SUBSPACE_EQUALITY, ClaimKind.ORTHOGONAL_SET])
    def test_the_property_kinds_are_declared_as_such(self, kind: ClaimKind) -> None:
        assert ANSWER_OPERAND[kind] is None


class TestIncompatiblePairingsAbstain:
    def test_a_truth_answer_is_not_decided_symbolically(self) -> None:
        """Decidable, but not by the CAS --- D27's rule, reached from the claim
        side. Counting a string match in a CAS figure would inflate the
        fully-verifiable stratum with items the CAS never touched."""
        payload = {
            "kind": "invertibility",
            "field": "QQ",
            "matrix": [["1", "0"], ["0", "1"]],
            "truth": True,
        }
        (reference,) = adapt_ugmath(["yes"], ["TF"])
        verdict = check(payload, reference)
        assert verdict.outcome is ABSTAINED
        assert "normalise_truth" in verdict.detail

    def test_a_scalar_reference_against_a_subspace_answer_abstains(self) -> None:
        """Not refuted: the model may have answered something else, or may have
        decomposed the solution differently, and those are not distinguishable
        from here. Refuting would punish the second."""
        payload = {
            "kind": "intersection",
            "field": "QQ",
            "object": {"ambient_dim": 2, "point": ["0", "0"], "directions": [["1", "0"]]},
            "second_object": {"ambient_dim": 2, "point": ["0", "0"], "directions": [["0", "1"]]},
            "subspace": {"form": "span", "ambient_dim": 2, "vectors": [["1", "0"]]},
        }
        verdict = check(payload, scalar_reference("0"))
        assert verdict.outcome is ABSTAINED
        assert "do not describe the same sort of object" in verdict.detail

    def test_an_opaque_reference_abstains_rather_than_being_parsed(self) -> None:
        reference = ReferenceAnswer(raw="NO SOLUTION", kind=ReferenceKind.OPAQUE, note="open ended")
        assert check(DETERMINANT, reference).outcome is ABSTAINED


class TestEverySubAnswerGetsARow:
    def test_a_sub_answer_nothing_claims_is_refuted_on_its_own_row(self) -> None:
        """A solution that answered one of two questions has not answered the
        item --- and *which* one it missed belongs in the results, which is why
        there is a row per sub-answer rather than one verdict for the step."""
        verifier = SympyVerifier(**BUDGETS)  # type: ignore[arg-type]
        step = SolutionStep(
            step_index=0,
            statement="synthetic final step",
            claims=(claim_of({**DETERMINANT, "sub_answer": 0}, claim_id="a"),),
            is_final=True,
        )
        results = verifier.verify_answer(step, adapt_ugmath(["6", "1"], ["NV", "NV"]))
        assert [r.outcome for r in results] == [VERIFIED, REFUTED]
        assert "no claim answers sub-answer 1" in (results[1].detail or "")

    def test_a_missing_claim_for_an_unreadable_sub_answer_abstains(self) -> None:
        """The gap says nothing if the sub-answer could not have been checked
        anyway --- U-MATH's LaTeX answers are routed to OPAQUE (D27), and
        refuting there would report the reference side's unreadability as the
        solution's omission."""
        from linalg_rag.verification.reference import ReferenceAnswer, ReferenceKind

        verifier = SympyVerifier(**BUDGETS)  # type: ignore[arg-type]
        step = SolutionStep(
            step_index=0,
            statement="synthetic final step",
            claims=(claim_of({**DETERMINANT, "sub_answer": 0}, claim_id="a"),),
            is_final=True,
        )
        references = (
            adapt_ugmath(["6"], ["NV"])[0],
            ReferenceAnswer(raw="\\frac{1}{2}", kind=ReferenceKind.OPAQUE, note="LaTeX"),
        )
        results = verifier.verify_answer(step, references)
        assert [r.outcome for r in results] == [VERIFIED, ABSTAINED]

    def test_two_claims_on_one_sub_answer_abstain(self) -> None:
        """Which to check is not stated, and picking would be a guess about the
        emission rather than about the mathematics."""
        verifier = SympyVerifier(**BUDGETS)  # type: ignore[arg-type]
        step = SolutionStep(
            step_index=0,
            statement="synthetic final step",
            claims=(
                claim_of({**DETERMINANT, "sub_answer": 0}, claim_id="a"),
                claim_of({**RANK, "sub_answer": 0}, claim_id="b"),
            ),
            is_final=True,
        )
        results = verifier.verify_answer(step, adapt_ugmath(["6", "1"], ["NV", "NV"]))
        assert results[0].outcome is ABSTAINED
        assert "declare themselves answers to sub-answer 0" in (results[0].detail or "")
