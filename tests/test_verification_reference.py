"""Benchmark reference answers: routing, and what the CAS is not shown.

**Every fixture is written by hand.** The edge cases observed in the real
exports under `data/raw/` are *reproduced* here rather than read, so each one is
isolated and its right answer is known in advance.

The property that carries the most weight is a negative one: a multiple-choice
value like `'='` or `'0'` must not reach the leaf parser. Those are the inputs
D14 measured a parser mis-reading instead of refusing, and a mis-read there does
not produce an error, it produces a VERIFIED nothing backs.
"""

from __future__ import annotations

import pytest

from linalg_rag.types import AbstentionReason, VerificationOutcome
from linalg_rag.verification.leaves import parse_leaf
from linalg_rag.verification.reference import (
    MismatchedAnswerListsError,
    ReferenceAnswer,
    ReferenceKind,
    adapt_ugmath,
    adapt_umath,
    check_reference,
    check_tuple_reference,
    normalise_truth,
    same_choice,
)
from linalg_rag.verification.symbols import (
    AlgebraicField,
    SymbolDeclaration,
    SymbolTable,
    SymbolType,
)

VERIFIED = VerificationOutcome.VERIFIED
REFUTED = VerificationOutcome.REFUTED
ABSTAINED = VerificationOutcome.ABSTAINED

SECONDS = 2.0


def table(*names: str) -> SymbolTable:
    return SymbolTable(
        [SymbolDeclaration(name=name, type=SymbolType.SCALAR) for name in names],
        field=AlgebraicField.QQ,
    )


def check(reference: ReferenceAnswer, claimed_text: str, symbols: SymbolTable):  # type: ignore[no-untyped-def]
    return check_reference(
        reference,
        parse_leaf(claimed_text, symbols),
        table=symbols,
        tolerance=None,
        seconds=SECONDS,
    )


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


class TestUgmathRouting:
    @pytest.mark.parametrize(
        ("declared", "expected"),
        [
            ("NV", ReferenceKind.SCALAR),
            ("EX", ReferenceKind.SCALAR),
            ("EQ", ReferenceKind.RELATION),
            ("OL", ReferenceKind.TUPLE),
            ("UOL", ReferenceKind.TUPLE),
            ("MCS", ReferenceKind.CHOICE),
            ("MCM", ReferenceKind.CHOICE),
            ("TF", ReferenceKind.TRUTH),
            ("OE", ReferenceKind.OPAQUE),
        ],
    )
    def test_every_observed_answer_type_is_routed(
        self, declared: str, expected: ReferenceKind
    ) -> None:
        (adapted,) = adapt_ugmath(["x"], [declared])
        assert adapted.kind is expected

    def test_an_unknown_type_becomes_opaque_and_says_so(self) -> None:
        """Falling back to SCALAR is how a type nobody has looked at reaches the
        CAS. The export is a moving target; new types must abstain, not guess."""
        (adapted,) = adapt_ugmath(["whatever"], ["ZZZ"])
        assert adapted.kind is ReferenceKind.OPAQUE
        assert adapted.note is not None and "ZZZ" in adapted.note

    def test_the_declared_type_is_carried_for_reporting(self) -> None:
        (adapted,) = adapt_ugmath(["-6"], ["NV"])
        assert adapted.declared_type == "NV"


class TestMismatchedLists:
    """Reproduces the export's one real violation: an item with five answers and
    four types, in all three of its variants."""

    def test_zipping_is_refused(self) -> None:
        with pytest.raises(MismatchedAnswerListsError, match="5 answers against 4"):
            adapt_ugmath(["LINEARLY_DEPENDENT", "4", "3", "4", "1"], ["MCS", "NV", "NV", "NV"])

    def test_the_message_says_not_to_zip(self) -> None:
        """Because zipping is the fix somebody will reach for, and it routes
        every value after the divergence by another value's type."""
        with pytest.raises(MismatchedAnswerListsError, match="do not zip"):
            adapt_ugmath(["a", "b"], ["NV"])

    def test_two_empty_lists_are_fine(self) -> None:
        assert adapt_ugmath([], []) == ()


# ---------------------------------------------------------------------------
# The negative property: what must never reach the parser
# ---------------------------------------------------------------------------


class TestChoicesAndTruthValuesNeverReachTheCas:
    @pytest.mark.parametrize(
        "value", ["=", "0", "A", "BCE", "LINEARLY_DEPENDENT", "an acute angle"]
    )
    def test_a_choice_abstains_whatever_it_contains(self, value: str) -> None:
        """`'='` and `'0'` really are stored as multiple-choice *values*. Handing
        either to the parser is how a comparison becomes a verdict about
        something else entirely."""
        (adapted,) = adapt_ugmath([value], ["MCS"])
        verdict = check(adapted, "1", table())
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE

    def test_the_abstention_says_the_question_is_decidable_elsewhere(self) -> None:
        """An abstention that reads as "the CAS gave up" would understate what is
        known: the answer *is* decidable, just not symbolically."""
        (adapted,) = adapt_ugmath(["A"], ["MCS"])
        verdict = check(adapted, "1", table())
        assert "not symbolically" in verdict.detail

    def test_a_truth_value_abstains(self) -> None:
        (adapted,) = adapt_ugmath(["TRUE"], ["TF"])
        assert check(adapted, "1", table()).outcome is ABSTAINED

    def test_free_text_abstains_with_its_reason(self) -> None:
        (adapted,) = adapt_ugmath(["NO SOLUTION"], ["OE"])
        verdict = check(adapted, "1", table())
        assert verdict.outcome is ABSTAINED
        assert "not reducible" in verdict.detail


class TestNonSymbolicComparisonsAreAvailableSeparately:
    """Exported so a harness can decide them under a *different* instrument.
    Keeping them out of `check_reference` is what stops a string match being
    counted inside a CAS-certified figure."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("TRUE", True),
            ("T", True),
            ("Yes", True),
            ("yes", True),
            ("FALSE", False),
            ("F", False),
            ("no", False),
            ("NO", False),
        ],
    )
    def test_the_spellings_the_export_uses_all_normalise(self, value: str, expected: bool) -> None:
        assert normalise_truth(value) is expected

    @pytest.mark.parametrize("value", ["0", "-7", "2", "maybe"])
    def test_a_value_that_is_not_a_truth_value_returns_none(self, value: str) -> None:
        """The export does store numbers under `TF`. `bool('0')` is True, which
        is the wrong answer arrived at confidently."""
        assert normalise_truth(value) is None

    def test_multi_select_letters_compare_as_a_set(self) -> None:
        assert same_choice("BCE", "ECB")

    def test_words_do_not_compare_as_a_set(self) -> None:
        """`LINEARLY_DEPENDENT` and `an acute angle` are stored under the same
        type as the letters. Set-comparing words would make anagrams equal."""
        assert not same_choice("LINEARLY_DEPENDENT", "DEPENDENT_LINEARLY")
        assert same_choice(" linearly_dependent ", "LINEARLY_DEPENDENT")

    def test_a_single_letter_is_compared_whole(self) -> None:
        assert same_choice("A", "a")
        assert not same_choice("A", "B")


# ---------------------------------------------------------------------------
# The symbolic path
# ---------------------------------------------------------------------------


class TestScalarReferences:
    def test_a_matching_value_verifies(self) -> None:
        (adapted,) = adapt_ugmath(["35/2"], ["NV"])
        assert check(adapted, "35/2", table()).outcome is VERIFIED

    def test_a_decimal_matches_the_fraction_it_names(self) -> None:
        """The exactness policy arrives here for free: the leaf parser
        rationalises, so `17.5` and `35/2` are the same number rather than two
        floats that nearly agree."""
        (adapted,) = adapt_ugmath(["35/2"], ["NV"])
        assert check(adapted, "17.5", table()).outcome is VERIFIED

    def test_a_different_value_is_refuted(self) -> None:
        (adapted,) = adapt_ugmath(["-6"], ["NV"])
        assert check(adapted, "-5", table()).outcome is REFUTED

    def test_an_expression_is_compared_in_the_claims_symbols(self) -> None:
        (adapted,) = adapt_ugmath(["-x1+(-6)*x2"], ["EX"])
        assert check(adapted, "-x1 - 6*x2", table("x1", "x2")).outcome is VERIFIED

    def test_a_reference_naming_an_undeclared_symbol_abstains(self) -> None:
        """The reference has no symbol table of its own, so it is read against
        the claim's. If it cannot be written in those symbols the two are not
        discussing the same objects --- which is a finding, not a refutation."""
        (adapted,) = adapt_ugmath(["-x9"], ["EX"])
        verdict = check(adapted, "-x1", table("x1"))
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNPARSEABLE


class TestRelationReferences:
    def test_a_rescaled_equation_abstains_rather_than_being_decided(self) -> None:
        """`2*x1+2*x2+6*x3 = 0` and `x1+x2+3*x3 = 0` have the same solution set
        and are different expressions. Whether a rescaled equation is "the same
        answer" is a didactic convention, like the tolerance of D16, and not
        something the CAS settles --- so it abstains.

        Both alternatives are worse. Refuting punishes correct work for the
        constant it happened to pick; verifying would require normalising the
        equation, which decides the convention inside library code."""
        (adapted,) = adapt_ugmath(["2*x1+2*x2+6*x3 = 0"], ["EQ"])
        verdict = check(adapted, "x1 + x2 + 3*x3", table("x1", "x2", "x3"))
        assert verdict.outcome is ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE

    def test_a_relation_is_compared_as_a_difference_not_a_boolean(self) -> None:
        """`Eq(a, b)` collapsing to a Boolean is exactly what D14 measured
        refuting a true statement. The difference cannot collapse."""
        (adapted,) = adapt_ugmath(["x3-x2 = 14"], ["EQ"])
        verdict = check(adapted, "x3 - x2 - 14", table("x2", "x3"))
        assert verdict.outcome is VERIFIED

    def test_a_relation_reference_without_an_equals_abstains(self) -> None:
        verdict = check(
            ReferenceAnswer(raw="x1 + 1", kind=ReferenceKind.RELATION), "x1", table("x1")
        )
        assert verdict.outcome is ABSTAINED


class TestTupleReferences:
    def symbols(self) -> SymbolTable:
        return table()

    def test_an_ordered_list_verifies_elementwise(self) -> None:
        (adapted,) = adapt_ugmath(["(1,-4)"], ["OL"])
        verdict = check_tuple_reference(
            adapted,
            [parse_leaf("1", self.symbols()), parse_leaf("-4", self.symbols())],
            table=self.symbols(),
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is VERIFIED

    def test_one_wrong_component_refutes_the_tuple(self) -> None:
        """D3: the worst outcome governs, so a tuple that is right except in one
        place is not a right tuple."""
        (adapted,) = adapt_ugmath(["(1,-4)"], ["OL"])
        verdict = check_tuple_reference(
            adapted,
            [parse_leaf("1", self.symbols()), parse_leaf("-5", self.symbols())],
            table=self.symbols(),
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is REFUTED

    def test_a_different_length_is_refuted_not_abstained(self) -> None:
        """Two tuples of different sizes are decidedly not the same tuple.
        Abstaining would hide a real disagreement inside the abstention rate,
        which is the number RQ3 reads as the instrument's reach."""
        (adapted,) = adapt_ugmath(["(1,-4)"], ["UOL"])
        verdict = check_tuple_reference(
            adapted,
            [parse_leaf("1", self.symbols())],
            table=self.symbols(),
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is REFUTED
        assert "2 components" in verdict.detail

    def test_a_tuple_sent_through_the_scalar_path_abstains(self) -> None:
        """Rather than parsing `(1,-4)` as an expression, which is how a tuple
        would reach the CAS "as such"."""
        (adapted,) = adapt_ugmath(["(1,-4)"], ["OL"])
        assert check(adapted, "1", self.symbols()).outcome is ABSTAINED


# ---------------------------------------------------------------------------
# U-MATH segmentation
# ---------------------------------------------------------------------------


class TestUmathSegmentation:
    def test_a_numbered_field_becomes_one_reference_per_sub_answer(self) -> None:
        """Collecting every math span instead would flatten the list into
        unrelated values with nothing saying which answered what."""
        adapted = adapt_umath("1. $6$\n2. $7$\n3. $8$")
        assert [a.raw for a in adapted] == ["6", "7", "8"]
        assert all(a.kind is ReferenceKind.SCALAR for a in adapted)

    def test_a_prose_preamble_does_not_become_sub_answer_zero(self) -> None:
        """The alignment bug, measured on the real data (D72).

        Seventeen of U-MATH's 150 items open with a sentence before the list.
        It was surviving `split` as position 0, so every real answer sat one
        place late: the model's first answer was compared against a prose
        header and its second against the reference for its first. Not an
        abstention --- **decided, and wrong**. On the item this was found on the
        model had all six sub-answers right and the run recorded the answer as
        refuted.
        """
        adapted = adapt_umath(
            "The solutions to the given equations are:\n1. $j=0.86$\n2. $z=11$\n3. $y=6$"
        )
        assert [a.raw for a in adapted] == ["j=0.86", "z=11", "y=6"]

    def test_a_leading_segment_carrying_maths_is_kept(self) -> None:
        """The other direction, and why the rule tests for a math span rather
        than just dropping whatever precedes the first marker: a leading answer
        exists (`Slope: $30$`), and discarding it would misalign the list the
        other way --- one silent shift traded for another."""
        adapted = adapt_umath("Slope: $30$\n1. $6$\n2. $7$")
        assert [a.raw for a in adapted] == ["30", "6", "7"]

    def test_a_field_that_is_only_a_preamble_is_left_alone(self) -> None:
        """No numbered markers, so nothing was split and there is no alignment
        to protect. It stays one opaque reference, as prose always did."""
        (adapted,) = adapt_umath("The system has no solution.")
        assert adapted.kind is ReferenceKind.OPAQUE

    def test_the_last_span_is_the_answer_not_the_first(self) -> None:
        """`$problem$ = $answer$` is the recurring shape; taking the first span
        would compare the question to the solution."""
        (adapted,) = adapt_umath("$x$ = $-2$")
        assert adapted.raw == "-2"

    def test_a_label_outside_the_math_is_dropped(self) -> None:
        (adapted,) = adapt_umath("Slope: $30$")
        assert adapted.raw == "30"
        assert adapted.kind is ReferenceKind.SCALAR

    def test_latex_notation_is_opaque_and_is_not_converted(self) -> None:
        r"""`\frac{3}{2}` is a perfectly clear answer and still must not be
        parsed here: turning it into a claim is extraction work, and handing it
        to a LaTeX parser is the failure D14 measured."""
        (adapted,) = adapt_umath(r"$y$ = $\frac{3}{2}$")
        assert adapted.kind is ReferenceKind.OPAQUE
        assert adapted.note is not None and "D14" in adapted.note

    def test_prose_without_math_is_opaque(self) -> None:
        (adapted,) = adapt_umath("The system has no solution.")
        assert adapted.kind is ReferenceKind.OPAQUE
        assert "claim extraction" in (adapted.note or "")

    def test_an_empty_field_is_opaque_rather_than_an_empty_tuple(self) -> None:
        """An empty tuple would read downstream as "this item has no reference",
        which is a different statement from "the reference could not be read"."""
        (adapted,) = adapt_umath("   ")
        assert adapted.kind is ReferenceKind.OPAQUE

    def test_an_equation_answer_is_routed_as_a_relation(self) -> None:
        (adapted,) = adapt_umath("$m = 7$")
        assert adapted.kind is ReferenceKind.RELATION
