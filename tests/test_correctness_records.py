"""The bridge from a benchmark harness to the stratified correctness report.

Three implemented things had never met: `CorrectnessRecord` and
`aggregate_correctness` (which encode D1), the harnesses that produce results,
and the run that writes them. In between sat a hardcoded
`VerifiabilityStratum.PARTIALLY` for all 150 U-MATH items --- inert while nothing
read `item.stratum`, and about to become the reporting label of a partition
nobody curated (D35).

Every test here fixes a specific way that could go wrong, and each of them
passes trivially if the bridge is built naively.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from linalg_rag.evaluation.aggregation import StratumAggregationError, aggregate_correctness
from linalg_rag.evaluation.benchmarks import (
    UNCURATED_STRATUM,
    DoubleVerdict,
    UGMathResult,
    UMathResult,
    ugmath_correctness_records,
    umath_correctness_records,
)
from linalg_rag.evaluation.strata import (
    StratificationError,
    UnstratifiedItemError,
    load_stratification,
)
from linalg_rag.types import Instrument, VerifiabilityStratum, VerificationOutcome

FULLY = VerifiabilityStratum.FULLY
PARTIALLY = VerifiabilityStratum.PARTIALLY
NOT = VerifiabilityStratum.NOT


def umath_result(item_id: str = "u1", **overrides: object) -> UMathResult:
    """A minimal U-MATH row. Defaults describe a clean, fully verified item."""
    fields: dict[str, object] = {
        "item_id": item_id,
        "solution_id": f"{item_id}-sol",
        "n_steps": 2,
        "n_steps_with_claims": 2,
        "judge_sound": True,
        "cas_verified": 3,
        "answer_outcome": VerificationOutcome.VERIFIED,
        "item_verdict": DoubleVerdict.AGREE_SOUND,
    }
    fields.update(overrides)
    return UMathResult.model_validate(fields)


def ugmath_result(item_id: str = "g1", **overrides: object) -> UGMathResult:
    fields: dict[str, object] = {
        "item_id": item_id,
        "topic": "linear_algebra",
        "n_variants": 3,
        "n_verified": 3,
        "effective_accuracy": True,
        "consistent": True,
    }
    fields.update(overrides)
    return UGMathResult.model_validate(fields)


class TestUndecidedIsNeverWrong:
    """D2 and D7: the instrument's blind spot is not the generator's mistake.
    Mapping ABSTAINED to False is the single most tempting shortcut here, and it
    would inflate the error rate by exactly the abstention rate."""

    @pytest.mark.parametrize(
        "outcome",
        [VerificationOutcome.ABSTAINED, VerificationOutcome.ERROR, None],
    )
    def test_an_undecided_answer_is_none_not_false(
        self, outcome: VerificationOutcome | None
    ) -> None:
        [cas, _judge] = umath_correctness_records(
            [umath_result(answer_outcome=outcome)], strata={"u1": FULLY}
        )
        assert cas.correct is None, f"{outcome} was read as an incorrect answer"

    def test_a_refuted_answer_is_false(self) -> None:
        """The control: refusing to say False everywhere would be just as wrong."""
        [cas, _judge] = umath_correctness_records(
            [umath_result(answer_outcome=VerificationOutcome.REFUTED)], strata={"u1": FULLY}
        )
        assert cas.correct is False

    def test_no_reference_says_so_in_the_note(self) -> None:
        """`None` means the question was never asked, which is not the same as
        ABSTAINED. Both land on `correct=None`, so the difference has to survive
        somewhere or it is lost."""
        [cas, _judge] = umath_correctness_records(
            [umath_result(answer_outcome=None)], strata={"u1": FULLY}
        )
        assert cas.note is not None
        assert "no reference" in cas.note


class TestTheDerivationIsReportedBesideTheAnswer:
    """D21: the final answer decides `correct`, the derivation is reported
    alongside. Collapsing them either way loses a finding --- letting the
    derivation decide makes the headline incomparable with published figures,
    dropping it discards the observation RQ3 exists to make."""

    def test_a_right_answer_from_a_refuted_derivation_is_visible(self) -> None:
        [cas, _judge] = umath_correctness_records(
            [umath_result(cas_verified=2, cas_refuted=1)], strata={"u1": FULLY}
        )
        assert cas.correct is True
        assert cas.derivation is VerificationOutcome.REFUTED
        assert cas.note, "a right answer from a wrong derivation was recorded without comment"

    def test_the_worst_claim_governs_the_derivation(self) -> None:
        """D3's ordering, applied over the whole solution: one abstention among
        verified claims makes the derivation abstained, not verified."""
        [cas, _judge] = umath_correctness_records(
            [umath_result(cas_verified=5, cas_abstained=1)], strata={"u1": FULLY}
        )
        assert cas.derivation is VerificationOutcome.ABSTAINED

    def test_no_claims_at_all_leaves_the_derivation_unknown(self) -> None:
        """Different from "everything abstained": nothing was checked."""
        [cas, _judge] = umath_correctness_records(
            [umath_result(cas_verified=0, n_steps_with_claims=0)], strata={"u1": FULLY}
        )
        assert cas.derivation is None


class TestTheJudgeGetsItsOwnRow:
    """The comparison RQ3 exists to make. Before this, no output anywhere
    carried `Instrument.LLM_JUDGE`."""

    def test_both_instruments_are_recorded(self) -> None:
        records = umath_correctness_records([umath_result()], strata={"u1": FULLY})
        assert {r.instrument for r in records} == {Instrument.CAS, Instrument.LLM_JUDGE}

    def test_the_judge_row_carries_its_scope(self) -> None:
        """The judge scores the whole solution; the CAS row scores the final
        answer. A reader who takes the two rows as the same measurement reads
        the gap as a disagreement rate, which it is not."""
        [_cas, judge] = umath_correctness_records([umath_result()], strata={"u1": FULLY})
        assert judge.note is not None
        assert "whole solution" in judge.note

    def test_the_judge_row_has_no_derivation(self) -> None:
        """`derivation` is a worst-outcome over CAS claims. Copying the CAS value
        into the judge row would attribute a symbolic result to the judge."""
        [_cas, judge] = umath_correctness_records(
            [umath_result(cas_refuted=1)], strata={"u1": FULLY}
        )
        assert judge.derivation is None

    def test_an_unjudged_item_is_undecided(self) -> None:
        [_cas, judge] = umath_correctness_records(
            [umath_result(judge_sound=None)], strata={"u1": FULLY}
        )
        assert judge.correct is None


class TestGenerationFailure:
    def test_a_failed_generation_is_undecided_under_both_instruments(self) -> None:
        """Nothing was produced, so nothing was wrong. Counting it as incorrect
        would charge an infrastructure failure to the system's accuracy."""
        results = [umath_result(error="TimeoutError: backend did not respond")]
        for record in umath_correctness_records(results, strata={"u1": FULLY}):
            assert record.correct is None
            assert record.note is not None
            assert "generation failed" in record.note


class TestTheStratumIsCuratedOrAbsent:
    """D35. The partition decides how every number is read, so it must not be
    derivable from the run that produces the numbers."""

    def test_an_item_with_no_curated_stratum_raises(self) -> None:
        with pytest.raises(UnstratifiedItemError, match="u2"):
            umath_correctness_records(
                [umath_result("u1"), umath_result("u2")], strata={"u1": FULLY}
            )

    def test_the_refusal_names_the_whole_gap_not_the_first_item(self) -> None:
        """One item at a time turns a curation task into a loop of reruns."""
        results = [umath_result(f"u{i}") for i in range(4)]
        with pytest.raises(UnstratifiedItemError) as caught:
            umath_correctness_records(results, strata={})
        assert "4 scored items" in str(caught.value)

    def test_the_curated_stratum_is_used_verbatim(self) -> None:
        """Not overridden, not defaulted, not adjusted by what the CAS managed."""
        records = umath_correctness_records(
            [umath_result(answer_outcome=VerificationOutcome.ABSTAINED)], strata={"u1": FULLY}
        )
        assert {r.stratum for r in records} == {FULLY}

    def test_the_stratum_does_not_follow_the_verifier(self) -> None:
        """The failure this decision exists to prevent: a partition that moves
        with the instrument's performance. Same curated stratum, opposite CAS
        outcomes --- the stratum must not budge."""
        verified = umath_correctness_records(
            [umath_result("u1", answer_outcome=VerificationOutcome.VERIFIED)],
            strata={"u1": NOT},
        )
        refuted = umath_correctness_records(
            [umath_result("u1", answer_outcome=VerificationOutcome.REFUTED)],
            strata={"u1": NOT},
        )
        assert verified[0].stratum is refuted[0].stratum is NOT

    def test_the_placeholder_handed_to_the_judge_is_conservative(self) -> None:
        """`EvaluationItem` requires a stratum, so an uncurated benchmark item
        must still carry one. It must be the one that licenses nothing: `NOT`
        claims no certification, `PARTIALLY` --- what used to be hardcoded here
        --- claims one."""
        assert UNCURATED_STRATUM is NOT


class TestUgmath:
    def test_effective_accuracy_becomes_the_cas_record(self) -> None:
        [record] = ugmath_correctness_records([ugmath_result()], strata={"g1": FULLY})
        assert record.instrument is Instrument.CAS
        assert record.correct is True

    def test_an_undecided_variant_leaves_the_item_undecided(self) -> None:
        [record] = ugmath_correctness_records(
            [ugmath_result(effective_accuracy=None, n_undecided=1, n_verified=2)],
            strata={"g1": FULLY},
        )
        assert record.correct is None
        assert record.note is not None
        assert "1 undecided" in record.note

    def test_no_judge_row_is_invented(self) -> None:
        """UGMathBench runs without a validator. A judge row here would be an
        empty instrument in a report whose purpose is comparing instruments."""
        records = ugmath_correctness_records([ugmath_result()], strata={"g1": FULLY})
        assert [r.instrument for r in records] == [Instrument.CAS]

    def test_a_variant_keyed_file_is_read_at_the_item(self) -> None:
        """The defect this catches cost a finished 496-item run its table (D86).

        The stratification is keyed per VARIANT --- that is what gets solved ---
        and this function writes one row per ITEM, because D9 says the three
        variants are one item. Both are right; before `collapse_to_item` the
        lookup simply found nothing and the run wrote `report: null`.
        """
        [record] = ugmath_correctness_records(
            [ugmath_result()],
            strata={"g1:v1": FULLY, "g1:v2": FULLY, "g1:v3": FULLY},
        )
        assert record.stratum is FULLY

    def test_the_weakest_variant_governs_the_item(self) -> None:
        """D3's rule, applied to the partition rather than to an outcome: an
        item's row can be no better certified than its least certifiable
        variant, because `effective_accuracy` is True only when EVERY variant
        verified. Two shipped items really differ this way."""
        [record] = ugmath_correctness_records(
            [ugmath_result()],
            strata={"g1:v1": FULLY, "g1:v2": PARTIALLY, "g1:v3": FULLY},
        )
        assert record.stratum is PARTIALLY

    def test_an_item_missing_from_the_file_is_still_refused(self) -> None:
        """The collapse must not become a way of inventing a stratum: an item
        no key mentions has nowhere to be reported (D35)."""
        with pytest.raises(UnstratifiedItemError):
            ugmath_correctness_records(
                [ugmath_result("g1"), ugmath_result("g2")],
                strata={"g1:v1": FULLY},
            )


class TestTheRecordsFeedTheReport:
    def test_the_two_instruments_stay_separate_groups(self) -> None:
        records = umath_correctness_records(
            [umath_result("u1"), umath_result("u2")], strata={"u1": FULLY, "u2": FULLY}
        )
        report = aggregate_correctness(records)
        assert {(s.stratum, s.instrument) for s in report} == {
            (FULLY, Instrument.CAS),
            (FULLY, Instrument.LLM_JUDGE),
        }

    def test_the_report_still_refuses_a_single_number(self) -> None:
        """The bridge must not hand `aggregate_correctness` something that makes
        its refusals reachable around."""
        report = aggregate_correctness(
            umath_correctness_records([umath_result()], strata={"u1": FULLY})
        )
        with pytest.raises(StratumAggregationError):
            float(report)

    def test_two_strata_produce_four_groups(self) -> None:
        records = umath_correctness_records(
            [umath_result("u1"), umath_result("u2")], strata={"u1": FULLY, "u2": PARTIALLY}
        )
        assert len(aggregate_correctness(records)) == 4


class TestLoadingAStratification:
    def signed(self, tmp_path: Path, payload: dict[str, object]) -> Path:
        path = tmp_path / "strata.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return path

    def test_a_signed_file_loads(self, tmp_path: Path) -> None:
        path = self.signed(
            tmp_path,
            {
                "validated_by": "course instructor",
                "validated_on": "2026-09-01",
                "strata": {"u1": "fully_verifiable", "u2": "not_verifiable"},
            },
        )
        assert load_stratification(path) == {"u1": FULLY, "u2": NOT}

    def test_an_unsigned_file_is_refused(self, tmp_path: Path) -> None:
        """The same gate the GAL evaluation set uses, and now the same code:
        nobody has gone through these items."""
        path = self.signed(tmp_path, {"strata": {"u1": "fully_verifiable"}})
        with pytest.raises(StratificationError, match="curation decision"):
            load_stratification(path)

    def test_a_signed_but_empty_file_is_refused(self, tmp_path: Path) -> None:
        """A signature over nothing would load an empty partition as a curated
        one, and every item would then fail `require_stratum` with no hint that
        the file itself was the problem."""
        path = self.signed(
            tmp_path, {"validated_by": "x", "validated_on": "2026-09-01", "strata": {}}
        )
        with pytest.raises(StratificationError, match="no `strata` mapping"):
            load_stratification(path)

    def test_an_unknown_stratum_raises_rather_than_defaulting(self, tmp_path: Path) -> None:
        path = self.signed(
            tmp_path,
            {"validated_by": "x", "validated_on": "2026-09-01", "strata": {"u1": "mostly"}},
        )
        with pytest.raises(StratificationError, match="unknown stratum"):
            load_stratification(path)
