"""The refusal to aggregate correctness across verifiability strata.

This is a methodological requirement of the thesis, not a style preference: a
CAS-certified result averaged into an LLM-judged one produces a headline number
that means nothing. The tests assert that every plausible accidental route to
such a number raises.
"""

from __future__ import annotations

import pytest

from linalg_rag.evaluation.aggregation import (
    CorrectnessRecord,
    StratumAggregationError,
    aggregate_correctness,
    assert_single_stratum,
    solution_correctness,
)
from linalg_rag.types import Instrument, VerifiabilityStratum, VerificationOutcome


def _record(
    item_id: str,
    stratum: VerifiabilityStratum,
    instrument: Instrument,
    correct: bool | None,
) -> CorrectnessRecord:
    return CorrectnessRecord(
        item_id=item_id,
        stratum=stratum,
        instrument=instrument,
        correct=correct,
    )


@pytest.fixture
def mixed_records() -> list[CorrectnessRecord]:
    return [
        _record("i1", VerifiabilityStratum.FULLY, Instrument.CAS, True),
        _record("i2", VerifiabilityStratum.FULLY, Instrument.CAS, False),
        _record("i3", VerifiabilityStratum.FULLY, Instrument.CAS, None),
        _record("i4", VerifiabilityStratum.NOT, Instrument.LLM_JUDGE, True),
        _record("i5", VerifiabilityStratum.NOT, Instrument.LLM_JUDGE, True),
    ]


class TestAggregationRefusal:
    def test_report_refuses_an_overall_accuracy(
        self, mixed_records: list[CorrectnessRecord]
    ) -> None:
        report = aggregate_correctness(mixed_records)

        with pytest.raises(StratumAggregationError):
            report.overall_accuracy()
        with pytest.raises(StratumAggregationError):
            report.mean()

    def test_report_refuses_float_coercion(self, mixed_records: list[CorrectnessRecord]) -> None:
        report = aggregate_correctness(mixed_records)

        with pytest.raises(StratumAggregationError):
            float(report)

    def test_report_refuses_summation(self, mixed_records: list[CorrectnessRecord]) -> None:
        report = aggregate_correctness(mixed_records)

        # sum() reaches __radd__; both directions must refuse.
        with pytest.raises(StratumAggregationError):
            sum([report])
        with pytest.raises(StratumAggregationError):
            report + report

    def test_assert_single_stratum_rejects_mixed_records(
        self, mixed_records: list[CorrectnessRecord]
    ) -> None:
        with pytest.raises(StratumAggregationError, match="multiple"):
            assert_single_stratum(mixed_records)

    def test_assert_single_stratum_accepts_a_homogeneous_group(self) -> None:
        records = [
            _record("i1", VerifiabilityStratum.FULLY, Instrument.CAS, True),
            _record("i2", VerifiabilityStratum.FULLY, Instrument.CAS, False),
        ]

        key = assert_single_stratum(records)

        assert key.stratum is VerifiabilityStratum.FULLY
        assert key.instrument is Instrument.CAS

    def test_same_stratum_but_different_instruments_stay_separate(self) -> None:
        # A stratum measured two ways is two reporting units, not one.
        report = aggregate_correctness(
            [
                _record("i1", VerifiabilityStratum.PARTIALLY, Instrument.CAS, True),
                _record("i2", VerifiabilityStratum.PARTIALLY, Instrument.HUMAN, True),
            ]
        )

        assert len(report) == 2
        assert len(report.for_stratum(VerifiabilityStratum.PARTIALLY)) == 2


class TestStratumSummary:
    def test_undecided_is_excluded_from_accuracy_and_reported_separately(self) -> None:
        report = aggregate_correctness(
            [
                _record("i1", VerifiabilityStratum.FULLY, Instrument.CAS, True),
                _record("i2", VerifiabilityStratum.FULLY, Instrument.CAS, True),
                _record("i3", VerifiabilityStratum.FULLY, Instrument.CAS, False),
                _record("i4", VerifiabilityStratum.FULLY, Instrument.CAS, None),
            ]
        )
        summary = report.get(VerifiabilityStratum.FULLY, Instrument.CAS)

        assert summary is not None
        assert summary.n_items == 4
        assert summary.n_undecided == 1
        assert summary.n_decided == 3
        assert summary.accuracy == pytest.approx(2 / 3)
        assert summary.undecided_rate == pytest.approx(1 / 4)

    def test_accuracy_is_none_when_nothing_was_decided(self) -> None:
        report = aggregate_correctness(
            [_record("i1", VerifiabilityStratum.NOT, Instrument.LLM_JUDGE, None)]
        )
        summary = report.get(VerifiabilityStratum.NOT, Instrument.LLM_JUDGE)

        assert summary is not None
        assert summary.accuracy is None

    def test_rows_carry_their_labels(self, mixed_records: list[CorrectnessRecord]) -> None:
        rows = aggregate_correctness(mixed_records).as_rows()

        assert all("stratum" in row and "instrument" in row for row in rows)
        assert {row["stratum"] for row in rows} == {"fully_verifiable", "not_verifiable"}


class TestItemStratumIntegrity:
    def test_an_item_cannot_appear_under_two_strata(self) -> None:
        with pytest.raises(ValueError, match="exactly one stratum"):
            aggregate_correctness(
                [
                    _record("i1", VerifiabilityStratum.FULLY, Instrument.CAS, True),
                    _record("i1", VerifiabilityStratum.NOT, Instrument.LLM_JUDGE, True),
                ]
            )


class TestClaimToItemReduction:
    """D21: the final answer decides correctness, the derivation is reported beside it."""

    FULLY = VerifiabilityStratum.FULLY
    V = VerificationOutcome.VERIFIED
    R = VerificationOutcome.REFUTED
    A = VerificationOutcome.ABSTAINED

    def reduce(
        self, outcomes: dict[str, VerificationOutcome], final: list[str]
    ) -> CorrectnessRecord:
        return solution_correctness("i1", self.FULLY, outcomes, final_claim_ids=final)

    def test_a_clean_solution_is_correct(self) -> None:
        record = self.reduce({"a": self.V, "b": self.V}, ["b"])
        assert record.correct is True
        assert record.derivation is self.V
        assert record.note is None

    def test_a_right_answer_from_a_wrong_derivation_is_correct_and_flagged(self) -> None:
        """The cell RQ3 exists to measure: counted correct, and visibly so."""
        record = self.reduce({"a": self.R, "b": self.V}, ["b"])
        assert record.correct is True
        assert record.derivation is self.R
        assert "derivation is refuted" in (record.note or "")

    def test_a_wrong_answer_is_incorrect(self) -> None:
        assert self.reduce({"a": self.V, "b": self.R}, ["b"]).correct is False

    def test_an_undecided_answer_is_undecided_not_incorrect(self) -> None:
        """Forcing this to False would report the verifier's blind spot as the
        generator's mistake."""
        record = self.reduce({"a": self.V, "b": self.A}, ["b"])
        assert record.correct is None

    def test_an_abstained_step_does_not_sink_a_verified_answer(self) -> None:
        record = self.reduce({"a": self.A, "b": self.V}, ["b"])
        assert record.correct is True
        assert record.derivation is self.A

    def test_several_final_claims_combine_under_the_worst_outcome(self) -> None:
        assert self.reduce({"a": self.V, "b": self.R}, ["a", "b"]).correct is False

    def test_no_final_claim_is_undecided_with_a_reason(self) -> None:
        record = self.reduce({"a": self.V}, [])
        assert record.correct is None
        assert "final answer" in (record.note or "")

    def test_an_item_with_no_outcomes_is_a_programming_error(self) -> None:
        with pytest.raises(ValueError, match="nothing to check"):
            self.reduce({}, [])

    def test_a_final_claim_with_no_outcome_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no outcome"):
            self.reduce({"a": self.V}, ["missing"])
