"""The joint distribution of the two instruments, and what it refuses to cross.

The table itself is arithmetic. What is worth pinning is every way of building
a plausible number that would not mean what it says.
"""

from __future__ import annotations

import pytest

from linalg_rag.evaluation.aggregation import CorrectnessRecord, StratumAggregationError
from linalg_rag.evaluation.agreement import (
    SOUND,
    UNDECIDED,
    UNSOUND,
    AgreementTable,
    PairingError,
    cross_tabulate,
    render,
)
from linalg_rag.types import Instrument, VerifiabilityStratum, VerificationOutcome

FULLY = VerifiabilityStratum.FULLY
PARTIALLY = VerifiabilityStratum.PARTIALLY
REFUTED = VerificationOutcome.REFUTED
VERIFIED = VerificationOutcome.VERIFIED
ABSTAINED = VerificationOutcome.ABSTAINED


def cas(
    item_id: str,
    derivation: VerificationOutcome | None,
    *,
    correct: bool | None = True,
    stratum: VerifiabilityStratum = FULLY,
) -> CorrectnessRecord:
    return CorrectnessRecord(
        item_id=item_id,
        stratum=stratum,
        instrument=Instrument.CAS,
        correct=correct,
        derivation=derivation,
    )


def judge(
    item_id: str,
    correct: bool | None,
    *,
    stratum: VerifiabilityStratum = FULLY,
) -> CorrectnessRecord:
    return CorrectnessRecord(
        item_id=item_id,
        stratum=stratum,
        instrument=Instrument.LLM_JUDGE,
        correct=correct,
        derivation=None,
    )


class TestTheCellRQ3ExistsToMeasure:
    def test_a_refuted_derivation_the_judge_called_sound_lands_in_its_own_cell(self) -> None:
        tables = cross_tabulate([cas("i1", REFUTED), judge("i1", True)])
        table = tables[FULLY]
        assert table.count(REFUTED, SOUND) == 1
        assert table.n_refuted_and_called_sound == 1
        assert table.n_refuted == 1

    def test_the_cell_is_a_count_and_no_rate_is_computed(self) -> None:
        """Its natural denominator is arguable --- all paired items, or only the
        refuted ones --- and the two answer different questions. The caller
        divides in the open."""
        table = cross_tabulate([cas("i1", REFUTED), judge("i1", True)])[FULLY]
        assert not hasattr(table, "disagreement_rate")
        assert not hasattr(table, "agreement_rate")


class TestUndecidedIsNeverFolded:
    def test_a_judge_that_declined_is_its_own_column(self) -> None:
        """D2: nobody reached a verdict, so there is none to place on either
        side. Folding it into `unsound` would invent one."""
        table = cross_tabulate([cas("i1", REFUTED), judge("i1", None)])[FULLY]
        assert table.count(REFUTED, UNDECIDED) == 1
        assert table.count(REFUTED, UNSOUND) == 0
        assert table.n_refuted_and_called_sound == 0

    def test_an_abstained_derivation_is_its_own_row(self) -> None:
        table = cross_tabulate([cas("i1", ABSTAINED), judge("i1", True)])[FULLY]
        assert table.count(ABSTAINED, SOUND) == 1
        assert table.count(REFUTED, SOUND) == 0


class TestTheWrongPairIsRefused:
    def test_a_cas_row_without_a_derivation_is_not_crossed_on_its_correct(self) -> None:
        """The trap this module exists for, and the harness writes the warning
        into every record it produces: the CAS row's `correct` scores the FINAL
        STEP's claims while the judge scores the whole solution (D21). A right
        answer through a wrong derivation is a designed cell, not a
        disagreement, so crossing those two columns would report the design as a
        finding.
        """
        tables = cross_tabulate([cas("i1", None, correct=True), judge("i1", True)])
        assert tables[FULLY].n_paired == 0
        assert tables[FULLY].n_unpaired == 1

    def test_an_item_missing_one_instrument_is_counted_not_dropped(self) -> None:
        """A silently shrinking denominator is how a run reports on fewer items
        than it ran."""
        tables = cross_tabulate([cas("i1", REFUTED)])
        assert tables[FULLY].n_paired == 0
        assert tables[FULLY].n_unpaired == 1

    def test_two_records_from_one_instrument_on_one_item_raise(self) -> None:
        with pytest.raises(PairingError, match="two cas records"):
            cross_tabulate([cas("i1", REFUTED), cas("i1", VERIFIED), judge("i1", True)])

    def test_an_item_filed_under_two_strata_raises(self) -> None:
        with pytest.raises(PairingError, match="two strata"):
            cross_tabulate([cas("i1", REFUTED), judge("i1", True, stratum=PARTIALLY)])


class TestTheStrataComeOutInTheOrderTheThesisReadsThem:
    def test_declaration_order_not_alphabetical(self) -> None:
        """Sorting by name gives fully, NOT, partially --- which reads as an
        error in a table whose whole point is the ordering of §2.7.3."""
        tables = cross_tabulate(
            [
                cas("i1", REFUTED, stratum=VerifiabilityStratum.NOT),
                judge("i1", True, stratum=VerifiabilityStratum.NOT),
                cas("i2", REFUTED, stratum=PARTIALLY),
                judge("i2", True, stratum=PARTIALLY),
                cas("i3", REFUTED),
                judge("i3", True),
            ]
        )
        assert list(tables) == [FULLY, PARTIALLY, VerifiabilityStratum.NOT]


class TestStrataAreNeverPooled:
    def test_each_stratum_gets_its_own_table(self) -> None:
        tables = cross_tabulate(
            [
                cas("i1", REFUTED),
                judge("i1", True),
                cas("i2", REFUTED, stratum=PARTIALLY),
                judge("i2", True, stratum=PARTIALLY),
            ]
        )
        assert set(tables) == {FULLY, PARTIALLY}
        assert tables[FULLY].n_paired == tables[PARTIALLY].n_paired == 1

    def test_adding_two_tables_raises(self) -> None:
        """D1, enforced the way `StratifiedCorrectnessReport` enforces it: a
        helpful `__add__` is how pooling happens without anyone deciding to."""
        tables = cross_tabulate(
            [
                cas("i1", REFUTED),
                judge("i1", True),
                cas("i2", REFUTED, stratum=PARTIALLY),
                judge("i2", True, stratum=PARTIALLY),
            ]
        )
        with pytest.raises(StratumAggregationError):
            tables[FULLY] + tables[PARTIALLY]

    def test_summing_a_list_of_tables_raises_too(self) -> None:
        """`sum()` starts from 0, so `__radd__` is the door pooling would use."""
        table = cross_tabulate([cas("i1", REFUTED), judge("i1", True)])[FULLY]
        with pytest.raises(StratumAggregationError):
            sum([table])


class TestTheRenderedTableSaysWhatItIs:
    def test_it_prints_every_stratum_and_refuses_a_total(self) -> None:
        text = render(
            cross_tabulate(
                [
                    cas("i1", REFUTED),
                    judge("i1", True),
                    cas("i2", VERIFIED, stratum=PARTIALLY),
                    judge("i2", True, stratum=PARTIALLY),
                ]
            )
        )
        assert "fully_verifiable" in text
        assert "partially_verifiable" in text
        assert "never summed" in text
        assert "refuted derivations the judge called sound: 1 of 1" in text

    def test_unpaired_items_are_printed_outside_every_cell(self) -> None:
        text = render(cross_tabulate([cas("i1", REFUTED), judge("i1", True), cas("i2", REFUTED)]))
        assert "unpaired, outside every cell: 1" in text


class TestAnEmptyTableIsNotAZero:
    def test_a_table_with_no_records_has_no_strata(self) -> None:
        assert cross_tabulate([]) == {}

    def test_absent_cells_read_as_zero(self) -> None:
        table = AgreementTable(stratum=FULLY, cells={})
        assert table.count(REFUTED, SOUND) == 0
        assert table.n_paired == 0
