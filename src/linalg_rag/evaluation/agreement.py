"""The joint distribution of the two instruments, per stratum.

`aggregation.py` reports the **marginals**: how often the CAS decided correct,
how often the judge did, each within one (stratum, instrument) cell. RQ3's
question is not in either marginal. It asks whether step-level symbolic
verification catches errors LLM validation misses, and that lives in the
*joint* distribution --- specifically in one cell of it, the solutions the judge
calls sound and the CAS refutes.

**Which two columns may be crossed is the whole difficulty**, and getting it
wrong produces a plausible number that means nothing. Every `CorrectnessRecord`
the GAL harness writes carries the warning in its own `note`:

    the judge scores the soundness of the whole solution; the CAS row on the
    same item scores the final step's claims (D21). The two are not the same
    question and their difference is not a disagreement rate.

So `cas.correct` against `judge.correct` is **refused here** --- a right final
answer reached through a wrong derivation is a *designed* cell (D21), not a
disagreement, and a table built on that pair would report the design as a
finding. What is comparable is the CAS's `derivation` outcome against the
judge's verdict: both are about the whole solution.

Three further rules, each following from a decision this repository already
made:

- **no pooling across strata** (D1), enforced the way `StratifiedCorrectnessReport`
  enforces it --- by refusing, not by convention;
- **undecided is a row and a column, never folded** (D2). The table is 4x3, not
  2x2: collapsing ABSTAINED into "wrong" is exactly what the outcome exists to
  prevent, and a 2x2 cannot be built from this data without doing it;
- **no single "agreement rate" is computed.** Cells and their denominators are
  reported; a scalar summarising a 4x3 table over three strata is the
  aggregation D1 forbids, wearing a different name.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from linalg_rag.types import Instrument, VerifiabilityStratum, VerificationOutcome

from .aggregation import CorrectnessRecord, StratumAggregationError

__all__ = [
    "AgreementTable",
    "JudgeVerdict",
    "PairingError",
    "cross_tabulate",
]


class PairingError(ValueError):
    """A pair of records that cannot be crossed, or an item missing one side."""


# The judge's side of the table. Not `bool | None` in the keys, because
# "undecided" needs to print as itself in a table header and a `None` column
# reads as missing data rather than as a verdict the judge actually reached.
JudgeVerdict = str

SOUND: JudgeVerdict = "sound"
UNSOUND: JudgeVerdict = "unsound"
UNDECIDED: JudgeVerdict = "undecided"

JUDGE_VERDICTS: tuple[JudgeVerdict, ...] = (SOUND, UNSOUND, UNDECIDED)

DERIVATION_OUTCOMES: tuple[VerificationOutcome, ...] = (
    VerificationOutcome.VERIFIED,
    VerificationOutcome.REFUTED,
    VerificationOutcome.ABSTAINED,
    VerificationOutcome.ERROR,
)


def _verdict(correct: bool | None) -> JudgeVerdict:
    if correct is None:
        return UNDECIDED
    return SOUND if correct else UNSOUND


@dataclass(frozen=True)
class AgreementTable:
    """One stratum's joint distribution, and nothing that spans two.

    `cells` is keyed by (CAS derivation outcome, judge verdict). Absent keys are
    zero; `count` reads them so a caller never distinguishes "no such cell" from
    "zero items", which is a distinction this table does not have.
    """

    stratum: VerifiabilityStratum
    cells: Mapping[tuple[VerificationOutcome, JudgeVerdict], int]
    #: Items the CAS scored but the judge did not, or the reverse. Never folded
    #: into a cell: nobody was asked, so no verdict exists to place (D2).
    n_unpaired: int = 0

    def count(self, derivation: VerificationOutcome, verdict: JudgeVerdict) -> int:
        return self.cells.get((derivation, verdict), 0)

    @property
    def n_paired(self) -> int:
        return sum(self.cells.values())

    @property
    def n_refuted_and_called_sound(self) -> int:
        """The cell RQ3 exists to measure.

        A count, deliberately, and not a rate: its natural denominator is
        arguable --- all paired items, or only those the CAS refuted --- and the
        two answer different questions. The caller states which it means by
        dividing in the open, next to the number.
        """
        return self.count(VerificationOutcome.REFUTED, SOUND)

    @property
    def n_refuted(self) -> int:
        """Paired items whose derivation the CAS refuted, judge verdict aside."""
        return sum(self.count(VerificationOutcome.REFUTED, v) for v in JUDGE_VERDICTS)

    def __add__(self, other: object) -> AgreementTable:
        """Refused. Two strata are two measurements (D1).

        `StratifiedCorrectnessReport` refuses the same way and for the same
        reason: a helpful `__add__` is how pooling happens without anyone
        deciding to pool.
        """
        raise StratumAggregationError(
            "agreement tables from different strata may not be added: correctness "
            "is reported per stratum and never aggregated (Chapter 2, §2.7.3, D1)"
        )

    __radd__ = __add__


def _group_by_item(
    records: Iterable[CorrectnessRecord],
) -> tuple[dict[str, dict[Instrument, CorrectnessRecord]], dict[str, VerifiabilityStratum]]:
    """Each item's two sides, with the two ways the input can be malformed.

    Both raise rather than pick: a duplicate record and an item filed under two
    strata are defects in whatever wrote them, and choosing one silently would
    put a number in a table that no record supports.
    """
    by_item: dict[str, dict[Instrument, CorrectnessRecord]] = {}
    strata: dict[str, VerifiabilityStratum] = {}
    for record in records:
        if record.instrument not in (Instrument.CAS, Instrument.LLM_JUDGE):
            continue
        seen = by_item.setdefault(record.item_id, {})
        if record.instrument in seen:
            raise PairingError(
                f"item {record.item_id!r} carries two {record.instrument.value} records; "
                "which one the table should use is not recoverable from here"
            )
        seen[record.instrument] = record
        previous = strata.setdefault(record.item_id, record.stratum)
        if previous is not record.stratum:
            raise PairingError(
                f"item {record.item_id!r} is filed under two strata "
                f"({previous.value} and {record.stratum.value}): an item belongs to "
                "exactly one (Chapter 2, §2.7.3)"
            )
    return by_item, strata


def cross_tabulate(
    records: Iterable[CorrectnessRecord],
) -> dict[VerifiabilityStratum, AgreementTable]:
    """One table per stratum, from the records a run wrote.

    Pairs each item's CAS record with its judge record. An item carrying only
    one of the two is counted in `n_unpaired` rather than dropped --- a silently
    shrinking denominator is how a run reports on fewer items than it ran.
    """
    by_item, strata = _group_by_item(records)

    counts: dict[VerifiabilityStratum, Counter[tuple[VerificationOutcome, JudgeVerdict]]] = {}
    unpaired: Counter[VerifiabilityStratum] = Counter()
    for item_id, sides in by_item.items():
        stratum = strata[item_id]
        cas = sides.get(Instrument.CAS)
        judge = sides.get(Instrument.LLM_JUDGE)
        if cas is None or judge is None:
            unpaired[stratum] += 1
            continue
        if cas.derivation is None:
            # The CAS row's `correct` is NOT a stand-in: it scores the final
            # step's claims, and crossing it with the judge's whole-solution
            # verdict is the comparison this module exists to refuse.
            unpaired[stratum] += 1
            continue
        counts.setdefault(stratum, Counter())[(cas.derivation, _verdict(judge.correct))] += 1

    # Declaration order, which is §2.7.3's order (fully, partially, not) and the
    # order the thesis reads them in. Sorting by `.value` would print them
    # alphabetically --- fully, not, partially --- which reads as an error.
    present = set(counts) | set(unpaired)
    tables: dict[VerifiabilityStratum, AgreementTable] = {}
    for stratum in (s for s in VerifiabilityStratum if s in present):
        tables[stratum] = AgreementTable(
            stratum=stratum,
            cells=dict(counts.get(stratum, Counter())),
            n_unpaired=unpaired[stratum],
        )
    return tables


def render(tables: Mapping[VerifiabilityStratum, AgreementTable]) -> str:
    """A plain-text table per stratum, printed one after another and never summed."""
    lines: list[str] = []
    for stratum, table in tables.items():
        lines.append(f"stratum: {stratum.value}   (paired items: {table.n_paired})")
        header = f"  {'CAS derivation':<16}" + "".join(f"{v:>11}" for v in JUDGE_VERDICTS)
        lines.append(header)
        for outcome in DERIVATION_OUTCOMES:
            row = "".join(f"{table.count(outcome, v):>11}" for v in JUDGE_VERDICTS)
            lines.append(f"  {outcome.value:<16}{row}")
        if table.n_unpaired:
            lines.append(f"  (unpaired, outside every cell: {table.n_unpaired})")
        cell = table.n_refuted_and_called_sound
        if table.n_refuted:
            lines.append(
                f"  refuted derivations the judge called sound: {cell} of {table.n_refuted}"
            )
        lines.append("")
    lines.append("Per stratum, never summed: the three tables are three measurements (D1).")
    return "\n".join(lines)
