"""Stratified correctness reporting, and the refusal to collapse it.

Methodological requirement (thesis §2.7.3): *correctness is reported
per verifiability stratum, never aggregated*. A CAS-certified determinant and an
LLM-judged proof sketch are different kinds of measurement; averaging them
produces a number that means nothing but looks authoritative, and a headline
result computed that way would be a defect in the thesis, not in a chart.

So the refusal is a hard error, not a warning. Every path that could produce a
cross-stratum or cross-instrument scalar raises
:class:`StratumAggregationError`, including ``float()``, ``sum()`` and the
arithmetic operators --- the ways an aggregation happens by accident rather than
on purpose.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any

from pydantic import Field

from linalg_rag.types import (
    FrozenModel,
    Instrument,
    VerifiabilityStratum,
    VerificationOutcome,
    worst_outcome,
)

__all__ = [
    "CorrectnessRecord",
    "StratifiedCorrectnessReport",
    "StratumAggregationError",
    "StratumKey",
    "StratumSummary",
    "aggregate_correctness",
    "assert_single_stratum",
    "solution_correctness",
]


class StratumAggregationError(TypeError):
    """Raised on any attempt to combine correctness across strata or instruments.

    Subclasses ``TypeError`` so that ``sum()``, ``float()`` and the arithmetic
    protocol surface it naturally rather than through a bare exception nobody
    expected.
    """


class CorrectnessRecord(FrozenModel):
    """One item's correctness judgement, tagged with how it was reached.

    ``correct`` is ``bool | None``: ``None`` means undecided --- an abstained
    verification or a judge that declined to commit. Undecided is counted and
    reported separately, never folded into either side. Folding it into
    "incorrect" would inflate the error rate attributed to the generator; folding
    it into "correct" would inflate reliability.
    """

    item_id: str
    stratum: VerifiabilityStratum
    instrument: Instrument
    correct: bool | None
    # The derivation's own outcome, reported beside `correct` and never folded
    # into it (D21). A right answer reached through a refuted step is counted as
    # correct *and* carries REFUTED here; the size of that cell is what RQ3 is
    # about, so dropping this column would discard the finding.
    derivation: VerificationOutcome | None = None
    note: str | None = None


class StratumKey(FrozenModel):
    """The reporting unit: one stratum measured by one instrument."""

    stratum: VerifiabilityStratum
    instrument: Instrument


class StratumSummary(FrozenModel):
    """Counts for one (stratum, instrument) pair.

    There is no ``accuracy`` across pairs anywhere in this module; ``accuracy``
    here is scoped to a single pair by construction.
    """

    stratum: VerifiabilityStratum
    instrument: Instrument
    n_items: int = Field(ge=0)
    n_correct: int = Field(ge=0)
    n_incorrect: int = Field(ge=0)
    n_undecided: int = Field(ge=0)

    @property
    def n_decided(self) -> int:
        return self.n_correct + self.n_incorrect

    @property
    def accuracy(self) -> float | None:
        """Correct over *decided*, or ``None`` if nothing was decided.

        DESIGN: the denominator excludes undecided items, and ``n_undecided`` is
        reported alongside so the exclusion is visible. Putting undecided items
        in the denominator would silently mix "the system was wrong" with "the
        instrument could not tell" --- the exact conflation the ABSTAINED outcome
        exists to prevent. Any table generated from this must print
        ``n_undecided`` next to ``accuracy``.
        """
        if self.n_decided == 0:
            return None
        return self.n_correct / self.n_decided

    @property
    def undecided_rate(self) -> float | None:
        if self.n_items == 0:
            return None
        return self.n_undecided / self.n_items


class StratifiedCorrectnessReport:
    """Per-(stratum, instrument) summaries, with aggregation refused.

    Not a pydantic model: the point of this class is the behaviour of its
    ``__float__``/``__add__``/``__iter__`` surface, and a model would invite
    ``.model_dump()`` followed by a mean over the dumped values. Use
    :meth:`as_rows` to serialise --- it produces rows that are already labelled
    by stratum and instrument, so a downstream table cannot lose the split.
    """

    def __init__(self, summaries: Iterable[StratumSummary]) -> None:
        self._summaries: tuple[StratumSummary, ...] = tuple(summaries)
        seen: set[tuple[str, str]] = set()
        for summary in self._summaries:
            key = (summary.stratum.value, summary.instrument.value)
            if key in seen:
                raise ValueError(f"duplicate summary for {key}")
            seen.add(key)

    # -- access -----------------------------------------------------------

    @property
    def summaries(self) -> tuple[StratumSummary, ...]:
        return self._summaries

    def for_stratum(self, stratum: VerifiabilityStratum) -> tuple[StratumSummary, ...]:
        return tuple(s for s in self._summaries if s.stratum is stratum)

    def get(
        self,
        stratum: VerifiabilityStratum,
        instrument: Instrument,
    ) -> StratumSummary | None:
        for summary in self._summaries:
            if summary.stratum is stratum and summary.instrument is instrument:
                return summary
        return None

    def strata(self) -> tuple[VerifiabilityStratum, ...]:
        seen: list[VerifiabilityStratum] = []
        for summary in self._summaries:
            if summary.stratum not in seen:
                seen.append(summary.stratum)
        return tuple(seen)

    def as_rows(self) -> list[dict[str, Any]]:
        """Serialisable rows, each carrying its own stratum and instrument label."""
        return [
            {
                "stratum": s.stratum.value,
                "instrument": s.instrument.value,
                "n_items": s.n_items,
                "n_correct": s.n_correct,
                "n_incorrect": s.n_incorrect,
                "n_undecided": s.n_undecided,
                "accuracy_over_decided": s.accuracy,
                "undecided_rate": s.undecided_rate,
            }
            for s in self._summaries
        ]

    def __len__(self) -> int:
        return len(self._summaries)

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{s.stratum.value}/{s.instrument.value}:{s.n_items}" for s in self._summaries
        )
        return f"StratifiedCorrectnessReport({parts})"

    # -- refusals ---------------------------------------------------------

    _REFUSAL = (
        "correctness must not be aggregated across verifiability strata or across "
        "instruments: a CAS-certified result and an LLM-judged one are different "
        "measurements and their mean has no interpretation. Report per stratum "
        "(see StratifiedCorrectnessReport.as_rows)."
    )

    def overall_accuracy(self) -> float:
        raise StratumAggregationError(self._REFUSAL)

    def mean(self) -> float:
        raise StratumAggregationError(self._REFUSAL)

    def __float__(self) -> float:
        raise StratumAggregationError(self._REFUSAL)

    def __add__(self, other: object) -> StratifiedCorrectnessReport:
        raise StratumAggregationError(self._REFUSAL)

    __radd__ = __add__

    def __iter__(self) -> Iterator[StratumSummary]:
        """Iteration is allowed, but only over labelled summaries.

        Each yielded item carries its stratum and instrument, so ``sum()`` over
        this iterator fails on ``StratumSummary`` rather than quietly producing a
        number.
        """
        return iter(self._summaries)


def assert_single_stratum(records: Sequence[CorrectnessRecord]) -> StratumKey:
    """Return the shared (stratum, instrument) key, or raise.

    Call this before computing any scalar over a set of records. It is the guard
    that makes "no cross-stratum scalar" checkable at the point where a scalar is
    about to be produced.
    """
    keys = {(r.stratum, r.instrument) for r in records}
    if not keys:
        raise ValueError("no records to summarise")
    if len(keys) > 1:
        listed = ", ".join(sorted(f"{s.value}/{i.value}" for s, i in keys))
        raise StratumAggregationError(
            f"records span multiple (stratum, instrument) groups: {listed}. "
            + StratifiedCorrectnessReport._REFUSAL
        )
    stratum, instrument = next(iter(keys))
    return StratumKey(stratum=stratum, instrument=instrument)


def aggregate_correctness(
    records: Sequence[CorrectnessRecord],
) -> StratifiedCorrectnessReport:
    """Group records by (stratum, instrument) and count. Never averages across groups."""
    grouped: dict[tuple[VerifiabilityStratum, Instrument], list[CorrectnessRecord]] = defaultdict(
        list
    )
    seen_items: dict[str, tuple[VerifiabilityStratum, Instrument]] = {}

    for record in records:
        key = (record.stratum, record.instrument)
        previous = seen_items.get(record.item_id)
        if previous is not None and previous[0] is not record.stratum:
            raise ValueError(
                f"item {record.item_id!r} appears under two strata "
                f"({previous[0].value}, {record.stratum.value}): an item belongs to "
                "exactly one stratum, fixed at curation time"
            )
        seen_items[record.item_id] = key
        grouped[key].append(record)

    summaries = [
        StratumSummary(
            stratum=stratum,
            instrument=instrument,
            n_items=len(group),
            n_correct=sum(1 for r in group if r.correct is True),
            n_incorrect=sum(1 for r in group if r.correct is False),
            n_undecided=sum(1 for r in group if r.correct is None),
        )
        for (stratum, instrument), group in sorted(
            grouped.items(), key=lambda kv: (kv[0][0].value, kv[0][1].value)
        )
    ]
    return StratifiedCorrectnessReport(summaries)


def solution_correctness(
    item_id: str,
    stratum: VerifiabilityStratum,
    outcomes: Mapping[str, VerificationOutcome],
    *,
    final_claim_ids: Collection[str],
    instrument: Instrument = Instrument.CAS,
) -> CorrectnessRecord:
    """Reduce per-claim verification outcomes to one record for the item.

    **The final answer decides correctness; the derivation is reported beside
    it** (D21). An item is correct when the claims of its final step are
    verified, whatever happened earlier, and `derivation` carries the
    worst-outcome over *all* claims so that a right answer from a wrong
    derivation is visible rather than absorbed.

    The two are deliberately not combined. Letting the derivation decide would
    make the headline number incomparable with every published benchmark figure;
    letting the answer alone be recorded would discard exactly the observation
    RQ3 exists to make. Reporting both leaves the *gap between them* as the
    finding, which is the same reasoning D4 applies to the judge and the CAS.

    ``correct`` is ``None`` when the final answer was not decided --- abstained
    or errored. Forcing it to ``False`` would report the verifier's blind spot as
    the generator's mistake (D2, D7).

    ``final_claim_ids`` is required rather than inferred: which step is final is
    a property of the ``Solution``, and guessing it here (the last claim? the
    highest index?) would put a reporting rule in a place nobody would look for
    one.
    """
    if not outcomes:
        raise ValueError(
            f"item {item_id!r} has no claim outcomes; an item with nothing to check is "
            "not an item this instrument can score"
        )
    unknown = sorted(set(final_claim_ids) - set(outcomes))
    if unknown:
        raise ValueError(f"item {item_id!r} names final claims with no outcome: {unknown}")

    derivation = worst_outcome(list(outcomes.values()))

    final = [outcomes[claim_id] for claim_id in final_claim_ids]
    if not final:
        # No final claim at all: the solution never stated an answer in a form
        # the CAS could read. Undecided, not incorrect.
        return CorrectnessRecord(
            item_id=item_id,
            stratum=stratum,
            instrument=instrument,
            correct=None,
            derivation=derivation,
            note="no claim was marked as the final answer",
        )

    answer = worst_outcome(final)
    if answer is VerificationOutcome.VERIFIED:
        correct: bool | None = True
    elif answer is VerificationOutcome.REFUTED:
        correct = False
    else:
        correct = None

    note = None
    if correct is True and derivation is not VerificationOutcome.VERIFIED:
        note = (
            f"the final answer verified but the derivation is "
            f"{derivation.value if derivation else 'unknown'}"
        )
    return CorrectnessRecord(
        item_id=item_id,
        stratum=stratum,
        instrument=instrument,
        correct=correct,
        derivation=derivation,
        note=note,
    )
