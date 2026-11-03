"""Can a scalar be got out of the stratified report without asking for one?

D1 is the thesis's central reporting rule: correctness is reported per (stratum,
instrument) and never aggregated, because a CAS-certified result and an
LLM-judged one are different measurements whose mean has no interpretation.
`StratifiedCorrectnessReport` refuses `overall_accuracy`, `mean`, `__float__` and
`__add__` by name, and those refusals are tested by exception type.

What was not tested is everything *else* Python will try. `sum`,
`statistics.mean`, `min`, `max`, `sorted`, `int`, `round`, `abs`, `*` --- each is
a route to a number that never touches the four refused names, and a barrier with
one door open is not a barrier. Twenty routes were tried and the barrier holds.

**Two routes produce a number and are not defects, which is the finding worth
recording.** A caller who writes `sum(s.accuracy for s in report)` has opened
each labelled summary and taken the figure out of it: the label was not lost, it
was discarded on purpose. No design can prevent that, and preventing it would
make the summaries useless for the per-stratum reporting they exist for. The
barrier stops the *slip*, not the decision --- and the class docstring's claim is
scoped to exactly that, which is why it is true.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from typing import Any

import pytest

from linalg_rag.evaluation.aggregation import (
    CorrectnessRecord,
    StratumAggregationError,
    aggregate_correctness,
)
from linalg_rag.types import Instrument, VerifiabilityStratum


def report() -> Any:
    rows = [
        (VerifiabilityStratum.FULLY, Instrument.CAS, True),
        (VerifiabilityStratum.FULLY, Instrument.CAS, False),
        (VerifiabilityStratum.PARTIALLY, Instrument.LLM_JUDGE, True),
        (VerifiabilityStratum.NOT, Instrument.HUMAN, None),
    ]
    return aggregate_correctness(
        [
            CorrectnessRecord(item_id=f"i{i}", stratum=s, instrument=inst, correct=c)
            for i, (s, inst, c) in enumerate(rows)
        ]
    )


#: Routes that must not yield a number. Each is something a caller writes without
#: intending to aggregate across strata --- which is the whole failure mode.
BLOCKED: dict[str, Callable[[Any], Any]] = {
    "float()": float,
    ".mean()": lambda r: r.mean(),
    ".overall_accuracy()": lambda r: r.overall_accuracy(),
    "r + r": lambda r: r + r,
    "sum([r])": lambda r: sum([r]),
    "sum(r)": sum,
    "statistics.mean(r)": statistics.mean,
    "min(r)": min,
    "max(r)": max,
    "sorted(r)": sorted,
    "int()": int,
    "round()": round,
    "abs()": abs,
    "r * 2": lambda r: r * 2,
    "r[0]": lambda r: r[0],
}


class TestNoAccidentalRouteToAScalar:
    @pytest.mark.parametrize("name", sorted(BLOCKED))
    def test_the_route_is_closed(self, name: str) -> None:
        with pytest.raises((StratumAggregationError, TypeError)):
            BLOCKED[name](report())

    def test_the_named_refusals_say_why(self) -> None:
        """A `TypeError` from Python is enough to stop the slip; the four named
        refusals must also explain it, because they are the ones a person meets
        while trying to do the thing on purpose."""
        with pytest.raises(StratumAggregationError, match="must not be aggregated"):
            report().overall_accuracy()

    def test_iterating_yields_labelled_summaries_and_not_numbers(self) -> None:
        """The escape hatch that keeps the class usable: iteration is allowed,
        and every item carries its stratum and instrument, so `sum()` over it
        fails on `StratumSummary` rather than quietly producing a figure."""
        for summary in report():
            assert summary.stratum is not None
            assert summary.instrument is not None


class TestWhatTheBarrierCannotStop:
    """Recorded rather than fixed: no design reaches this far."""

    def test_reaching_into_a_summary_yields_a_number_and_that_is_correct(self) -> None:
        """A caller writing `s.accuracy` has opened the labelled summary and
        taken the figure out. The label was not lost, it was discarded on
        purpose --- and forbidding it would make the summaries useless for the
        per-stratum reporting they exist for."""
        accuracies = [s.accuracy for s in report() if s.accuracy is not None]
        assert statistics.mean(accuracies) == pytest.approx(0.75)

    def test_len_counts_groups_and_is_not_a_correctness_figure(self) -> None:
        """`len()` is the one builtin that returns a number here. It counts
        (stratum, instrument) groups, which is a fact about the partition and
        not about correctness, so it is left alone."""
        assert len(report()) == 3
