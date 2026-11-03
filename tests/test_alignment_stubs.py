"""The three unimplemented alignment metrics must refuse, and nothing pinned it.

Found in an audit: `groundedness`, `syllabus_conformity` and
`notational_conformity` had no test of any kind. They *do* raise --- but nothing
in the suite said so, and this repository's first rule is that a number must
never be fabricated, "not as a placeholder, not as an illustration, not for
now". A later hand returning a plausible `AlignmentScore` from any of them to
make a pipeline run end to end would have broken no test.

The test is written by **discovery** rather than by listing the three names, so a
fourth metric added to `__all__` is covered the day it appears: an implemented
metric must be exercised somewhere, and an unimplemented one must refuse.
"""

from __future__ import annotations

import inspect

import pytest

from linalg_rag.evaluation import alignment
from linalg_rag.evaluation.alignment import (
    AlignmentScore,
    groundedness,
    notational_conformity,
    syllabus_conformity,
)
from linalg_rag.types import (
    ComponentProvenance,
    ContentRef,
    EvaluationItem,
    Instrument,
    Solution,
    SolutionStep,
    VerifiabilityStratum,
)

PROVENANCE = ComponentProvenance(component="agent", implementation="t", config_hash="h")

#: Metrics that refuse here. Each entry is the script that measures it instead,
#: which the refusal must name.
UNIMPLEMENTED = {
    "groundedness": "groundedness_ragas.py",
    "syllabus_conformity": "syllabus_judge.py",
    "notational_conformity": "notation_rules.py",
}


def item() -> EvaluationItem:
    return EvaluationItem(
        item_id="i1",
        topic="rank",
        stratum=VerifiabilityStratum.NOT,
        problem_ref=ContentRef(relative_path="problems/i1.tex", sha256="0" * 64),
    )


def solution() -> Solution:
    return Solution(
        solution_id="sol-1",
        item_id="i1",
        steps=(SolutionStep(step_index=0, statement="Rank is 2.", is_final=True),),
        provenance=PROVENANCE,
    )


class TestTheStubsRefuse:
    @pytest.mark.parametrize("metric", [groundedness, syllabus_conformity, notational_conformity])
    def test_it_raises_rather_than_returning_a_score(self, metric: object) -> None:
        """A stub that returned an `AlignmentScore` would put a fabricated number
        into the one place this thesis reports three dimensions it says are not
        reducible to one another."""
        with pytest.raises(NotImplementedError) as raised:
            metric(item(), solution())  # type: ignore[operator]
        assert not isinstance(raised.value, AlignmentScore)

    @pytest.mark.parametrize("name,token", sorted(UNIMPLEMENTED.items()))
    def test_the_refusal_names_the_script_that_measures_it(self, name: str, token: str) -> None:
        """A reader who hits the refusal must find where the figure is computed."""
        metric = getattr(alignment, name)
        with pytest.raises(NotImplementedError, match=token):
            metric(item(), solution())

    def test_syllabus_conformity_refuses_even_when_told_the_checklist_is_fine(self) -> None:
        """`allow_provisional` is a caveat about the checklist, not a switch that
        turns the metric on. Passing it must not change the refusal."""
        with pytest.raises(NotImplementedError):
            syllabus_conformity(item(), solution(), allow_provisional=True)

    def test_groundedness_refuses_even_with_retrieved_context(self) -> None:
        with pytest.raises(NotImplementedError):
            groundedness(item(), solution(), retrieved_chunk_ids=("c1", "c2"))


class TestTheCheckWouldHaveCaughtThem:
    """Falsify the guard: it must fail against a stub that returns a number."""

    def test_a_metric_returning_a_score_is_not_a_refusal(self) -> None:
        def fabricating(_item: EvaluationItem, _solution: Solution) -> AlignmentScore:
            return AlignmentScore(
                item_id="i1",
                solution_id="sol-1",
                metric="groundedness",
                value=0.87,
                instrument=Instrument.HUMAN,
                coder_id="nobody",
            )

        with pytest.raises(pytest.fail.Exception), pytest.raises(NotImplementedError):
            fabricating(item(), solution())


class TestEveryDeclaredMetricIsAccountedFor:
    def test_no_metric_escapes_this_file_or_the_suite(self) -> None:
        """Discovery, so a fourth metric cannot arrive untested and unnoticed."""
        declared = {
            name for name in alignment.__all__ if inspect.isfunction(getattr(alignment, name))
        }
        implemented = {"retrieval_attribution"}  # covered by tests/test_attribution.py
        assert declared == implemented | set(UNIMPLEMENTED), (
            "a metric in alignment.__all__ is neither pinned as unimplemented here "
            "nor listed as implemented and tested elsewhere"
        )
