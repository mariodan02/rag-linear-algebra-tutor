"""Relevance judgements: the projection, the two recalls, and the exclusion (D55).

The defect these exist for is one sentence long: `precision_at_k` returns
``0.0`` for an item with no relevant document, so an unjudged item that reaches a
mean measures the book author's citation habits while looking like a property of
the retriever. Everything below either prevents that or pins the difference
between the two recalls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from linalg_rag.evaluation.relevance import (
    RelevanceError,
    load_relevance,
    project_to_chunks,
    relevant_units_in,
    summarise_retrieval,
    unit_recall_at_k,
)
from linalg_rag.types import (
    Chunk,
    ComponentProvenance,
    ContainedUnit,
    SeveranceSide,
    SeveredUnit,
    StructuralRole,
)

ROOT = Path(__file__).resolve().parent.parent
SHIPPED = ROOT / "eval_sets" / "gal" / "relevance.yaml"

PROVENANCE = ComponentProvenance(component="chunker", implementation="t", config_hash="h")


def chunk(
    chunk_id: str, *, contained: tuple[str, ...] = (), severed: tuple[Any, ...] = ()
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="d",
        text="x" * 50,
        ordinal=0,
        char_start=0,
        char_end=50,
        strategy="fixed_size",
        contained_units=tuple(
            ContainedUnit(unit_id=unit_id, role=StructuralRole.THEOREM) for unit_id in contained
        ),
        severed_units=severed,
        provenance=PROVENANCE,
    )


def cut(unit_id: str, retained: int, total: int) -> SeveredUnit:
    return SeveredUnit(
        unit_id=unit_id,
        role=StructuralRole.THEOREM,
        side=SeveranceSide.BOTH,
        retained_characters=retained,
        unit_characters=total,
    )


class TestTheProjection:
    def test_a_contained_unit_scores_one(self) -> None:
        grades = project_to_chunks(["u1"], [chunk("c1", contained=("u1",))])
        assert grades == {"c1": 1.0}

    def test_a_cut_unit_scores_the_fraction_it_retains(self) -> None:
        """Not a threshold anybody chose --- the chunker already measured it.

        Containment alone cannot define relevance here: relevant units run to
        2,918 characters and 249 of 260 exceed a 256-character chunk, so a
        containment rule would empty the judged sample in exactly the small-chunk
        arms and leave RQ1 comparing its arms on different samples.
        """
        grades = project_to_chunks(["u1"], [chunk("c1", severed=(cut("u1", 25, 100),))])
        assert grades == {"c1": 0.25}

    def test_a_chunk_holding_two_units_takes_the_larger_share_not_the_sum(self) -> None:
        """Summing would let a chunk clipping three theorems outrank one holding
        a whole theorem, while carrying less of any of them."""
        one = chunk("c1", severed=(cut("u1", 30, 100), cut("u2", 40, 100)))
        assert project_to_chunks(["u1", "u2"], [one]) == {"c1": 0.4}

    def test_chunks_with_nothing_relevant_are_absent_rather_than_zero(self) -> None:
        grades = project_to_chunks(["u1"], [chunk("c1", contained=("other",)), chunk("c2")])
        assert grades == {}

    def test_a_unit_both_contained_and_cut_by_different_chunks(self) -> None:
        chunks = [chunk("c1", contained=("u1",)), chunk("c2", severed=(cut("u1", 10, 100),))]
        assert project_to_chunks(["u1"], chunks) == {"c1": 1.0, "c2": 0.1}

    def test_relevant_units_in_ignores_units_nobody_asked_about(self) -> None:
        held = relevant_units_in(chunk("c1", contained=("u1", "u2")), ["u2"])
        assert held == {"u2": 1.0}


class TestTheTwoRecalls:
    """The confound, pinned as a difference rather than described in prose."""

    def fragmented(self, pieces: int) -> list[Chunk]:
        """One relevant unit spread over ``pieces`` chunks, as a smaller chunk
        size would spread it."""
        return [chunk(f"c{i}", severed=(cut("u1", 100 // pieces, 100),)) for i in range(pieces)]

    def test_unit_recall_does_not_move_when_fragmentation_does(self) -> None:
        """Measured on the real corpus: relevant chunks per item go 6.8 -> 10.0
        -> 16.8 as chunk size falls from 1000 to 256, while relevant units stay
        at 3.3. Chunk-level recall at fixed k falls with the first column and
        would be read as a chunking finding."""
        for pieces in (1, 2, 4):
            chunks = self.fragmented(pieces)
            retrieved = [c.chunk_id for c in chunks]
            assert unit_recall_at_k(retrieved, ["u1"], chunks, k=len(chunks)) == 1.0

    def test_one_retrieved_piece_already_recalls_the_unit(self) -> None:
        chunks = self.fragmented(4)
        assert unit_recall_at_k(["c0"], ["u1"], chunks, k=1) == 1.0

    def test_half_the_units_is_half_the_recall(self) -> None:
        chunks = [chunk("c1", contained=("u1",)), chunk("c2", contained=("u2",))]
        assert unit_recall_at_k(["c1"], ["u1", "u2"], chunks, k=1) == 0.5

    def test_no_relevant_unit_is_undefined_not_zero(self) -> None:
        """D7: reporting 0.0 for an undefined rate is a fabricated measurement."""
        assert unit_recall_at_k(["c1"], [], [chunk("c1")], k=1) is None

    def test_duplicate_ids_are_refused(self) -> None:
        """`retrieval_metrics` refuses them too; a ranking with one twice is
        ill-defined and must not differ between the two implementations."""
        with pytest.raises(ValueError, match="duplicate"):
            unit_recall_at_k(["c1", "c1"], ["u1"], [chunk("c1")], k=2)

    def test_k_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="k must be"):
            unit_recall_at_k(["c1"], ["u1"], [chunk("c1")], k=0)

    def test_a_retrieved_id_the_index_does_not_hold_is_simply_not_relevant(self) -> None:
        assert unit_recall_at_k(["ghost"], ["u1"], [chunk("c1", contained=("u1",))], k=1) == 0.0


class TestTheLoader:
    def payload(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "version": 1,
            "source_document": "gal_libro_esercizi_2011",
            "provenance": "author_citations",
            "judgements": {"i1": [{"unit_id": "u1", "label": "teor 8", "name": "T"}]},
            "excluded": {"i2": {"reason": "no_solution"}},
        }
        base.update(overrides)
        return base

    def write(self, tmp_path: Path, payload: dict[str, Any]) -> Path:
        path = tmp_path / "relevance.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return path

    def test_a_foreign_provenance_is_refused(self, tmp_path: Path) -> None:
        """A set built another way answers a different question, and no figure
        computed from it would say so."""
        path = self.write(tmp_path, self.payload(provenance="expert_annotated"))
        with pytest.raises(RelevanceError, match="author_citations"):
            load_relevance(path)

    def test_an_item_cannot_be_both_judged_and_excluded(self, tmp_path: Path) -> None:
        path = self.write(
            tmp_path,
            self.payload(excluded={"i1": {"reason": "no_solution"}}),
        )
        with pytest.raises(RelevanceError, match="both judged and excluded"):
            load_relevance(path)

    def test_a_missing_file_says_so(self, tmp_path: Path) -> None:
        with pytest.raises(RelevanceError, match="no relevance judgements"):
            load_relevance(tmp_path / "absent.yaml")


class TestTheSummary:
    def judgements(self) -> Any:
        return load_relevance(SHIPPED)

    def test_scoring_an_unjudged_item_is_refused(self) -> None:
        """THE defect. `precision_at_k` divides by k, so an unjudged item
        contributes a real 0.0 and drags the mean --- measuring the author's
        citations while looking like the retriever."""
        judgements = self.judgements()
        unjudged = next(iter(judgements.excluded))
        with pytest.raises(RelevanceError, match="no judgement were scored"):
            summarise_retrieval({unjudged: {"ndcg": 0.0}}, judgements, k=5)

    def test_none_is_dropped_from_a_mean_and_counted(self) -> None:
        """D7 again, one layer up: an undefined per-item metric must not become
        a zero in the mean, and the count is what makes the drop visible."""
        judgements = self.judgements()
        judged = list(judgements.judged_items())[:3]
        per_item = {
            judged[0]: {"ndcg": 1.0, "unit_recall": 1.0},
            judged[1]: {"ndcg": None, "unit_recall": 0.0},
            judged[2]: {"ndcg": 0.0, "unit_recall": None},
        }
        summary = summarise_retrieval(per_item, judgements, k=5)
        assert summary.mean_ndcg_over_judged == 0.5
        assert summary.n_scored_by_metric["ndcg"] == 2
        assert summary.n_scored_by_metric["unit_recall"] == 2

    def test_the_excluded_count_and_its_reasons_travel_with_the_rate(self) -> None:
        """`StratumSummary` sets the convention: a rate whose denominator is not
        the whole set carries the exclusion beside it, and the key says which
        denominator it used."""
        judgements = self.judgements()
        summary = summarise_retrieval({}, judgements, k=5)
        assert summary.n_excluded_no_judgement == len(judgements.excluded)
        assert set(summary.excluded_by_reason) == {
            "no_solution",
            "solution_cites_nothing",
            "citations_name_no_result",
        }
        assert sum(summary.excluded_by_reason.values()) == summary.n_excluded_no_judgement
        assert summary.excluded_rate is not None


class TestTheHitRate:
    """The recall alone mis-pictures a corpus with several relevant units.

    This one judges 3.35 relevant units per item on average, so an item handed
    one of its three scores 0.33 --- and a reader takes 0.33 for "a third of an
    answer" when it is "one of the three things it needed". Both figures are
    reported, and the tests below pin the three ways the second could lie.
    """

    def judgements(self) -> Any:
        return load_relevance(SHIPPED)

    def test_any_relevant_unit_at_all_counts_as_a_hit(self) -> None:
        judgements = self.judgements()
        judged = list(judgements.judged_items())[:4]
        per_item = {
            judged[0]: {"unit_recall": 1.0},
            judged[1]: {"unit_recall": 0.25},
            judged[2]: {"unit_recall": 0.0},
            judged[3]: {"unit_recall": 0.0},
        }
        summary = summarise_retrieval(per_item, judgements, k=5)
        assert summary.unit_hit_rate_over_judged == 0.5
        assert summary.mean_unit_recall_over_judged == 0.3125
        assert summary.n_scored_by_metric["unit_hit"] == 4

    def test_it_never_falls_below_the_recall_it_accompanies(self) -> None:
        """The property that makes it worth reporting: on the same items the
        hit rate is the recall's upper bound, so a low hit rate cannot be
        explained away as fragmentation of the judgements."""
        judgements = self.judgements()
        judged = list(judgements.judged_items())[:5]
        per_item = {
            item: {"unit_recall": recall}
            for item, recall in zip(judged, (0.0, 0.2, 0.5, 0.75, 1.0), strict=True)
        }
        summary = summarise_retrieval(per_item, judgements, k=5)
        assert summary.mean_unit_recall_over_judged is not None
        assert summary.unit_hit_rate_over_judged is not None
        assert summary.unit_hit_rate_over_judged >= summary.mean_unit_recall_over_judged

    def test_an_undefined_recall_is_not_a_miss(self) -> None:
        """D7: an item with no relevant unit has no recall and no hit either.
        Counting it as a miss would report the author's citation habits as a
        retrieval failure --- the same defect the unjudged-item guard exists for."""
        judgements = self.judgements()
        judged = list(judgements.judged_items())[:3]
        per_item = {
            judged[0]: {"unit_recall": 1.0},
            judged[1]: {"unit_recall": None},
            judged[2]: {"unit_recall": None},
        }
        summary = summarise_retrieval(per_item, judgements, k=5)
        assert summary.unit_hit_rate_over_judged == 1.0
        assert summary.n_scored_by_metric["unit_hit"] == 1

    def test_no_item_at_all_leaves_it_undefined(self) -> None:
        summary = summarise_retrieval({}, self.judgements(), k=5)
        assert summary.unit_hit_rate_over_judged is None
        assert summary.n_scored_by_metric["unit_hit"] == 0


class TestTheShippedJudgements:
    @pytest.mark.skipif(not SHIPPED.is_file(), reason="built from the corpus")
    def test_it_loads_and_covers_what_the_builder_reported(self) -> None:
        judgements = load_relevance(SHIPPED)
        assert len(judgements.judgements) == 287
        assert len(judgements.excluded) == 25

    @pytest.mark.skipif(not SHIPPED.is_file(), reason="built from the corpus")
    def test_every_judged_item_exists_in_the_evaluation_set(self) -> None:
        """A judgement for an item nobody scores is a judgement nobody reads."""
        items = yaml.safe_load((ROOT / "eval_sets/gal/items.yaml").read_text(encoding="utf-8"))
        known = {item["item_id"] for item in items["items"]}
        judgements = load_relevance(SHIPPED)
        assert set(judgements.judgements) <= known
        assert set(judgements.excluded) <= known
        assert set(judgements.judgements) | set(judgements.excluded) == known

    @pytest.mark.skipif(not SHIPPED.is_file(), reason="built from the corpus")
    def test_it_carries_no_corpus_text(self) -> None:
        """Versioned, and item text is derived and stays out of git (D47). Labels
        and index names only --- the same names `checklist.yaml` already holds."""
        text = SHIPPED.read_text(encoding="utf-8")
        for markup in (r"\begin{", r"\left(", r"\frac{", "TCIMACRO"):
            assert markup not in text, markup
