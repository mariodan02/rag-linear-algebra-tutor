"""BM25 and the rank fusion: the arithmetic, and what must not be tuned."""

from __future__ import annotations

from typing import Any

import pytest

from linalg_rag.models.scripted_stub import ScriptedEmbeddingModel
from linalg_rag.retrieval.fusion import DEFAULT_RRF_CONSTANT, HybridRrfRetriever, fuse
from linalg_rag.retrieval.index_policy import ExcludedRoleInIndexError
from linalg_rag.retrieval.lexical import BM25Retriever, tokenise
from linalg_rag.types import (
    Chunk,
    ComponentProvenance,
    ContainedUnit,
    StructuralRole,
)

PROVENANCE = ComponentProvenance(component="chunker", implementation="t", config_hash="h")


def chunk(chunk_id: str, text: str, *, document_id: str = "gal", **kw: Any) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        text=text,
        ordinal=0,
        char_start=0,
        char_end=len(text),
        strategy=kw.pop("strategy", "fixed_size"),
        provenance=PROVENANCE,
        **kw,
    )


class TestTheTokeniser:
    def test_a_latex_command_and_the_bare_word_are_one_term(self) -> None:
        """The whole reason a lexical arm exists on this corpus: `\\det` and
        `det` are the same operator, and an encoder trained on prose treats
        neither as a word."""
        assert tokenise(r"\det A = 0") == tokenise("det a = 0") == ["det"]

    def test_accents_survive(self) -> None:
        assert "nullità" in tokenise("La nullità di A")

    def test_single_characters_are_dropped(self) -> None:
        """`A`, `x`, `n` are variables here: they match everything and
        distinguish nothing."""
        assert tokenise("A x n rango") == ["rango"]

    def test_digits_are_terms(self) -> None:
        assert tokenise("Teorema 12 di Rouché") == ["teorema", "12", "di", "rouché"]


class TestBM25:
    def index(self, *texts: str) -> BM25Retriever:
        retriever = BM25Retriever(top_k=3, max_k=10)
        retriever.build_index([chunk(f"c{i}", text) for i, text in enumerate(texts)])
        return retriever

    def test_a_rarer_term_weighs_more(self) -> None:
        """Without the idf, `di` would rank as loudly as `Rouché`."""
        retriever = self.index(
            "rouché capelli teorema",
            "teorema generale",
            "teorema noto",
            "teorema utile",
        )
        scores = retriever.scores("rouché teorema")
        assert scores["c0"] > scores["c1"]

    def test_the_term_frequency_saturates(self) -> None:
        """A chunk repeating a term ten times is not ten times as relevant;
        that saturation is what `k1` buys and why BM25 is not a term count."""
        retriever = self.index("rango " * 1, "rango " * 10)
        scores = retriever.scores("rango")
        assert scores["c1"] < 10 * scores["c0"]

    def test_a_longer_chunk_is_penalised_for_the_same_term(self) -> None:
        retriever = self.index("rango", "rango " + "parola " * 50)
        scores = retriever.scores("rango")
        assert scores["c0"] > scores["c1"]

    def test_a_chunk_sharing_no_term_is_absent_not_zero(self) -> None:
        """Absence is what lets a fusion tell `ranked last` from `not ranked`."""
        retriever = self.index("rango di una matrice", "geometria del piano")
        assert set(retriever.scores("rango")) == {"c0"}

    def test_ties_break_by_chunk_id_so_two_runs_agree(self) -> None:
        retriever = self.index("rango", "rango", "rango")
        first = [hit.chunk_id for hit in retriever.retrieve("rango", 3).hits]
        assert (
            first
            == ["c0", "c1", "c2"]
            == [hit.chunk_id for hit in retriever.retrieve("rango", 3).hits]
        )

    def test_k_above_the_matches_returns_fewer_and_does_not_pad(self) -> None:
        retriever = self.index("rango", "geometria")
        assert len(retriever.retrieve("rango", 10).hits) == 1

    def test_a_filter_narrows_before_the_cut(self) -> None:
        retriever = BM25Retriever(top_k=3, max_k=10)
        retriever.build_index(
            [
                chunk("c0", "rango di una matrice", document_id="esercizi"),
                chunk("c1", "rango e nullità", document_id="teoria"),
            ]
        )
        hits = retriever.retrieve("rango", 5, filters={"document_id": "teoria"}).hits
        assert [hit.chunk_id for hit in hits] == ["c1"]

    def test_an_unknown_filter_key_raises(self) -> None:
        retriever = self.index("rango")
        with pytest.raises(ValueError, match="unknown filter key"):
            retriever.retrieve("rango", 1, filters={"role": "theorem"})

    def test_scoring_before_building_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="before build_index"):
            BM25Retriever().scores("rango")

    def test_an_empty_index_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no chunks"):
            BM25Retriever().build_index([])

    def test_a_worked_solution_in_the_index_is_refused(self) -> None:
        """D45 is global: the lexical index must refuse what the dense one
        refuses, or a hybrid would match on material the other side cannot see."""
        excluded = chunk(
            "c0",
            "soluzione",
            contained_units=(ContainedUnit(unit_id="u0", role=StructuralRole.WORKED_SOLUTION),),
        )
        with pytest.raises(ExcludedRoleInIndexError):
            BM25Retriever().build_index([excluded])

    def test_the_indexed_text_can_be_replaced_and_the_chunk_is_not(self) -> None:
        """The heading arm (D97) must reach both sides of a hybrid, or the two
        would index different corpora."""
        retriever = BM25Retriever(top_k=3, max_k=10)
        block = chunk("c0", "enunciato")
        retriever.build_index([block], text_for={"c0": "autovalori\n\nenunciato"})
        assert set(retriever.scores("autovalori")) == {"c0"}
        assert block.text == "enunciato"


class TestTheFusion:
    def test_a_chunk_high_in_both_lists_wins(self) -> None:
        fused = fuse([["a", "b", "c"], ["b", "a", "c"]])
        assert max(fused, key=lambda key: fused[key]) in {"a", "b"}
        assert fused["c"] < fused["a"]

    def test_a_list_that_omits_a_chunk_contributes_nothing_for_it(self) -> None:
        fused = fuse([["a"], ["b"]])
        assert fused["a"] == fused["b"] == pytest.approx(1.0 / (DEFAULT_RRF_CONSTANT + 1))

    def test_an_empty_ranking_leaves_the_other_order_untouched(self) -> None:
        """The property that makes the hybrid safe when one side finds nothing:
        a query with no matching term must not flatten the dense order."""
        fused = fuse([["a", "b", "c"], []])
        assert sorted(fused, key=lambda key: -fused[key]) == ["a", "b", "c"]

    def test_the_constant_must_be_at_least_one(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            fuse([["a"]], constant=0)

    def test_rank_beats_score_scale(self) -> None:
        """Why fuse ranks at all: BM25 scores are unbounded and cosines are not,
        so a weighted sum would need a normalisation and a weight --- and D97
        forbids fitting either on the items the figures are reported over."""
        fused = fuse([["a", "b"], ["b", "a"]])
        assert fused["a"] == fused["b"]


class TestTheHybrid:
    def retriever(self, **kw: Any) -> HybridRrfRetriever:
        return HybridRrfRetriever(
            embedding_model=ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=32),
            top_k=3,
            max_k=10,
            candidates=10,
            **kw,
        )

    def test_a_candidate_depth_below_max_k_is_refused(self) -> None:
        """Otherwise the depth of the candidate lists, not `k`, decides how many
        chunks the fusion may return --- a cut-off nobody declared."""
        with pytest.raises(ValueError, match="at least max_k"):
            HybridRrfRetriever(
                embedding_model=ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=32),
                max_k=50,
                candidates=10,
            )

    def test_both_sides_index_the_same_chunks(self) -> None:
        retriever = self.retriever()
        report = retriever.build_index([chunk("c0", "rango"), chunk("c1", "geometria")])
        assert report.chunks_indexed == 2
        hits = retriever.retrieve("rango", 2).hits
        assert [hit.rank for hit in hits] == [0, 1]
        assert {hit.chunk_id for hit in hits} == {"c0", "c1"}

    def test_the_term_match_lifts_a_chunk_the_stub_vectors_do_not_favour(self) -> None:
        """The point of the arm: the scripted embedder encodes no semantics, so
        any ordering that tracks the query's terms came from the lexical side."""
        retriever = self.retriever()
        retriever.build_index(
            [chunk(f"c{i}", text) for i, text in enumerate(["geometria", "rouché capelli"])]
        )
        assert retriever.retrieve("rouché", 2).hits[0].chunk_id == "c1"

    def test_the_indexed_text_replacement_reaches_both_sides(self) -> None:
        retriever = self.retriever()
        block = chunk("c0", "enunciato")
        retriever.build_index([block], text_for={"c0": "autovalori\n\nenunciato"})
        assert retriever.retrieve("autovalori", 1).hits[0].chunk_id == "c0"
        assert block.text == "enunciato"
