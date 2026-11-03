"""The exact index and its agent face (D52).

Each test names a defect rather than a behaviour. Two are worth reading before
the rest:

* **ties break by chunk id.** `np.argsort` is not stable, so equal scores would
  come back in whatever order the sort's pivots produced, two runs of one config
  would return different chunks, and RQ1 would be measuring numpy's internals;
* **`invoke` never raises**, including on `k=True` --- `isinstance(True, int)` is
  True, so a bare integer check accepts a boolean and silently retrieves one
  result.
"""

from __future__ import annotations

from typing import Any

import pytest

from linalg_rag.models.scripted_stub import ScriptedEmbeddingModel
from linalg_rag.protocols import EmbeddingOutput
from linalg_rag.retrieval.exact_index import (
    TOOL_NAME,
    ExactNumpyRetriever,
    IndexNotBuiltError,
)
from linalg_rag.retrieval.index_policy import ExcludedRoleInIndexError
from linalg_rag.types import (
    Chunk,
    ComponentProvenance,
    ContainedUnit,
    SeveranceSide,
    SeveredUnit,
    StructuralRole,
)

PROVENANCE = ComponentProvenance(component="chunker", implementation="t", config_hash="h")


def chunk(chunk_id: str, text: str = "materiale", *, document_id: str = "gal", **kw: Any) -> Chunk:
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


class FixedEmbedder:
    """Returns vectors the test dictates, so a ranking has a known answer."""

    model_id = "fixed-test-embedder"
    model_version: str | None = None

    def __init__(self, vectors: dict[str, tuple[float, ...]], dimension: int = 2) -> None:
        self._vectors = vectors
        self.dimension = dimension
        self._provenance = ComponentProvenance(
            component="embedding_model", implementation="t", config_hash="h"
        )

    def _out(self, texts: list[str]) -> EmbeddingOutput:
        return EmbeddingOutput(
            vectors=tuple(self._vectors[text] for text in texts), provenance=self._provenance
        )

    def embed_documents(self, texts: Any) -> EmbeddingOutput:
        return self._out(list(texts))

    def embed_query(self, text: str) -> EmbeddingOutput:
        return self._out([text])


def stub_retriever(**kw: Any) -> ExactNumpyRetriever:
    return ExactNumpyRetriever(
        embedding_model=ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=32), **kw
    )


class TestRanking:
    def retriever(self) -> ExactNumpyRetriever:
        vectors = {
            "a": (1.0, 0.0),
            "b": (0.0, 1.0),
            "q": (1.0, 0.0),
        }
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder(vectors))
        r.build_index([chunk("c1", "a"), chunk("c2", "b")])
        return r

    def test_the_nearer_vector_ranks_first_and_ranks_start_at_zero(self) -> None:
        hits = self.retriever().retrieve("q", 2).hits
        assert [hit.chunk_id for hit in hits] == ["c1", "c2"]
        assert [hit.rank for hit in hits] == [0, 1]

    def test_ties_break_by_chunk_id_so_two_runs_agree(self) -> None:
        """Without this the order is numpy's pivot order and RQ1 measures it."""
        vectors = {"same": (1.0, 0.0), "q": (1.0, 0.0)}
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder(vectors))
        r.build_index([chunk(f"c{i}", "same") for i in (3, 1, 2)])
        first = [hit.chunk_id for hit in r.retrieve("q", 3).hits]
        assert first == ["c1", "c2", "c3"] == [hit.chunk_id for hit in r.retrieve("q", 3).hits]

    def test_k_above_the_index_returns_fewer_and_does_not_pad(self) -> None:
        """`precision_at_k` divides by k, so a short list depresses precision on
        purpose; padding would hide a corpus too small to answer at that k."""
        assert len(self.retriever().retrieve("q", 99).hits) == 2

    def test_hits_carry_no_chunk_unless_asked(self) -> None:
        """`safety.carries_corpus_content` is shallow, so a result quietly
        holding chunks was invisible to it; attaching them is deliberate."""
        assert all(hit.chunk is None for hit in self.retriever().retrieve("q", 2).hits)


class TestTheEmbeddedTextCanCarryContext:
    """`text_for` is how `retrieval.context_headers` reaches the embedder
    without touching `Chunk.text`, which must stay the slice of the source it
    names (D96's sibling problem: the level is low, and a heading is context the
    chunk does not repeat)."""

    def test_the_replacement_is_what_gets_embedded(self) -> None:
        vectors = {"Autovalori\n\nmateriale": (1.0, 0.0), "q": (1.0, 0.0)}
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder(vectors))
        # FixedEmbedder raises on a text it was not given, so this passing at
        # all is the assertion: the plain chunk text was never sent.
        r.build_index([chunk("c1")], text_for={"c1": "Autovalori\n\nmateriale"})
        assert [hit.chunk_id for hit in r.retrieve("q", 1).hits] == ["c1"]

    def test_a_chunk_the_map_misses_keeps_its_own_text(self) -> None:
        vectors = {"materiale": (1.0, 0.0), "Cap\n\nmateriale": (0.0, 1.0), "q": (1.0, 0.0)}
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder(vectors))
        r.build_index([chunk("c1"), chunk("c2")], text_for={"c2": "Cap\n\nmateriale"})
        assert [hit.chunk_id for hit in r.retrieve("q", 2).hits] == ["c1", "c2"]

    def test_the_chunk_the_index_hands_back_is_unchanged(self) -> None:
        vectors = {"Cap\n\nmateriale": (1.0, 0.0), "q": (1.0, 0.0)}
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder(vectors), attach_chunks=True)
        r.build_index([chunk("c1")], text_for={"c1": "Cap\n\nmateriale"})
        hit = r.retrieve("q", 1).hits[0]
        assert hit.chunk is not None and hit.chunk.text == "materiale"

    def test_an_augmented_index_says_so_in_its_provenance(self) -> None:
        """An index built on augmented text is not the same index, and a results
        file that did not record it would compare two things under one label."""
        vectors = {"Cap\n\nmateriale": (1.0, 0.0), "materiale": (0.0, 1.0)}
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder(vectors))
        report = r.build_index([chunk("c1"), chunk("c2")], text_for={"c1": "Cap\n\nmateriale"})
        assert "augmented for 1 of 2" in str(report.provenance.parameters)

    def test_a_plain_index_says_it_embedded_the_chunk_text(self) -> None:
        vectors = {"materiale": (1.0, 0.0)}
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder(vectors))
        report = r.build_index([chunk("c1")])
        assert "chunk text" in str(report.provenance.parameters)


class TestRefusals:
    def test_retrieve_before_build(self) -> None:
        """Returning nothing would read as a corpus with nothing relevant."""
        with pytest.raises(IndexNotBuiltError):
            stub_retriever().retrieve("q", 1)

    def test_an_empty_index_is_a_configuration_error(self) -> None:
        with pytest.raises(ValueError, match="no chunks"):
            stub_retriever().build_index([])

    def test_duplicate_chunk_ids_are_caught_where_they_are_created(self) -> None:
        """`precision_at_k` refuses a ranking holding one twice, so an
        undetected duplicate would crash inside a metric at the far end of a long
        run with a message about ranking."""
        with pytest.raises(ValueError, match="precision_at_k"):
            stub_retriever().build_index([chunk("c1"), chunk("c1", "altro")])

    def test_k_below_one(self) -> None:
        r = stub_retriever()
        r.build_index([chunk("c1")])
        with pytest.raises(ValueError, match="k must be"):
            r.retrieve("q", 0)

    def test_a_zero_vector_is_refused_rather_than_ranked_arbitrarily(self) -> None:
        """Under dot-product cosine it ties with everything and would look like a
        result while being a division by zero."""
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder({"a": (0.0, 0.0)}))
        with pytest.raises(ValueError, match="zero vector"):
            r.build_index([chunk("c1", "a")])

    def test_a_wrong_length_vector_is_refused(self) -> None:
        r = ExactNumpyRetriever(embedding_model=FixedEmbedder({"a": (1.0, 0.0, 0.0)}, dimension=2))
        with pytest.raises(ValueError, match="wrong length"):
            r.build_index([chunk("c1", "a")])

    def test_a_chunk_carrying_an_excluded_role_stops_the_build(self) -> None:
        """D45. A detector for a pipeline that skipped `indexable_chunks`, not a
        second enforcement point --- dropping it silently would leave the
        reported exclusion counts wrong with nothing able to notice."""
        solution = ContainedUnit(unit_id="s1", role=StructuralRole.WORKED_SOLUTION)
        with pytest.raises(ExcludedRoleInIndexError, match="D45"):
            stub_retriever().build_index([chunk("c1", contained_units=(solution,))])

    def test_a_severed_solution_is_caught_too(self) -> None:
        cut = SeveredUnit(
            unit_id="s1",
            role=StructuralRole.WORKED_SOLUTION,
            side=SeveranceSide.BOTH,
            retained_characters=5,
            unit_characters=500,
        )
        with pytest.raises(ExcludedRoleInIndexError):
            stub_retriever().build_index([chunk("c1", severed_units=(cut,))])

    def test_an_unimplemented_metric_says_so(self) -> None:
        with pytest.raises(NotImplementedError, match="cosine"):
            stub_retriever(metric="euclidean")


class TestFilters:
    def retriever(self) -> ExactNumpyRetriever:
        r = stub_retriever()
        r.build_index(
            [
                chunk("c1", "uno", document_id="gal"),
                chunk("c2", "due", document_id="gal"),
                chunk("c3", "tre", document_id="altro"),
            ]
        )
        return r

    def test_an_unknown_key_raises_rather_than_being_ignored(self) -> None:
        """Ignoring it returns unfiltered results the caller believes are
        narrower --- wrong in the direction nothing downstream can detect."""
        with pytest.raises(ValueError, match="unknown filter key"):
            self.retriever().retrieve("q", 2, filters={"role": "theorem"})

    def test_filtering_happens_before_the_cut_off(self) -> None:
        """Otherwise `k` results are chosen and *then* thinned, and a filtered
        query silently returns fewer than it could."""
        hits = self.retriever().retrieve("q", 2, filters={"document_id": "gal"}).hits
        assert len(hits) == 2
        assert {hit.chunk_id for hit in hits} == {"c1", "c2"}

    def test_a_filter_matching_nothing_returns_nothing(self) -> None:
        assert self.retriever().retrieve("q", 2, filters={"document_id": "assente"}).hits == ()


class TestTheAgentFace:
    def retriever(self) -> ExactNumpyRetriever:
        r = stub_retriever(top_k=2, max_k=5)
        r.build_index([chunk("c1", "primo"), chunk("c2", "secondo")])
        return r

    def test_the_spec_name_is_stable(self) -> None:
        assert self.retriever().tool_spec().name == TOOL_NAME

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [
            ({}, "query"),
            ({"query": "   "}, "query"),
            ({"query": "x", "k": 0}, "between 1 and"),
            ({"query": "x", "k": 99}, "between 1 and"),
            ({"query": "x", "k": True}, "must be an integer"),
            ({"query": "x", "k": "3"}, "must be an integer"),
            ({"query": "x", "document_id": 7}, "must be a string"),
            ({"query": "x", "nonsense": 1}, "unknown argument"),
        ],
    )
    def test_invoke_never_raises(self, arguments: dict[str, Any], expected: str) -> None:
        """The agent recovers from its own mistakes; raising would end a
        trajectory it could have repaired, and that recovery is what RQ2
        measures. `k=True` is the subtle one: `isinstance(True, int)` is True."""
        result = self.retriever().invoke(arguments)
        assert not result.succeeded
        assert result.error is not None and expected in result.error
        assert result.content == result.error

    def test_calling_before_build_is_a_failure_not_an_exception(self) -> None:
        result = stub_retriever().invoke({"query": "x"})
        assert not result.succeeded and result.error is not None

    def test_the_payload_carries_no_corpus_text_while_the_content_does(self) -> None:
        """`ToolTrace` stores arguments and summaries into `Solution.tool_calls`,
        which can be written to a results file; `content` is not stored. Keeping
        text out of the payload makes a serialised trace corpus-free by
        construction rather than by whoever writes it remembering."""
        result = self.retriever().invoke({"query": "primo", "k": 2})
        assert result.succeeded
        assert "primo" in result.content
        assert "primo" not in str(result.payload)
        assert {"chunk_id", "rank", "score", "document_id"} <= set(result.payload["hits"][0])
