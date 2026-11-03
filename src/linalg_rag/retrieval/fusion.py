"""Reciprocal Rank Fusion of a dense and a lexical ranking.

**Why fuse instead of weighting scores.** A cosine similarity and a BM25 score
are not on one scale --- one is bounded in [-1, 1], the other unbounded and
corpus-dependent --- so a weighted sum needs a normalisation *and* a weight, and
both would have to be chosen. RRF ranks instead of scores: a chunk's
contribution is ``1 / (constant + rank)`` in each list, added. Nothing is
normalised and nothing is fitted.

**The constant is 60 and is not tuned.** That is the value the method was
published with, and D97 fixes the rule for this programme (the arm itself is
D98): no parameter is
chosen on the 287 items the figures are reported over. A tuned weight would buy
some recall and cost the ability to say the number was not fitted; if a weighted
hybrid is ever wanted, it needs a declared split of the items first, which is a
decision and not a default.

**What a hybrid is not.** It is not a second chunker and not a second corpus:
both sides index the same chunk list, and the index-time text replacement is
passed to both, so an arm that embeds headings also matches terms in them.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import EmbeddingModel, IndexReport, ToolResult, ToolSpec
from linalg_rag.retrieval.exact_index import ExactNumpyRetriever
from linalg_rag.retrieval.lexical import BM25Retriever
from linalg_rag.retrieval.tool_face import retrieval_tool_result, retrieval_tool_spec
from linalg_rag.types import Chunk, ComponentProvenance, RetrievalResult, RetrievedChunk

__all__ = ["DEFAULT_RRF_CONSTANT", "HybridRrfRetriever", "fuse"]

#: The published constant. Not a tuned value, and deliberately not a config knob
#: with a sweep behind it.
DEFAULT_RRF_CONSTANT = 60


def fuse(
    rankings: Sequence[Sequence[str]], *, constant: int = DEFAULT_RRF_CONSTANT
) -> dict[str, float]:
    """``chunk_id -> fused score`` from ranked id lists, best first.

    A list that omits a chunk contributes nothing for it, which is the property
    that makes the fusion safe when one side returns very little: an empty
    lexical ranking leaves the dense order untouched rather than flattening it.
    """
    if constant < 1:
        raise ValueError(f"the RRF constant must be at least 1, got {constant}")
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (constant + rank + 1)
    return fused


@register_component("retriever", "hybrid_rrf")
class HybridRrfRetriever:
    """Dense and BM25 over one chunk list, fused by rank. Implements ``Retriever``.

    Composes the two retrievers rather than reimplementing either: the dense
    side stays the component RQ1 measured, and a change to BM25's tokeniser
    reaches the hybrid without being copied into it.
    """

    component_name = "retriever"
    REQUIRES_EMBEDDING_MODEL = True

    def __init__(
        self,
        *,
        embedding_model: EmbeddingModel,
        top_k: int = 10,
        max_k: int = 50,
        rrf_constant: int = DEFAULT_RRF_CONSTANT,
        candidates: int = 100,
        k1: float = 1.5,
        b: float = 0.75,
        attach_chunks: bool = False,
        context_headers: bool = False,
    ) -> None:
        if top_k < 1 or max_k < 1:
            raise ValueError("top_k and max_k must be at least 1")
        if top_k > max_k:
            raise ValueError("top_k cannot exceed max_k")
        if candidates < max_k:
            raise ValueError(
                f"candidates ({candidates}) must be at least max_k ({max_k}): each side "
                "has to offer at least as many chunks as the fusion may return, or the "
                "cut-off would be decided by the depth of the candidate lists."
            )
        self.top_k = top_k
        self.max_k = max_k
        self.rrf_constant = rrf_constant
        #: How deep each side is asked before fusing. Deeper costs nothing here
        #: (both indexes are exhaustive) and shallower would let one side's
        #: cut-off decide the fusion.
        self.candidates = candidates
        self.attach_chunks = attach_chunks
        self.context_headers = context_headers
        self._dense = ExactNumpyRetriever(
            embedding_model=embedding_model,
            top_k=top_k,
            max_k=max(max_k, candidates),
            attach_chunks=False,
        )
        self._lexical = BM25Retriever(
            top_k=top_k, max_k=max(max_k, candidates), k1=k1, b=b, attach_chunks=False
        )
        self._params: dict[str, Any] = {
            "top_k": top_k,
            "max_k": max_k,
            "rrf_constant": rrf_constant,
            "candidates": candidates,
            "k1": k1,
            "b": b,
            "attach_chunks": attach_chunks,
            "context_headers": context_headers,
        }
        self._chunks: dict[str, Chunk] = {}

    def _provenance(self) -> ComponentProvenance:
        return describe_component(
            self,
            self._params,
            component="retriever",
            config_hash=canonical_hash(dict(self._params)),
        )

    def build_index(
        self, chunks: Sequence[Chunk], *, text_for: Mapping[str, str] | None = None
    ) -> IndexReport:
        """Build both indexes over the same chunks and the same indexed text."""
        started = time.perf_counter()
        dense = self._dense.build_index(chunks, text_for=text_for)
        self._lexical.build_index(chunks, text_for=text_for)
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        return IndexReport(
            chunks_indexed=len(chunks),
            dimension=dense.dimension,
            build_seconds=time.perf_counter() - started,
            provenance=self._provenance(),
        )

    def retrieve(
        self,
        query: str,
        k: int,
        *,
        filters: Mapping[str, Any] | None = None,
    ) -> RetrievalResult:
        """Top ``k`` after fusing the two rankings.

        The score on a hit is the fused value, not a similarity: it is
        comparable between hits of one query and meaningless between queries,
        which is true of RRF and is why it is never reported as a figure.
        """
        started = time.perf_counter()
        if k < 1:
            raise ValueError("k must be at least 1")
        depth = max(self.candidates, k)
        dense = self._dense.retrieve(query, depth, filters=filters)
        lexical = self._lexical.retrieve(query, depth, filters=filters)
        fused = fuse(
            [
                [hit.chunk_id for hit in dense.hits],
                [hit.chunk_id for hit in lexical.hits],
            ],
            constant=self.rrf_constant,
        )
        ranked = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
        hits = tuple(
            RetrievedChunk(
                chunk_id=chunk_id,
                rank=rank,
                score=score,
                chunk=self._chunks[chunk_id] if self.attach_chunks else None,
            )
            for rank, (chunk_id, score) in enumerate(ranked)
        )
        return RetrievalResult(
            query=query,
            hits=hits,
            k=k,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            provenance=self._provenance(),
        )

    def tool_spec(self) -> ToolSpec:
        return retrieval_tool_spec(self.max_k)

    def invoke(self, arguments: Mapping[str, Any]) -> ToolResult:
        return retrieval_tool_result(
            arguments,
            retrieve=self.retrieve,
            chunks=self._chunks,
            top_k=self.top_k,
            max_k=self.max_k,
            provenance=self._provenance(),
        )
