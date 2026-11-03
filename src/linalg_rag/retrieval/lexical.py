"""BM25 over the same chunks the dense index holds.

**Why a lexical retriever exists here at all.** RQ1 measured the level a dense
retriever reaches on this corpus and it is low --- unit recall 0.067--0.104 at
`k=5` (D81, D96). The corpus is notation-dense Italian mathematics, and the
encoders are trained mostly on prose; what an embedding is worst at is exactly
what this material is full of: proper names (`Rouch\\'e-Capelli`, `Sarrus`,
`Gram-Schmidt`), operator words (`det`, `rango`, `nullit\\`a`) and numerals, all of
which a term match finds by construction. This is the arm D97 opens for that,
and D98 is the entry that states it (one declared parameter: the retriever
kind).

**No dependency.** Okapi BM25 is forty lines of arithmetic, and the alternative
was a package whose tokeniser would be an unversioned decision inside a
dependency. ``k1`` and ``b`` are the standard 1.5 and 0.75, declared in the
config rather than hidden here, and no value is tuned on the items the figures
are reported over --- D97 fixes that rule for this whole programme.

**The tokeniser is the part that matters, so it is stated.** Lower-cased,
accents kept (Italian), LaTeX control words reduced to their name (``\\det`` and
``det`` are the same term, which is the point), and tokens of a single character
dropped --- a corpus of linear algebra is full of `A`, `x`, `n` as variables, and
they match everything while distinguishing nothing.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import IndexReport, ToolResult, ToolSpec
from linalg_rag.retrieval.filters import filtered_chunk_ids
from linalg_rag.retrieval.index_policy import ExcludedRoleInIndexError, excluded_roles_in
from linalg_rag.retrieval.tool_face import retrieval_tool_result, retrieval_tool_spec
from linalg_rag.types import Chunk, ComponentProvenance, RetrievalResult, RetrievedChunk

__all__ = ["BM25Retriever", "tokenise"]

#: Letters (accented included), digits and underscores. Everything else --- LaTeX
#: braces, punctuation, math operators --- is a separator.
_TOKEN = re.compile(r"[0-9a-zà-öø-ÿ]+")


def tokenise(text: str) -> list[str]:
    """Terms of ``text``, by the rules in the module docstring."""
    return [token for token in _TOKEN.findall(text.lower()) if len(token) > 1]


@register_component("retriever", "bm25")
class BM25Retriever:
    """Okapi BM25 over chunk text. Implements ``Retriever``.

    Both faces, like the dense index: the typed one the RQ1 harness calls, and
    the agent one, delegated to `retrieval.tool_face` so the two retrievers
    cannot drift in what a tool call looks like.
    """

    component_name = "retriever"

    #: No embedder. `ExperimentConfig` allows a retriever without an
    #: `embedding_model` only for kinds that declare this, which is the
    #: explicit relaxation its validator asked for.
    REQUIRES_EMBEDDING_MODEL = False

    def __init__(
        self,
        *,
        top_k: int = 10,
        max_k: int = 50,
        k1: float = 1.5,
        b: float = 0.75,
        attach_chunks: bool = False,
    ) -> None:
        if top_k < 1 or max_k < 1:
            raise ValueError("top_k and max_k must be at least 1")
        if top_k > max_k:
            raise ValueError("top_k cannot exceed max_k")
        if k1 <= 0:
            raise ValueError(f"k1 must be positive, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must lie in [0, 1], got {b}")

        self.top_k = top_k
        self.max_k = max_k
        self.k1 = k1
        self.b = b
        self.attach_chunks = attach_chunks
        self._params: dict[str, Any] = {
            "top_k": top_k,
            "max_k": max_k,
            "k1": k1,
            "b": b,
            "attach_chunks": attach_chunks,
        }
        self._chunks: dict[str, Chunk] = {}
        self._postings: dict[str, dict[str, int]] = {}
        self._lengths: dict[str, int] = {}
        self._average_length = 0.0
        self._built = False

    def _provenance(self) -> ComponentProvenance:
        return describe_component(
            self,
            self._params,
            component="retriever",
            config_hash=canonical_hash(dict(self._params)),
        )

    # -- index --------------------------------------------------------------

    def build_index(
        self, chunks: Sequence[Chunk], *, text_for: Mapping[str, str] | None = None
    ) -> IndexReport:
        """Count terms over ``chunks``. Same refusals as the dense index.

        ``text_for`` replaces the *indexed* string per chunk id, exactly as it
        does for the dense index: the two retrievers must see the same material
        or a hybrid of them would fuse two different corpora.
        """
        started = time.perf_counter()
        if not chunks:
            raise ValueError(
                "build_index received no chunks. An empty index answers every query "
                "with nothing, which is indistinguishable from a corpus that holds "
                "nothing relevant."
            )
        offending = {
            chunk.chunk_id: excluded_roles_in(chunk) for chunk in chunks if excluded_roles_in(chunk)
        }
        if offending:
            shown = ", ".join(sorted(offending)[:5])
            raise ExcludedRoleInIndexError(
                f"{len(offending)} chunk(s) carry a role D45 excludes from the index "
                f"({shown}). Filter with `retrieval.index_policy.indexable_chunks` "
                "before building."
            )
        counts = Counter(chunk.chunk_id for chunk in chunks)
        duplicates = sorted(chunk_id for chunk_id, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(
                f"duplicate chunk_id(s) in the index: {', '.join(duplicates[:5])}. "
                "A ranking containing one twice is refused by "
                "`evaluation.retrieval_metrics.precision_at_k`."
            )

        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._postings = {}
        self._lengths = {}
        augmented = 0
        for chunk in chunks:
            replacement = None if text_for is None else text_for.get(chunk.chunk_id)
            if replacement is not None and replacement != chunk.text:
                augmented += 1
            terms = tokenise(replacement if replacement is not None else chunk.text)
            self._lengths[chunk.chunk_id] = len(terms)
            for term, frequency in Counter(terms).items():
                self._postings.setdefault(term, {})[chunk.chunk_id] = frequency
        self._average_length = (
            sum(self._lengths.values()) / len(self._lengths) if self._lengths else 0.0
        )
        self._params["indexed_text"] = (
            f"augmented for {augmented} of {len(chunks)} chunks" if augmented else "chunk text"
        )
        self._built = True

        return IndexReport(
            chunks_indexed=len(chunks),
            # No dimension: there is no vector space here, and reporting one
            # would invite a reader to compare it with the dense index's.
            dimension=None,
            build_seconds=time.perf_counter() - started,
            provenance=self._provenance(),
        )

    # -- typed face ---------------------------------------------------------

    def scores(self, query: str) -> dict[str, float]:
        """BM25 score per chunk id, for the chunks that share a term with ``query``.

        A chunk sharing no term is absent rather than scored zero: it is what
        lets a fusion tell "ranked last" from "not ranked at all".
        """
        if not self._built:
            raise RuntimeError(
                "scores was called before build_index. Returning nothing would read "
                "as a corpus with no relevant material."
            )
        total = len(self._lengths)
        found: dict[str, float] = {}
        for term in tokenise(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            # Robertson's idf, in the form that stays positive: a term in more
            # than half the corpus would otherwise score negative and push the
            # documents that contain it *down*.
            idf = math.log(1.0 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for chunk_id, frequency in postings.items():
                length = self._lengths[chunk_id] or 1
                norm = 1.0 - self.b + self.b * length / (self._average_length or 1.0)
                found[chunk_id] = found.get(chunk_id, 0.0) + idf * (
                    frequency * (self.k1 + 1.0) / (frequency + self.k1 * norm)
                )
        return found

    def retrieve(
        self,
        query: str,
        k: int,
        *,
        filters: Mapping[str, Any] | None = None,
    ) -> RetrievalResult:
        """Top ``k`` chunks by BM25, highest first, ties broken by chunk id.

        ``k`` larger than the number of matching chunks returns fewer and does
        **not** pad: `precision_at_k` divides by ``k``, so a short list depresses
        precision on purpose.
        """
        started = time.perf_counter()
        if k < 1:
            raise ValueError("k must be at least 1")
        candidates = filtered_chunk_ids(self._chunks, filters)
        ranked = sorted(
            (
                (score, chunk_id)
                for chunk_id, score in self.scores(query).items()
                if chunk_id in candidates
            ),
            key=lambda pair: (-pair[0], pair[1]),
        )[:k]
        hits = tuple(
            RetrievedChunk(
                chunk_id=chunk_id,
                rank=rank,
                score=score,
                chunk=self._chunks[chunk_id] if self.attach_chunks else None,
            )
            for rank, (score, chunk_id) in enumerate(ranked)
        )
        return RetrievalResult(
            query=query,
            hits=hits,
            k=k,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            provenance=self._provenance(),
        )

    # -- agent face ---------------------------------------------------------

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
