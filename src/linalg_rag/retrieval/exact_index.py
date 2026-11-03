"""Exhaustive dense retrieval: every vector compared, every time.

**Exact, not approximate, and the reason is validity rather than cost.** An ANN
index carries a parameter --- ``nprobe``, ``efSearch``, the number of lists ---
that changes *which* chunks come back for a fixed query over fixed vectors. Which
chunks come back is RQ1's dependent variable, so that parameter would sit inside
the measurement and be confounded with the chunking strategy under test. A linear
scan has no such parameter: given the vectors, the ranking is a function of the
query alone.

Cost is worth stating so nobody assumes exactness was expensive. After D45
removes the worked solutions, the exercise book leaves roughly 391k indexable
characters, which is about 490 chunks at ``chunk_size=1000, overlap=200`` and
about 1,900 at 256/50. A dot product against two thousand 768-dimensional
vectors is a six-megabyte matrix multiply. The argument does not depend on those
figures being small, though: linear scan stays in milliseconds at any corpus this
thesis will index, and it is the parameter, not the arithmetic, that ruled ANN
out.

**Ties are broken by chunk id.** ``np.argsort`` is not stable, so equal scores ---
common with duplicate text, and universal with the scripted stub --- would come
back in whatever order the sort's pivots produced. Two runs of one config would
then return different chunks and RQ1 would be measuring numpy's internals. The
order is ``(-score, chunk_id)``, which is total and reproducible.

**Nothing is persisted.** The index lives for the life of the retriever. That is
a deliberate limit rather than an omission: vectors are corpus-derived, and
``write_text_guarded`` is text-only, so a ``.npz`` store would need its own
``assert_not_versioned(path, reason="embedding vectors derived from corpus
text")`` call. Rebuilding a few hundred vectors costs seconds. When persistence
lands, that sentence is what it needs.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from linalg_rag.config import describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import EmbeddingModel, IndexReport, ToolResult, ToolSpec
from linalg_rag.retrieval.filters import filtered_chunk_ids
from linalg_rag.retrieval.index_policy import ExcludedRoleInIndexError, excluded_roles_in
from linalg_rag.retrieval.tool_face import (
    TOOL_NAME,
    retrieval_tool_result,
    retrieval_tool_spec,
)
from linalg_rag.types import (
    Chunk,
    ComponentProvenance,
    RetrievalResult,
    RetrievedChunk,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

__all__ = [
    "TOOL_NAME",
    "ArrayBackendMissingError",
    "ExactNumpyRetriever",
    "IndexNotBuiltError",
]

#: The name the agent calls this by. One constant for the spec and every result,
#: so a trace cannot disagree with the tool that produced it.

#: Filter keys this retriever understands. Closed on purpose --- see `retrieve`.


class ArrayBackendMissingError(RuntimeError):
    """numpy is not installed. Names the extra, because the extra is configured."""


class IndexNotBuiltError(RuntimeError):
    """``retrieve`` was called before ``build_index``.

    Raised rather than returning an empty result. An empty list reads as "nothing
    in the corpus was relevant", which is a claim about the corpus; the truth is
    a claim about the caller, and the two must not look alike in a results file.
    """


def _numpy() -> Any:
    """Import numpy on demand, with an error that names what to install.

    Imported here rather than at module scope for a reason beyond weight: the
    registry swallows ``ImportError`` while importing implementations, so a
    module-level import would turn a missing extra into "unknown retriever kind"
    --- an error about configuration, for a problem about installation.
    """
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover - exercised by a monkeypatched test
        raise ArrayBackendMissingError(
            "numpy is required for dense retrieval and is not installed. "
            "Install the extra: pip install 'linalg-rag[retrieval]'. It is optional "
            "because the embedding and index stack is an RQ1 experimental variable, "
            "so a machine that only aggregates results needs neither numpy nor torch."
        ) from exc
    return numpy


@register_component("retriever", "exact_numpy")
class ExactNumpyRetriever:
    """Exhaustive cosine search over chunk embeddings. Implements ``Retriever``.

    Both faces of the protocol are here. ``retrieve`` is the typed one the RQ1
    harness calls in a fixed batch; ``tool_spec``/``invoke`` is the one the RQ2
    agent calls when *it* decides retrieval is needed. They share the index so
    the two experiments cannot end up measuring different retrievers.
    """

    component_name = "retriever"

    #: The registry injects the run's embedding model, the way it injects the
    #: run's LLM backend for the judge. A retriever that built its own would put
    #: a second model in a manifest claiming to describe one --- worse here than
    #: for a judge, because two embedders produce vectors that cannot be compared
    #: at all.
    REQUIRES_EMBEDDING_MODEL = True

    def __init__(
        self,
        *,
        embedding_model: EmbeddingModel,
        top_k: int = 10,
        max_k: int = 50,
        metric: str = "cosine",
        attach_chunks: bool = False,
        context_headers: bool = False,
    ) -> None:
        if metric != "cosine":
            raise NotImplementedError(
                f"metric {metric!r} is not implemented; only 'cosine' is. Adding one "
                "means deciding what a score means across metrics, and scores are "
                "reported."
            )
        if top_k < 1 or max_k < 1:
            raise ValueError("top_k and max_k must be at least 1")
        if top_k > max_k:
            raise ValueError("top_k cannot exceed max_k")

        self._embedding_model = embedding_model
        self.top_k = top_k
        self.max_k = max_k
        self.metric = metric
        self.attach_chunks = attach_chunks
        #: DECLARED HERE, APPLIED BY THE CALLER. Embedding a chunk under its
        #: heading needs the document's units, which an index does not hold and
        #: a `ComponentConfig` cannot name --- the caller builds the map and
        #: passes it to `build_index` as ``text_for``. The flag still belongs in
        #: the config: it changes every vector in the index, so it has to reach
        #: the config hash and the manifest, and a command-line switch could be
        #: forgotten while the results file kept the arm's name.
        self.context_headers = context_headers
        # The embedder is NOT in this hash: it has its own component and its own
        # hash, and `ExperimentConfig.component_hashes()` records both stages.
        self._params: dict[str, Any] = {
            "top_k": top_k,
            "max_k": max_k,
            "metric": metric,
            "attach_chunks": attach_chunks,
            "context_headers": context_headers,
        }
        self._chunk_ids: tuple[str, ...] = ()
        self._chunks: dict[str, Chunk] = {}
        self._matrix: np.ndarray[Any, Any] | None = None

    # -- provenance ---------------------------------------------------------

    def _provenance(self) -> ComponentProvenance:
        return describe_component(
            self,
            self._params,
            model_id=self._embedding_model.model_id,
            model_version=self._embedding_model.model_version,
        )

    # -- index --------------------------------------------------------------

    def build_index(
        self, chunks: Sequence[Chunk], *, text_for: Mapping[str, str] | None = None
    ) -> IndexReport:
        """Embed and store ``chunks``. Called once per experiment, not per query.

        ``text_for`` replaces, per chunk id, the string that is embedded --- the
        chunk keeps its own text and only the vector changes. It exists for
        `retrieval.context_headers`, which prepends the heading a chunk sits
        under: ``Chunk.text`` must stay exactly the slice of the source it
        names, because that is what RQ1's arms are compared on, so an index that
        wants more context cannot get it by editing the chunk. A missing id
        falls back to the chunk's own text, and the substitution is recorded in
        the provenance: an index built on augmented text is not the same index,
        and a results file that did not say so would compare two things.

        Three refusals, each for a defect that would otherwise surface far from
        its cause:

        * a chunk carrying a role in ``INDEX_EXCLUDED_ROLES`` (D45) --- this is a
          detector for a pipeline that skipped ``indexable_chunks``, not a second
          enforcement point, and dropping it silently would leave the reported
          exclusion counts wrong with nothing able to notice;
        * a duplicate ``chunk_id`` --- ``retrieval_metrics`` raises on duplicate
          ids in a ranking, so a duplicate that survived indexing would crash
          inside ``precision_at_k`` at the far end of a long run, with a message
          about ranking rather than about the index;
        * an empty sequence --- an empty index is a configuration error, and
          every later query would return nothing that looks exactly like a
          corpus with no relevant material.
        """
        numpy = _numpy()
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
                "before building, and report what it dropped: the exclusion is a cost "
                "that differs per chunk size and belongs in the results."
            )

        counts = Counter(chunk.chunk_id for chunk in chunks)
        duplicates = sorted(chunk_id for chunk_id, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(
                f"duplicate chunk_id(s) in the index: {', '.join(duplicates[:5])}. "
                "A ranking containing one twice is refused by "
                "`evaluation.retrieval_metrics.precision_at_k`, so it is caught here "
                "where the cause is visible."
            )

        augmented = 0
        to_embed: list[str] = []
        for chunk in chunks:
            replacement = None if text_for is None else text_for.get(chunk.chunk_id)
            if replacement is not None and replacement != chunk.text:
                augmented += 1
                to_embed.append(replacement)
            else:
                to_embed.append(chunk.text)
        self._params["embedded_text"] = (
            f"augmented for {augmented} of {len(chunks)} chunks" if augmented else "chunk text"
        )
        output = self._embedding_model.embed_documents(to_embed)
        dimension = self._embedding_model.dimension
        wrong = [
            chunk.chunk_id
            for chunk, vector in zip(chunks, output.vectors, strict=True)
            if len(vector) != dimension
        ]
        if wrong:
            raise ValueError(
                f"the embedder returned vectors of the wrong length for "
                f"{len(wrong)} chunk(s) (expected {dimension}): {', '.join(wrong[:5])}"
            )

        matrix = numpy.asarray(output.vectors, dtype=numpy.float32)
        self._matrix = self._normalised(matrix)
        self._chunk_ids = tuple(chunk.chunk_id for chunk in chunks)
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}

        return IndexReport(
            chunks_indexed=len(chunks),
            dimension=dimension,
            build_seconds=time.perf_counter() - started,
            provenance=self._provenance(),
        )

    def _normalised(self, matrix: Any) -> Any:
        """L2-normalise rows, refusing a zero vector.

        Normalisation lives here rather than in the embedder because it is a
        property of the *metric*, and the metric is this component's parameter.
        An embedder that normalised on its own would have chosen the index's
        scoring for it, silently.

        A zero vector is refused rather than passed through: under a dot-product
        cosine it ties with everything and ranks arbitrarily, which looks like a
        retrieval result and is a division by zero.
        """
        numpy = _numpy()
        norms = numpy.linalg.norm(matrix, axis=-1, keepdims=True)
        if bool((norms == 0).any()):
            raise ValueError(
                "the embedder produced a zero vector. Under cosine similarity it is "
                "equidistant from everything and would rank arbitrarily rather than "
                "fail."
            )
        return matrix / norms

    # -- typed face ---------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int,
        *,
        filters: Mapping[str, Any] | None = None,
    ) -> RetrievalResult:
        """Top ``k`` chunks for ``query``, most similar first.

        ``k`` larger than the index returns fewer hits and does **not** pad.
        ``precision_at_k`` divides by ``k`` rather than by the number returned,
        so a short list depresses precision on purpose --- padding would hide a
        corpus too small to answer at that cut-off.

        ``filters`` is a **closed vocabulary**: ``document_id`` and ``strategy``,
        both exact-match, and an unknown key raises. Ignoring one would return
        unfiltered results to a caller who believes they are filtered, which is
        wrong in the direction nothing downstream can detect. Filtering happens
        *before* the top-k cut, so ``k`` matching hits come back rather than
        ``k`` hits then thinned.

        There is deliberately **no role filter**: D45 is global and
        unconditional, and a per-query key that could re-admit worked solutions
        would turn a rule into a setting.
        """
        numpy = _numpy()
        started = time.perf_counter()

        if self._matrix is None:
            raise IndexNotBuiltError(
                "retrieve was called before build_index. Returning nothing would read "
                "as a corpus with no relevant material."
            )
        if k < 1:
            raise ValueError("k must be at least 1")

        candidates = filtered_chunk_ids(self._chunks, filters)
        scores = self._score(numpy, query)

        ranked = sorted(
            ((score, chunk_id) for chunk_id, score in scores.items() if chunk_id in candidates),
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

    def _score(self, numpy: Any, query: str) -> dict[str, float]:
        vector = numpy.asarray(
            self._embedding_model.embed_query(query).vectors[0], dtype=numpy.float32
        )
        if vector.shape[-1] != self._embedding_model.dimension:
            raise ValueError("the embedder returned a query vector of the wrong length")
        normalised = self._normalised(vector.reshape(1, -1))[0]
        assert self._matrix is not None
        products = self._matrix @ normalised
        return dict(zip(self._chunk_ids, (float(value) for value in products), strict=True))

    # -- agent face ---------------------------------------------------------

    def tool_spec(self) -> ToolSpec:
        return retrieval_tool_spec(self.max_k)

    def invoke(self, arguments: Mapping[str, Any]) -> ToolResult:
        """One tool call, through the shared face (`retrieval.tool_face`).

        Delegated rather than implemented here: a second retriever with its own
        copy of the argument checks, the rendering and the payload rule would
        drift from this one, and the payload rule --- ids and offsets, never
        chunk text --- is the part that must not.
        """
        return retrieval_tool_result(
            arguments,
            retrieve=self.retrieve,
            chunks=self._chunks,
            top_k=self.top_k,
            max_k=self.max_k,
            provenance=self._provenance(),
        )
