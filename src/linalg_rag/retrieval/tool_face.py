"""The agent face every retriever shares, written once.

`protocols.Retriever` requires two faces: ``retrieve``, which the RQ1 harness
calls in a fixed batch, and ``tool_spec``/``invoke``, which the RQ2 agent calls
when *it* decides retrieval is needed. The protocol says why --- "the same
object must serve both so the two experiments measure the same retriever" --- and
the same reasoning applies one level up, between retrievers: a lexical or hybrid
retriever with its own copy of the agent face would be a second implementation
of the argument-checking, the rendering and the payload rule, and the two would
drift in exactly the way a single index is meant to prevent.

So the face lives here as functions over a retrieve-callable, and every
retriever delegates to them. What stays per-retriever is what actually differs:
how a score is computed.

**The payload rule is the part to keep.** ``payload`` carries ids, ranks, scores
and offsets and **never chunk text**, while ``content`` --- which the model reads
and which is not stored --- does. `ToolTrace` keeps arguments and summaries into
`Solution.tool_calls`, which can be written to a results file, so keeping text
out of the payload makes a serialised trace corpus-free by construction rather
than by whoever writes it remembering.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from linalg_rag.protocols import ToolResult, ToolSpec
from linalg_rag.types import Chunk, ComponentProvenance, RetrievalResult

__all__ = [
    "TOOL_NAME",
    "render_for_model",
    "retrieval_tool_result",
    "retrieval_tool_spec",
]

#: One name for every retriever, because the agent is choosing a *capability*,
#: not an implementation: a trace in which the tool is called `search_bm25` in
#: one run and `search_corpus` in another cannot be compared across RQ2's arms.
TOOL_NAME = "search_corpus"

_ARGUMENTS = {"query", "k", "document_id"}


def retrieval_tool_spec(max_k: int, *, description: str | None = None) -> ToolSpec:
    """The tool as the agent sees it."""
    return ToolSpec(
        name=TOOL_NAME,
        description=description
        or (
            "Search the course material for passages related to a query. May be "
            "called zero times, once, or several times with reformulated queries. "
            "Returns ranked excerpts with a similarity score. Worked solutions "
            "are not in the index, so re-querying will not surface one."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "k": {
                    "type": "integer",
                    "description": f"How many passages to return (1-{max_k}).",
                },
                "document_id": {
                    "type": "string",
                    "description": "Restrict the search to one source document.",
                },
            },
            "required": ["query"],
        },
    )


def render_for_model(result: RetrievalResult, chunks: Mapping[str, Chunk]) -> str:
    """What the model reads. Corpus text, in memory, never written."""
    if not result.hits:
        return "No passages found."
    return "\n\n".join(
        f"[{hit.rank + 1}] ({hit.score:.3f}) {chunks[hit.chunk_id].text}" for hit in result.hits
    )


def retrieval_tool_result(
    arguments: Mapping[str, Any],
    *,
    retrieve: Callable[..., RetrievalResult],
    chunks: Mapping[str, Chunk],
    top_k: int,
    max_k: int,
    provenance: ComponentProvenance,
) -> ToolResult:
    """One tool call. **Never raises** --- a bad argument comes back as a failure.

    The agent is expected to recover from its own mistakes; raising would end a
    trajectory it could have repaired, and that recovery is part of what RQ2
    measures.
    """
    started = time.perf_counter()

    def failure(message: str) -> ToolResult:
        return ToolResult(
            tool_name=TOOL_NAME,
            succeeded=False,
            content=message,
            error=message,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            provenance=provenance,
        )

    unknown = sorted(set(arguments) - _ARGUMENTS)
    if unknown:
        return failure(f"unknown argument(s): {', '.join(unknown)}")
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return failure("`query` is required and must be a non-empty string")
    k = arguments.get("k", top_k)
    if isinstance(k, bool) or not isinstance(k, int):
        return failure("`k` must be an integer")
    if not 1 <= k <= max_k:
        return failure(f"`k` must be between 1 and {max_k}")
    document_id = arguments.get("document_id")
    if document_id is not None and not isinstance(document_id, str):
        return failure("`document_id` must be a string")
    try:
        result = retrieve(
            query,
            k,
            filters={"document_id": document_id} if document_id else None,
        )
    except Exception as exc:  # every failure is reported to the agent, never raised
        return failure(f"retrieval failed: {type(exc).__name__}: {exc}")
    return ToolResult(
        tool_name=TOOL_NAME,
        succeeded=True,
        content=render_for_model(result, chunks),
        payload={
            "hits": [
                {
                    "chunk_id": hit.chunk_id,
                    "rank": hit.rank,
                    "score": round(hit.score, 6),
                    "document_id": chunks[hit.chunk_id].document_id,
                    "char_start": chunks[hit.chunk_id].char_start,
                    "char_end": chunks[hit.chunk_id].char_end,
                }
                for hit in result.hits
            ],
            "n_hits": len(result.hits),
            "k": k,
        },
        latency_ms=(time.perf_counter() - started) * 1000.0,
        provenance=provenance,
    )
