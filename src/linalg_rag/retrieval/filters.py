"""The closed filter vocabulary every retriever answers to.

Written once because an *ignored* filter is the failure mode nothing downstream
can detect: a caller who asked for one document and got the whole corpus reads
the result as if the restriction had held. Two retrievers with two copies of this
check would eventually disagree about which keys exist, and the one that silently
accepted an unknown key would be the one that lied.

There is deliberately **no role filter**: D45 is global and unconditional, and a
per-query key that could re-admit worked solutions would turn a rule into a
setting.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from linalg_rag.types import Chunk

__all__ = ["FILTER_KEYS", "filtered_chunk_ids"]

#: Exact-match keys, and nothing else.
FILTER_KEYS = frozenset({"document_id", "strategy"})


def filtered_chunk_ids(chunks: Mapping[str, Chunk], filters: Mapping[str, Any] | None) -> set[str]:
    """The ids a query may rank, after ``filters``. An unknown key raises.

    Filtering happens *before* the top-k cut in every caller, so ``k`` matching
    hits come back rather than ``k`` hits then thinned.
    """
    if not filters:
        return set(chunks)
    unknown = sorted(set(filters) - FILTER_KEYS)
    if unknown:
        raise ValueError(
            f"unknown filter key(s): {', '.join(unknown)}. Accepted: "
            f"{', '.join(sorted(FILTER_KEYS))}. An ignored filter returns results "
            "the caller believes are narrower than they are."
        )

    def matches(chunk: Chunk) -> bool:
        for key, wanted in filters.items():
            value = getattr(chunk, key)
            allowed = {wanted} if isinstance(wanted, str) else set(wanted)
            if value not in allowed:
                return False
        return True

    return {chunk_id for chunk_id, chunk in chunks.items() if matches(chunk)}
