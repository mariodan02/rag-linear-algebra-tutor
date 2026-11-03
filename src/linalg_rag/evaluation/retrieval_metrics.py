"""Standard ranked-retrieval metrics: precision@k, recall@k, nDCG@k.

Implemented rather than stubbed because the definitions are unambiguous. They
serve RQ1's retrieval half; the downstream-correctness half is deliberately
elsewhere, since RQ1 asks whether a chunking strategy wins *jointly* on both and
a single combined score would hide a split verdict.

Undefined cases return ``None``, never ``0.0``. A query with no relevant
document has no recall, and recording that as zero would silently depress a mean
with a value that was never measured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from math import log2

from pydantic import Field

from linalg_rag.types import FrozenModel

__all__ = [
    "GainFunction",
    "RankingMetrics",
    "dcg",
    "evaluate_ranking",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]


class GainFunction(StrEnum):
    """How a graded relevance label converts into gain.

    DESIGN: ``LINEAR`` is the default --- the original graded formulation, where
    gain is the relevance grade itself. ``EXPONENTIAL`` (``2**rel - 1``) is the
    variant common in learning-to-rank work; it rewards highly relevant
    documents far more steeply. Which one is used changes the number, so it is an
    explicit parameter recorded in the config rather than a library default
    nobody notices. With binary relevance the two coincide.
    """

    LINEAR = "linear"
    EXPONENTIAL = "exponential"


def _check_ranking(retrieved: Sequence[str], k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(set(retrieved)) != len(retrieved):
        raise ValueError("retrieved list contains duplicate ids; ranking is ill-defined")


def _gain(relevance: float, gain_function: GainFunction) -> float:
    if gain_function is GainFunction.EXPONENTIAL:
        return float(2.0**relevance - 1.0)
    return relevance


def precision_at_k(
    retrieved: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
) -> float:
    """Fraction of the top ``k`` positions holding a relevant document.

    DESIGN: the denominator is ``k``, not ``min(k, len(retrieved))``. A retriever
    that returns three documents when ten were requested has left seven positions
    empty, and those empty positions are a property of the retriever being
    measured, not of the metric.
    """
    _check_ranking(retrieved, k)
    top = retrieved[:k]
    hits = sum(1 for doc_id in top if relevance.get(doc_id, 0.0) > 0.0)
    return hits / k


def recall_at_k(
    retrieved: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
) -> float | None:
    """Fraction of all relevant documents that appear in the top ``k``.

    ``None`` when the query has no relevant document at all: recall is undefined
    there, and reporting 0.0 would be a fabricated measurement.
    """
    _check_ranking(retrieved, k)
    total_relevant = sum(1 for value in relevance.values() if value > 0.0)
    if total_relevant == 0:
        return None
    hits = sum(1 for doc_id in retrieved[:k] if relevance.get(doc_id, 0.0) > 0.0)
    return hits / total_relevant


def dcg(
    gains: Sequence[float],
    k: int,
) -> float:
    """Discounted cumulative gain over the first ``k`` positions.

    Discount is ``1 / log2(rank + 1)`` with ranks starting at 1, i.e. the first
    position is undiscounted.
    """
    return sum(gain / log2(index + 2) for index, gain in enumerate(gains[:k]))


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
    *,
    gain_function: GainFunction = GainFunction.LINEAR,
) -> float | None:
    """Normalised DCG at ``k``.

    The ideal ranking is taken over the *whole* relevance judgement, not only
    over what was retrieved: a retriever that misses a highly relevant document
    entirely must be penalised for it, which cannot happen if the ideal is built
    from its own output.

    ``None`` when the ideal DCG is zero (no relevant documents, or all gains
    zero), for the same reason as :func:`recall_at_k`.
    """
    _check_ranking(retrieved, k)

    actual_gains = [_gain(relevance.get(doc_id, 0.0), gain_function) for doc_id in retrieved[:k]]
    ideal_gains = sorted(
        (_gain(value, gain_function) for value in relevance.values()),
        reverse=True,
    )

    ideal = dcg(ideal_gains, k)
    if ideal <= 0.0:
        return None
    return dcg(actual_gains, k) / ideal


class RankingMetrics(FrozenModel):
    """Metrics for one query at one cut-off. ``None`` means undefined, not zero."""

    k: int = Field(ge=1)
    precision: float
    recall: float | None
    ndcg: float | None
    n_retrieved: int = Field(ge=0)
    n_relevant: int = Field(ge=0)
    gain_function: GainFunction = GainFunction.LINEAR


def evaluate_ranking(
    retrieved: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
    *,
    gain_function: GainFunction = GainFunction.LINEAR,
) -> RankingMetrics:
    """Compute all three metrics for one query at one cut-off."""
    return RankingMetrics(
        k=k,
        precision=precision_at_k(retrieved, relevance, k),
        recall=recall_at_k(retrieved, relevance, k),
        ndcg=ndcg_at_k(retrieved, relevance, k, gain_function=gain_function),
        n_retrieved=len(retrieved),
        n_relevant=sum(1 for value in relevance.values() if value > 0.0),
        gain_function=gain_function,
    )
