"""Evaluation along the three non-reducible quality dimensions.

Reliability, curricular alignment and didactic quality are measured with
different instruments and are not reducible to one another; that
non-reducibility is the central argumentative claim of the thesis. The code
mirrors it: retrieval metrics, stratified correctness and alignment metrics are
separate modules with no function that combines them into a single score.

* :mod:`~linalg_rag.evaluation.retrieval_metrics` --- implemented.
* :mod:`~linalg_rag.evaluation.aggregation` --- implemented, including the
  refusal to aggregate correctness across verifiability strata.
* :mod:`~linalg_rag.evaluation.strata` --- the curated stratification a report
  is built from, and the refusal to derive one (D35).
* :mod:`~linalg_rag.evaluation.alignment` --- stubs; three of the four metrics
  are human-coded and their protocols are not finalised.
"""

from __future__ import annotations

from linalg_rag.evaluation.aggregation import (
    CorrectnessRecord,
    StratifiedCorrectnessReport,
    StratumAggregationError,
    StratumSummary,
    aggregate_correctness,
)
from linalg_rag.evaluation.retrieval_metrics import (
    RankingMetrics,
    evaluate_ranking,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from linalg_rag.evaluation.strata import (
    StratificationError,
    UnstratifiedItemError,
    load_stratification,
)

__all__ = [
    "CorrectnessRecord",
    "RankingMetrics",
    "StratificationError",
    "StratifiedCorrectnessReport",
    "StratumAggregationError",
    "StratumSummary",
    "UnstratifiedItemError",
    "aggregate_correctness",
    "evaluate_ranking",
    "load_stratification",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
