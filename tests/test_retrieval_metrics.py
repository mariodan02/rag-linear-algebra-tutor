"""Ranked-retrieval metrics.

Expected values are derived in the assertions from the definitions rather than
pasted as literals, so a test failure points at the implementation and not at a
number nobody can re-derive.
"""

from __future__ import annotations

from math import log2

import pytest

from linalg_rag.evaluation.retrieval_metrics import (
    GainFunction,
    evaluate_ranking,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# Synthetic ranking: ids a..d retrieved, relevance held by a, c and e --- e is
# never retrieved, which is what makes the ideal ranking differ from the actual.
RETRIEVED = ["a", "b", "c", "d"]
RELEVANCE = {"a": 1.0, "c": 1.0, "e": 1.0}


class TestPrecision:
    def test_top_k_precision(self) -> None:
        assert precision_at_k(RETRIEVED, RELEVANCE, 2) == pytest.approx(1 / 2)
        assert precision_at_k(RETRIEVED, RELEVANCE, 4) == pytest.approx(2 / 4)

    def test_denominator_is_k_even_when_fewer_were_returned(self) -> None:
        # Empty positions are a property of the retriever, not of the metric.
        assert precision_at_k(["a"], RELEVANCE, 10) == pytest.approx(1 / 10)

    def test_no_relevant_documents_gives_zero(self) -> None:
        assert precision_at_k(RETRIEVED, {}, 4) == 0.0


class TestRecall:
    def test_recall_counts_against_all_relevant_documents(self) -> None:
        assert recall_at_k(RETRIEVED, RELEVANCE, 2) == pytest.approx(1 / 3)
        assert recall_at_k(RETRIEVED, RELEVANCE, 4) == pytest.approx(2 / 3)

    def test_recall_is_undefined_without_relevant_documents(self) -> None:
        # None, not 0.0: reporting an unmeasured zero would depress a mean.
        assert recall_at_k(RETRIEVED, {}, 4) is None
        assert recall_at_k(RETRIEVED, {"a": 0.0}, 4) is None


class TestNdcg:
    def test_value_matches_the_definition(self) -> None:
        # Actual gains at ranks 1..4: [1, 0, 1, 0]
        expected_dcg = 1 / log2(2) + 1 / log2(4)
        # Ideal ranking uses every relevant document, including the unretrieved e.
        expected_idcg = 1 / log2(2) + 1 / log2(3) + 1 / log2(4)

        assert ndcg_at_k(RETRIEVED, RELEVANCE, 4) == pytest.approx(expected_dcg / expected_idcg)

    def test_perfect_ranking_scores_one(self) -> None:
        assert ndcg_at_k(["a", "c"], {"a": 1.0, "c": 1.0}, 2) == pytest.approx(1.0)

    def test_ideal_is_taken_over_all_judgements_not_over_the_result_list(self) -> None:
        # A retriever that misses a relevant document must be penalised for it, so
        # a shorter result list of only relevant hits is not automatically perfect.
        assert ndcg_at_k(["a"], RELEVANCE, 4) == pytest.approx(
            1.0 / (1 / log2(2) + 1 / log2(3) + 1 / log2(4))
        )

    def test_undefined_without_relevant_documents(self) -> None:
        assert ndcg_at_k(RETRIEVED, {}, 4) is None

    def test_gain_functions_agree_on_binary_relevance(self) -> None:
        linear = ndcg_at_k(RETRIEVED, RELEVANCE, 4, gain_function=GainFunction.LINEAR)
        exponential = ndcg_at_k(RETRIEVED, RELEVANCE, 4, gain_function=GainFunction.EXPONENTIAL)

        assert linear == pytest.approx(exponential)

    def test_gain_functions_differ_on_graded_relevance(self) -> None:
        graded = {"a": 1.0, "c": 3.0}
        linear = ndcg_at_k(["a", "c"], graded, 2, gain_function=GainFunction.LINEAR)
        exponential = ndcg_at_k(["a", "c"], graded, 2, gain_function=GainFunction.EXPONENTIAL)

        assert linear != pytest.approx(exponential)


class TestValidation:
    def test_duplicate_ids_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            precision_at_k(["a", "a"], RELEVANCE, 2)

    def test_k_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="k must be"):
            precision_at_k(RETRIEVED, RELEVANCE, 0)


class TestBundle:
    def test_evaluate_ranking_reports_all_three(self) -> None:
        metrics = evaluate_ranking(RETRIEVED, RELEVANCE, 4)

        assert metrics.k == 4
        assert metrics.n_retrieved == 4
        assert metrics.n_relevant == 3
        assert metrics.precision == pytest.approx(0.5)
        assert metrics.recall == pytest.approx(2 / 3)
        assert metrics.ndcg is not None

    def test_undefined_metrics_stay_none_in_the_bundle(self) -> None:
        metrics = evaluate_ranking(RETRIEVED, {}, 4)

        assert metrics.recall is None
        assert metrics.ndcg is None
        assert metrics.precision == 0.0
