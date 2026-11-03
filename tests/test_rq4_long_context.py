"""The RQ4 runner refuses what would mislabel a cell, before a model is asked."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from linalg_rag.config import load_experiment_config
from linalg_rag.generation.long_context import BookText, CorpusContext

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "experiments" / "rq4_rag_vs_longcontext" / "config.yaml"
RQ5_ARM = ROOT / "experiments" / "rq5_open_vs_commercial" / "nemotron_no_retrieval.yaml"


def _runner() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rq4_long_context", ROOT / "scripts" / "rq4_long_context.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_shipped_config_is_accepted() -> None:
    assert _runner().refuse_config(load_experiment_config(CONFIG)) is None


def test_a_config_with_a_retriever_is_refused() -> None:
    config = SimpleNamespace(retriever=object(), embedding_model=None, extras={})
    assert "retrieves nothing" in _runner().refuse_config(config)


def test_a_missing_book_order_is_refused() -> None:
    config = SimpleNamespace(retriever=None, embedding_model=None, extras={"tokenizer": {}})
    assert "book_order" in _runner().refuse_config(config)


def test_the_generator_is_rq5s_nemotron_arm() -> None:
    """D109: the long-context arm differs from the RAG arms in context only. The
    generator, prompt, judge and verifier are RQ5's Nemotron arm, block for block;
    the generator's timeout is the one declared difference."""
    ours, theirs = load_experiment_config(CONFIG), load_experiment_config(RQ5_ARM)
    assert ours.agent == theirs.agent
    assert ours.verifier == theirs.verifier
    assert ours.validator == theirs.validator
    assert ours.validator_backend == theirs.validator_backend
    assert ours.llm_backend is not None and theirs.llm_backend is not None
    mine = {k: v for k, v in ours.llm_backend.params.items() if k != "timeout_s"}
    other = {k: v for k, v in theirs.llm_backend.params.items() if k != "timeout_s"}
    assert ours.llm_backend.kind == theirs.llm_backend.kind and mine == other


def test_a_corpus_that_does_not_fit_is_inapplicable_not_truncated() -> None:
    book = BookText(document_id="b", text="a b c d", regions=((0, 7),), units={})
    corpus = CorpusContext([book], token_starts=[0, 2, 4, 6])
    config = SimpleNamespace(
        extras={"long_context_window_tokens": 100},
        agent=SimpleNamespace(params={"max_output_tokens": 50}),
    )
    assert "INAPPLICABLE" in _runner().refuse_window(config, corpus)


def test_a_book_order_that_names_the_wrong_books_is_refused() -> None:
    corpus = SimpleNamespace(
        document=SimpleNamespace(document_id="x"), text="", regions=(), units=()
    )
    assert "does not name" in _runner().books_in_order([corpus], ["y"])
