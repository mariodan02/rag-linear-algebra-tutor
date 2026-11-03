"""The app's vector cache: a hit is this embedder's vector for this exact text.

The property that makes it safe (and unlike the chunk cache `DECISIONS.md` («Cose che sembrano difetti», §10)
refuses) is that it is keyed by the text embedded and by the embedder's identity,
so anything that changes a chunk misses rather than reading a stale vector.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from linalg_rag.protocols import EmbeddingOutput
from linalg_rag.types import ComponentProvenance
from linalg_solver.embedding_cache import CachingEmbedder

pytest.importorskip("numpy")

PROV = ComponentProvenance(component="embedding_model", implementation="t", config_hash="0" * 64)


class _Counting:
    """A deterministic embedder that counts what it was asked to encode."""

    model_id = "counting"
    model_version: str | None = "1"
    dimension = 3

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def _vector(self, text: str) -> tuple[float, ...]:
        return (float(len(text)), float(text.count("a")), 1.0)

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingOutput:
        self.encoded.extend(texts)
        return EmbeddingOutput(
            vectors=tuple(self._vector(t) for t in texts), provenance=PROV, n_truncated=0
        )

    def embed_query(self, text: str) -> EmbeddingOutput:
        self.encoded.append(text)
        return EmbeddingOutput(vectors=(self._vector(text),), provenance=PROV)


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    # `assert_not_versioned` asks git; a tmp dir is outside every repository.
    return tmp_path / "cache"


def test_a_restart_reads_the_same_vectors_without_encoding(cache_dir: Path) -> None:
    first = _Counting()
    before = CachingEmbedder(first, cache_dir=cache_dir, identity="a" * 64).embed_documents(
        ["alfa", "beta"]
    )
    second = _Counting()
    cached = CachingEmbedder(second, cache_dir=cache_dir, identity="a" * 64)
    after = cached.embed_documents(["alfa", "beta"])
    assert second.encoded == []
    assert after.vectors == before.vectors
    assert (cached.hits, cached.misses) == (2, 0)
    assert after.n_truncated is None  # not asked, so not counted


def test_changed_text_misses_and_only_it_is_encoded(cache_dir: Path) -> None:
    CachingEmbedder(_Counting(), cache_dir=cache_dir, identity="a" * 64).embed_documents(["alfa"])
    inner = _Counting()
    output = CachingEmbedder(inner, cache_dir=cache_dir, identity="a" * 64).embed_documents(
        ["alfa", "alfa!"]
    )
    assert inner.encoded == ["alfa!"]
    assert output.vectors[1] == inner._vector("alfa!")


def test_another_embedder_identity_shares_nothing(cache_dir: Path) -> None:
    CachingEmbedder(_Counting(), cache_dir=cache_dir, identity="a" * 64).embed_documents(["alfa"])
    inner = _Counting()
    CachingEmbedder(inner, cache_dir=cache_dir, identity="b" * 64).embed_documents(["alfa"])
    assert inner.encoded == ["alfa"]


def test_queries_are_never_cached(cache_dir: Path) -> None:
    inner = _Counting()
    cached = CachingEmbedder(inner, cache_dir=cache_dir, identity="a" * 64)
    cached.embed_query("rango")
    cached.embed_query("rango")
    assert inner.encoded == ["rango", "rango"]


def test_the_cache_lives_where_git_ignores_it() -> None:
    from linalg_rag.safety import is_versioned_path
    from linalg_solver.embedding_cache import DEFAULT_CACHE_DIR

    assert not is_versioned_path(Path(__file__).resolve().parents[2] / DEFAULT_CACHE_DIR / "x.npz")
