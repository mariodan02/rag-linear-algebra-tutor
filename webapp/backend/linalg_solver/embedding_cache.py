"""The app's document vectors, kept between restarts, keyed so they cannot go stale.

Building the solver encodes both books with bge-m3, about twenty minutes on a
laptop CPU (measured 2026-09-18: 1,273 s for 535 chunks), and an index held in
memory dies with the process. The vectors themselves weigh
little --- 535 x 1,024 float32 is about 2 MB --- so they are kept on disk.

**Why this is not the cache `DECISIONS.md` refuses** («Cose che sembrano
difetti», §10). That one would persist *chunks* and have to know when the
config, the chunker or the books changed; a copy that stopped matching would
change a number without anything noticing. Here nothing about chunking is
stored. Each vector is filed under the sha256 of **the exact text embedded**,
inside a file named by the embedder's own config hash (model, revision,
prefixes, parameters). A different chunker, budget or book produces different
text, the lookup misses, and the vector is computed.
A hit is the vector this embedder returns for this text.

Only document vectors are cached; a query is always encoded fresh. The index,
the retriever and the chunks are rebuilt every time exactly as in a run. The
file lives under `data/cache/`, which git ignores, and the write is refused if
that ever stops being true (`safety.assert_not_versioned`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from linalg_rag.protocols import EmbeddingModel, EmbeddingOutput
from linalg_rag.safety import assert_not_versioned
from linalg_rag.types import ComponentProvenance

__all__ = ["DEFAULT_CACHE_DIR", "CachingEmbedder"]

DEFAULT_CACHE_DIR = Path("data/cache/webapp")


def _numpy() -> Any:
    import numpy

    return numpy


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachingEmbedder:
    """Implements ``EmbeddingModel``: document vectors from disk when this text was seen."""

    def __init__(self, inner: EmbeddingModel, *, cache_dir: Path, identity: str) -> None:
        """`identity` is the inner embedder's config hash: what makes its vectors its own."""
        self.inner = inner
        self.model_id = inner.model_id
        self.model_version = inner.model_version
        self.path = cache_dir / f"embeddings-{identity[:16]}.npz"
        self.hits = 0
        self.misses = 0
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._provenance: ComponentProvenance | None = None
        if self.path.is_file():
            with _numpy().load(self.path, allow_pickle=False) as stored:
                keys = [str(k) for k in stored["keys"]]
                matrix = stored["vectors"]
                self._vectors = {
                    k: tuple(float(v) for v in row) for k, row in zip(keys, matrix, strict=True)
                }
                self._provenance = ComponentProvenance.model_validate(
                    json.loads(str(stored["provenance"]))
                )

    @property
    def dimension(self) -> int:
        return self.inner.dimension

    def embed_query(self, text: str) -> EmbeddingOutput:
        return self.inner.embed_query(text)

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingOutput:
        keys = [_digest(text) for text in texts]
        missing = [i for i, key in enumerate(keys) if key not in self._vectors]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        truncated: int | None = None
        if missing:
            fresh = self.inner.embed_documents([texts[i] for i in missing])
            for i, vector in zip(missing, fresh.vectors, strict=True):
                self._vectors[keys[i]] = tuple(vector)
            self._provenance = fresh.provenance
            truncated = fresh.n_truncated if len(missing) == len(texts) else None
            self._save()
        assert self._provenance is not None  # set by a load or by a miss
        return EmbeddingOutput(
            vectors=tuple(self._vectors[key] for key in keys),
            provenance=self._provenance,
            # Unknown on a hit: the model was not asked, so it did not count.
            n_truncated=truncated,
        )

    def _save(self) -> None:
        numpy = _numpy()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        assert_not_versioned(self.path, reason="cached document vectors")
        keys = list(self._vectors)
        partial = self.path.with_suffix(".tmp.npz")
        numpy.savez(
            partial,
            keys=numpy.asarray(keys),
            vectors=numpy.asarray([self._vectors[k] for k in keys], dtype=numpy.float32),
            provenance=numpy.asarray(
                json.dumps(self._provenance.model_dump(mode="json") if self._provenance else {})
            ),
        )
        partial.replace(self.path)
