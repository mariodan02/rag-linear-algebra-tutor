"""Local sentence embeddings from a pinned multilingual checkpoint.

**Local rather than an API**, decided on three grounds. The corpus is Italian,
so the model has to be multilingual either way. RQ1 re-embeds the whole corpus
once per (chunking strategy x model) cell, so per-call pricing scales with the
experimental design rather than with the corpus. And a pinned local checkpoint
returns the same vectors in six months, whereas a provider may deprecate a model
in the middle of an experiment --- reproducibility being the column that decided
it.

**The price, stated rather than minimised**: torch is a heavy dependency. So it
is an optional extra and every import of it is lazy. The package imports, the
registry resolves this kind, and the whole test suite passes on a machine with
no torch installed --- which is the machine this was written on.

**What silently goes wrong here, and what this module does about it.** A
sentence-transformer truncates its input at ``max_seq_length`` **without saying
so**. This corpus is notation-dense Italian, where a display matrix costs many
tokens and few characters, so a large ``chunk_size`` arm of RQ1 can exceed the
limit while a small one does not. The sweep would then be measuring how much of
each chunk was discarded and reporting it as a finding about chunking. Every
:class:`~linalg_rag.protocols.EmbeddingOutput` from here therefore carries
``n_truncated`` and ``max_input_tokens``, counted rather than raised on: the
truncation is a real property of the pair (chunk size, model) and RQ1 wants it
reported, not made unrunnable.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from linalg_rag.config import describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import EmbeddingOutput
from linalg_rag.types import ComponentProvenance

__all__ = [
    "EmbeddingBackendMissingError",
    "SentenceTransformerEmbedder",
]

#: References that move. A pin has to name one revision, and these name whatever
#: the repository happens to hold today.
_MOVING_REFS = frozenset({"main", "master", "latest", "head", "dev"})


class EmbeddingBackendMissingError(RuntimeError):
    """`sentence-transformers` is not installed.

    Names the *extra* rather than the package, because the extra is what a
    configuration selects and what a manifest records.
    """


@register_component("embedding_model", "sentence_transformers")
class SentenceTransformerEmbedder:
    """A pinned sentence-transformer. Implements ``EmbeddingModel``.

    Constructor arguments are the config schema --- the registry passes a
    component's ``params`` as keyword arguments, so this signature is what a
    YAML block may contain and what enters the config hash.
    """

    component_name = "embedding_model"

    def __init__(
        self,
        *,
        model_id: str,
        revision: str,
        query_prefix: str,
        document_prefix: str,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        """
        ``revision`` is **required and may not be a branch**. A branch is a
        moving reference, so the same configuration would produce different
        vectors months apart --- and reproducible vectors are the reason local
        embedding was chosen over an API at all. Pinning is therefore enforced
        rather than recommended.

        ``query_prefix`` and ``document_prefix`` are **required with no
        default**. The E5 family is trained with ``"query: "`` / ``"passage: "``
        and degrades materially and *silently* without them; other families want
        empty strings. A default would make one family's convention the silent
        behaviour for every model, which is the shape of error that produces a
        worse number and no symptom. Pass ``""`` deliberately when the model
        wants none.
        """
        if not model_id.strip():
            raise ValueError("model_id is required")
        if not revision.strip():
            raise ValueError(
                "revision is required: an unpinned model returns different vectors "
                "later, and reproducibility is why embedding is local at all"
            )
        if revision.strip().lower() in _MOVING_REFS:
            raise ValueError(
                f"revision {revision!r} is a moving reference, not a pin. Use the "
                "commit sha the model was fetched at, read off the downloaded "
                "snapshot --- a branch name would let the same config mean two "
                "different models."
            )
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        self.model_id = model_id
        self.model_version: str | None = revision
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        self.device = device
        self._params: dict[str, Any] = {
            "model_id": model_id,
            "revision": revision,
            "query_prefix": query_prefix,
            "document_prefix": document_prefix,
            "batch_size": batch_size,
            "device": device,
        }
        self._model: Any | None = None
        self._library_version: str | None = None

    # -- the lazy half ------------------------------------------------------

    def _load(self) -> Any:
        """Import and load on first use, never at module import.

        Two things depend on this being lazy. A config can be *validated* and
        this kind can *resolve* on a machine with no torch. And the registry
        swallows ``ImportError`` while importing implementations, so a
        module-level import would turn "the extra is not installed" into
        "unknown embedding_model kind" --- an error about configuration for a
        problem about installation.
        """
        if self._model is not None:
            return self._model
        try:
            import sentence_transformers
        except ImportError as exc:
            raise EmbeddingBackendMissingError(
                "sentence-transformers is not installed. Install the extra: "
                "pip install 'linalg-rag[retrieval]'. It is optional because the "
                "embedding stack is an RQ1 experimental variable, so a machine that "
                "only aggregates results needs neither it nor torch."
            ) from exc
        self._library_version = getattr(sentence_transformers, "__version__", None)
        self._model = sentence_transformers.SentenceTransformer(
            self.model_id, revision=self.model_version, device=self.device
        )
        return self._model

    @property
    def dimension(self) -> int:
        """Read from the loaded model, never declared in config.

        A declared dimension that disagreed with the model would corrupt every
        score with nothing able to catch it, so the number comes from the only
        thing that knows it. Reading this loads the model.
        """
        model = self._load()
        size = model.get_sentence_embedding_dimension()
        return int(size)

    @property
    def resolved_device(self) -> str:
        """The device the model actually landed on, asked rather than assumed.

        ``device`` in the config is normally ``None``, meaning "whatever
        sentence-transformers picks" --- which is a GPU where one exists and a CPU
        where none does. Two runs of the same config on different machines
        therefore produce **different vectors under the same config hash**, and
        that is deliberate: `_provenance` keeps environment facts out of the hash
        so one config does not read as two experiments.

        Kept out of the hash, a fact still has to be recorded somewhere, or an
        RQ1 table can silently mix arms embedded on different hardware ---
        exactly the comparison RQ1 must not make. `SeedState.torch_cuda` is not
        that record: it says CUDA was seeded, not that this model used it.
        Reading this loads the model.
        """
        return str(self._load().device)

    @property
    def max_input_tokens(self) -> int | None:
        model = self._load()
        limit = getattr(model, "max_seq_length", None)
        return int(limit) if limit else None

    # -- provenance ---------------------------------------------------------

    def _provenance(self) -> ComponentProvenance:
        # The library version is deliberately NOT in the hash. Environment
        # facts belong to the run manifest --- `seeding.py` already records them
        # --- and putting one here would make the hash machine-dependent, so the
        # same config on two machines would look like two experiments. It rides
        # in `version`, which the hash does not cover.
        return describe_component(
            self,
            self._params,
            version=self._library_version,
            model_id=self.model_id,
            model_version=self.model_version,
        )

    # -- the protocol -------------------------------------------------------

    def _encode(self, texts: Sequence[str], prefix: str) -> EmbeddingOutput:
        model = self._load()
        started = time.perf_counter()
        prepared = [f"{prefix}{text}" for text in texts]
        vectors = model.encode(
            prepared,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            # We ASK for unnormalised vectors, because the index owns the
            # metric --- but this checkpoint normalises anyway, and the comment
            # here claimed otherwise until it was checked. bge-m3's own
            # `modules.json` is Transformer -> Pooling -> **Normalize**, and the
            # flag governs `encode`, not the model's final module: the vectors
            # come back with norm 1.000, measured on an A100 run of 2026-09-08.
            #
            # Nothing downstream moves --- cosine over already-unit vectors gives
            # the same ranking, which is exactly why nobody noticed --- and the
            # flag stays because it is the right request to make: an embedder
            # without a `Normalize` module will honour it, and then the sentence
            # above becomes true again rather than silently wrong.
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return EmbeddingOutput(
            vectors=tuple(tuple(float(value) for value in row) for row in vectors),
            provenance=self._provenance(),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            n_truncated=self._count_truncated(model, prepared),
            max_input_tokens=self.max_input_tokens,
        )

    def _count_truncated(self, model: Any, texts: Sequence[str]) -> int | None:
        """How many inputs the model cut. ``None`` when it cannot be asked.

        ``None`` is not zero: it says the backend did not measure, the same
        distinction `recall_at_k` draws by returning ``None`` for an undefined
        rate rather than ``0.0``. A silent zero here would read as "nothing was
        truncated" and is the whole defect this field exists for.
        """
        limit = getattr(model, "max_seq_length", None)
        tokenizer = getattr(model, "tokenizer", None)
        if not limit or tokenizer is None:
            return None
        try:
            lengths = [len(tokenizer.encode(text, add_special_tokens=True)) for text in texts]
        except Exception:  # pragma: no cover - tokenizer shapes vary by model
            return None
        return sum(1 for length in lengths if length > int(limit))

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingOutput:
        return self._encode(texts, self.document_prefix)

    def embed_query(self, text: str) -> EmbeddingOutput:
        return self._encode([text], self.query_prefix)
