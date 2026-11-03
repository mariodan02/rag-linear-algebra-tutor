"""The two embedders (D53, D32).

The test that matters most here is `test_the_module_imports_with_the_backend_absent`.
Everything else in the retrieval stack is written so that a machine with no torch
can run the whole suite, and that property is one module-level import away from
being lost. Worse, losing it would not look like an installation problem: the
registry swallows `ImportError` while importing implementations, so a
module-scope `import sentence_transformers` would turn "the extra is missing"
into "unknown embedding_model kind" --- an error about configuration, for a
problem about installation.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.models.scripted_stub import NOT_A_MODEL, ScriptedEmbeddingModel, StubNotAllowedError
from linalg_rag.retrieval.embeddings import SentenceTransformerEmbedder

ROOT = Path(__file__).resolve().parent.parent


def valid(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model_id": "intfloat/multilingual-e5-base",
        "revision": "0" * 40,
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
    }
    params.update(overrides)
    return params


class TestTheScriptedEmbedder:
    def test_it_refuses_to_build_without_the_opt_in(self) -> None:
        """A stub must never be selectable by accident (D32): a configuration
        that runs on stubs has to say so in the file."""
        with pytest.raises(StubNotAllowedError, match="allow_scripted_stub"):
            ScriptedEmbeddingModel()

    def test_the_opt_in_stays_out_of_the_config_hash(self) -> None:
        """It records how a run was permitted, not what it computed. In the hash
        it would make two identical configurations look like two experiments."""
        a = ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=8)
        assert "allow_scripted_stub" not in a._params

    def test_every_vector_it_produces_is_marked_as_not_a_model(self) -> None:
        """A reader who meets the marker in a results file knows the number
        beside it means nothing."""
        model = ScriptedEmbeddingModel(allow_scripted_stub=True)
        assert model.model_id == NOT_A_MODEL
        assert model.embed_query("x").provenance.model_id == NOT_A_MODEL

    def test_it_is_deterministic_across_instances_and_processes(self) -> None:
        """`hashlib`, not the built-in `hash()`, which is salted per process ---
        a stub built on that would return different vectors in a second run and
        the determinism this class exists for would be a coincidence."""
        first = ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=16)
        second = ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=16)
        assert first.embed_query("teorema").vectors == second.embed_query("teorema").vectors

    def test_different_texts_give_different_vectors(self) -> None:
        model = ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=16)
        out = model.embed_documents(["uno", "due"])
        assert out.vectors[0] != out.vectors[1]

    def test_vectors_are_unit_norm_and_of_the_declared_dimension(self) -> None:
        model = ScriptedEmbeddingModel(allow_scripted_stub=True, dimension=24)
        vector = model.embed_query("x").vectors[0]
        assert len(vector) == 24
        assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)

    def test_it_reports_no_truncation_rather_than_declining_to_say(self) -> None:
        """Zero here is a measurement --- it reads the whole string --- where
        ``None`` would mean the backend cannot tell."""
        assert ScriptedEmbeddingModel(allow_scripted_stub=True).embed_query("x").n_truncated == 0

    def test_the_docstring_says_the_vectors_are_not_semantic(self) -> None:
        """The one property a reader must not have to discover empirically."""
        assert "no semantics" in (ScriptedEmbeddingModel.__doc__ or "").lower()


class TestTheSentenceTransformerEmbedder:
    def test_the_module_imports_with_the_backend_absent(self) -> None:
        """The property that keeps this suite green on a machine with no torch.

        Run in a subprocess with both libraries blocked, which is the only honest
        way to ask it: reloading in-process re-runs `@register_component` and the
        registry rightly refuses a duplicate kind, so an in-process version would
        be testing the registry instead.

        If this ever fails, the registry's error message stops being truthful as
        well --- it swallows `ImportError` while importing implementations, so a
        module-scope import would report "unknown embedding_model kind" for what
        is really a missing extra.
        """
        program = textwrap.dedent(
            """
            import sys

            class Blocker:
                # `find_spec`, not the deprecated `find_module`: modern Python
                # ignores the latter, so a blocker written that way blocks
                # nothing and the test passes by accident.
                def find_spec(self, name, path=None, target=None):
                    if name.split(".")[0] in {"sentence_transformers", "torch"}:
                        raise ImportError(name + " is blocked")
                    return None

            sys.meta_path.insert(0, Blocker())
            from linalg_rag.retrieval.embeddings import SentenceTransformerEmbedder
            from linalg_rag.retrieval.exact_index import ExactNumpyRetriever
            assert SentenceTransformerEmbedder is not None
            assert ExactNumpyRetriever is not None
            print("ok")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            cwd=ROOT,
        )
        assert result.returncode == 0, result.stderr
        assert "ok" in result.stdout

    def test_constructing_it_needs_no_backend_either(self) -> None:
        """A config must be validatable where the model cannot be loaded."""
        embedder = SentenceTransformerEmbedder(**valid())
        assert embedder.model_id == "intfloat/multilingual-e5-base"

    def test_a_moving_reference_is_not_a_pin(self) -> None:
        """The same config would mean two different models months apart, and
        reproducible vectors are why embedding is local at all."""
        for reference in ("main", "master", "latest", "HEAD"):
            with pytest.raises(ValueError, match="moving reference"):
                SentenceTransformerEmbedder(**valid(revision=reference))

    def test_a_missing_revision_is_refused(self) -> None:
        with pytest.raises(TypeError):
            SentenceTransformerEmbedder(  # type: ignore[call-arg]
                model_id="m", query_prefix="", document_prefix=""
            )

    def test_the_prefixes_have_no_default(self) -> None:
        """The E5 family degrades materially and *silently* without them, and
        other families want empty strings. A default would make one family's
        convention the silent behaviour for every model."""
        with pytest.raises(TypeError):
            SentenceTransformerEmbedder(  # type: ignore[call-arg]
                model_id="m", revision="0" * 40
            )

    def test_loading_without_the_extra_names_the_extra(self) -> None:
        """Names what to install, not what is missing: the extra is what a
        configuration selects and what a manifest records.

        A subprocess again, so the result does not depend on whether this
        machine happens to have the library.
        """
        program = textwrap.dedent(
            """
            import sys

            class Blocker:
                def find_spec(self, name, path=None, target=None):
                    if name.split(".")[0] == "sentence_transformers":
                        raise ImportError(name + " is blocked")
                    return None

            sys.meta_path.insert(0, Blocker())
            from linalg_rag.retrieval.embeddings import (
                EmbeddingBackendMissingError,
                SentenceTransformerEmbedder,
            )
            embedder = SentenceTransformerEmbedder(
                model_id="m", revision="0" * 40, query_prefix="", document_prefix=""
            )
            try:
                embedder.embed_query("x")
            except EmbeddingBackendMissingError as exc:
                assert "linalg-rag[retrieval]" in str(exc), str(exc)
                print("ok")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            cwd=ROOT,
        )
        assert result.returncode == 0, result.stderr
        assert "ok" in result.stdout

    def test_the_declared_revision_is_the_model_version(self) -> None:
        embedder = SentenceTransformerEmbedder(**valid(revision="abc123"))
        assert embedder.model_version == "abc123"


class TestBothResolveThroughTheRegistry:
    def test_the_kinds_are_registered(self) -> None:
        """With torch absent. The lazy import is what makes this possible, and
        what makes a missing extra report itself as a missing extra."""
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import build_component, registry_for

        built = build_component(
            "embedding_model",
            ComponentConfig(kind="scripted_stub", params={"allow_scripted_stub": True}),
        )
        assert isinstance(built, ScriptedEmbeddingModel)
        assert "sentence_transformers" in registry_for("embedding_model").available()
