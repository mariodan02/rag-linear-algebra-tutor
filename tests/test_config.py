"""Config validation.

A config file is the complete description of a run, so a typo must be an error
rather than a silently different experiment.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from linalg_rag.config import (
    LEXICAL_RETRIEVER_KINDS,
    ConfigError,
    ExperimentConfig,
    load_experiment_config,
)
from linalg_rag.safety import CorpusLeakError, repository_root


def _minimal(output_root: Path) -> dict[str, object]:
    return {
        "experiment_id": "synthetic_test_run",
        "research_question": "rq1",
        "seed": 0,
        "paths": {
            "data_root": str(output_root / "data"),
            "content_root": str(output_root / "content"),
            "output_root": str(output_root / "out"),
        },
        "evaluation": {"eval_sets": ["synthetic_eval_set"]},
        "chunker": {"kind": "fixed_size", "params": {"chunk_size": 100, "overlap": 10}},
    }


def _write(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


class TestLoading:
    def test_valid_config_loads(self, tmp_path: Path) -> None:
        config = load_experiment_config(_write(tmp_path, _minimal(tmp_path)))

        assert config.experiment_id == "synthetic_test_run"
        assert config.research_question == "rq1"
        assert config.chunker is not None
        assert config.chunker.kind == "fixed_size"
        assert config.source_path is not None

    def test_missing_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_experiment_config(tmp_path / "absent.yaml")

    def test_empty_file_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("", encoding="utf-8")

        with pytest.raises(ConfigError, match="empty"):
            load_experiment_config(path)


class TestValidation:
    def test_unknown_key_is_rejected(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["chunk_sze"] = 100  # a typo, not a new feature

        with pytest.raises(ConfigError):
            load_experiment_config(_write(tmp_path, payload))

    def test_unknown_research_question_is_rejected(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["research_question"] = "rq9"

        with pytest.raises(ConfigError, match="research_question"):
            load_experiment_config(_write(tmp_path, payload))

    def test_retriever_without_embedding_model_is_rejected(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["retriever"] = {"kind": "synthetic", "params": {}}

        with pytest.raises(ConfigError, match="embedding_model"):
            load_experiment_config(_write(tmp_path, payload))

    def test_agent_without_backend_is_rejected(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["agent"] = {"kind": "synthetic", "params": {}}

        with pytest.raises(ConfigError, match="llm_backend"):
            load_experiment_config(_write(tmp_path, payload))

    def test_unsorted_retrieval_k_is_rejected(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["evaluation"] = {"eval_sets": ["synthetic"], "retrieval_k": [5, 1]}

        with pytest.raises(ConfigError):
            load_experiment_config(_write(tmp_path, payload))

    def test_source_path_cannot_be_set_from_the_file(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["source_path"] = "/somewhere/else.yaml"

        with pytest.raises(ConfigError, match="source_path"):
            load_experiment_config(_write(tmp_path, payload))


class TestTheLexicalKindsAgreeWithTheRegistry:
    """`LEXICAL_RETRIEVER_KINDS` is a list in `config.py` because a config is
    validated before any component is built, and the registry knows the same
    fact as `REQUIRES_EMBEDDING_MODEL`. Two places holding one fact is how this
    repository's stale claims happen, so they are held against each other."""

    def test_the_list_names_exactly_the_kinds_that_need_no_embedder(self) -> None:
        import linalg_rag.retrieval  # noqa: F401  (registration is an import side effect)
        from linalg_rag.models.registry import registry_for

        registry = registry_for("retriever")
        without = {
            kind
            for kind in registry.available()
            if not getattr(registry._factories[kind], "REQUIRES_EMBEDDING_MODEL", False)
        }
        assert without == set(LEXICAL_RETRIEVER_KINDS)

    def test_a_lexical_retriever_loads_without_an_embedding_model(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["retriever"] = {"kind": "bm25", "params": {"top_k": 5}}
        config = load_experiment_config(_write(tmp_path, payload))
        assert config.retriever is not None and config.embedding_model is None

    def test_a_dense_retriever_without_one_is_still_refused(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        payload["retriever"] = {"kind": "exact_numpy", "params": {"top_k": 5}}
        with pytest.raises(ConfigError, match="without embedding_model"):
            load_experiment_config(_write(tmp_path, payload))


class TestOutputSafety:
    def test_versioned_output_root_is_refused_at_load_time(self, tmp_path: Path) -> None:
        # Skips rather than asserts, like the guards in test_safety.py: outside a
        # git checkout there is no versioned path to refuse, so the test has
        # nothing to say. Asserting here made the suite fail in an exported tree
        # for a reason unrelated to the code under test.
        root = repository_root()
        if root is None:
            pytest.skip("not running inside a repository checkout")
        payload = _minimal(tmp_path)
        paths = payload["paths"]
        assert isinstance(paths, dict)
        paths["output_root"] = str(root / "src" / "outputs")

        with pytest.raises(CorpusLeakError, match="versioned path"):
            load_experiment_config(_write(tmp_path, payload))


class TestHashing:
    def test_hash_is_insensitive_to_key_order(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        reordered = dict(reversed(list(payload.items())))

        first = ExperimentConfig(**payload).config_hash()
        second = ExperimentConfig(**reordered).config_hash()

        assert first == second
        assert len(first) == 64

    def test_hash_changes_with_a_parameter(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        baseline = ExperimentConfig(**payload).config_hash()

        payload["chunker"] = {"kind": "fixed_size", "params": {"chunk_size": 200}}
        changed = ExperimentConfig(**payload).config_hash()

        assert baseline != changed

    def test_hash_ignores_where_the_file_lives(self, tmp_path: Path) -> None:
        payload = _minimal(tmp_path)
        here = ExperimentConfig(**payload, source_path=Path("a.yaml")).config_hash()
        there = ExperimentConfig(**payload, source_path=Path("b/c.yaml")).config_hash()

        assert here == there

    def test_component_hashes_cover_configured_stages_only(self, tmp_path: Path) -> None:
        config = ExperimentConfig(**_minimal(tmp_path))

        assert set(config.component_hashes()) == {"chunker"}
