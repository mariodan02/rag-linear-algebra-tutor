"""RQ5 changes the model by editing the endpoint block of a config, and nothing else.

`test_chat_backend.py` pins the backend on its own. What it cannot show is the
claim RQ5's design rests on: that a *real* experiment config, with only
`llm_backend.params` rewritten to another host and another model, builds the same
generator and the same judge and puts the new model on the wire --- with no
branch anywhere that learns which provider answered.

The config used is `rq3_gal_final`, the one the chapter cites. No network: the
module's transport is replaced before the backend is built.

The last two tests are about the judge. Without a backend of its own it is
handed the generator's (D46), so swapping the endpoint swaps the instrument too;
RQ5 holds it fixed by declaring `validator_backend` (D111).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.config import ExperimentConfig, load_experiment_config
from linalg_rag.models import chat_backend
from linalg_rag.models.registry import build_component
from linalg_rag.types import ContentRef, EvaluationItem, VerifiabilityStratum

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "experiments/rq3_gal_final/config.yaml"

OTHER_ENDPOINT = {
    "base_url": "https://api.example.invalid/v1",
    "model_id": "vendor/some-model-2026-01-01",
    "model_version": "vendor/some-model-2026-01-01",
    "api_key_env": "RQ5_SWAP_TEST_KEY",
}

#: Parses as phase A's reply; phase B and the judge read it as malformed, which
#: they count or abstain on. Only the requests are under test here.
REPLY = {"choices": [{"message": {"content": json.dumps({"steps": [{"statement": "x"}]})}}]}


def _swapped(config: ExperimentConfig) -> ExperimentConfig:
    assert config.llm_backend is not None
    backend = config.llm_backend.model_copy(
        update={"params": {**config.llm_backend.params, **OTHER_ENDPOINT}}
    )
    return config.model_copy(update={"llm_backend": backend})


def _build(config: ExperimentConfig) -> tuple[Any, Any, Any]:
    backend = build_component("llm_backend", config.llm_backend)
    generator = build_component("agent", config.agent, backend=backend)
    judge = build_component("validator", config.validator, backend=backend)
    assert backend is not None and generator is not None and judge is not None
    return backend, generator, judge


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []

    def transport(url: str, headers: Mapping[str, str], body: bytes, timeout_s: float) -> Any:
        requests.append({"url": url, "headers": dict(headers), "payload": json.loads(body)})
        return REPLY

    monkeypatch.setattr(chat_backend, "_http_transport", transport)
    monkeypatch.setenv("RQ5_SWAP_TEST_KEY", "not-a-real-key")
    return requests


def test_the_two_configs_differ_in_the_endpoint_block_alone() -> None:
    original = load_experiment_config(CONFIG)
    swapped = _swapped(original)
    exclude = {"llm_backend", "source_path"}
    assert original.model_dump(exclude=exclude) == swapped.model_dump(exclude=exclude)
    assert original.config_hash() != swapped.config_hash()


def test_generator_and_judge_reach_the_new_model_without_code_changes(
    sent: list[dict[str, Any]],
) -> None:
    _, generator, judge = _build(_swapped(load_experiment_config(CONFIG)))

    solution = generator.solve("problema sintetico, nessun testo del corpus", item_id="i1")
    item = EvaluationItem(
        item_id="i1",
        topic="t",
        stratum=VerifiabilityStratum.NOT,
        problem_ref=ContentRef(relative_path="items.yaml", key="i1"),
    )
    judge.validate(item, solution, problem="problema sintetico")

    # Phase A, at least one phase-B call, and the judge.
    assert len(sent) >= 3
    for request in sent:
        assert request["url"] == "https://api.example.invalid/v1/chat/completions"
        assert request["payload"]["model"] == OTHER_ENDPOINT["model_id"]
        assert request["headers"]["Authorization"] == "Bearer not-a-real-key"
    # What each component asked for survives the swap: it belongs to the
    # component's config, not to the host.
    assert all(r["payload"]["response_format"] == {"type": "json_object"} for r in sent)


def test_the_provenance_names_the_model_that_answered(sent: list[dict[str, Any]]) -> None:
    _, generator, _ = _build(_swapped(load_experiment_config(CONFIG)))
    solution = generator.solve("problema sintetico", item_id="i1")
    assert solution.provenance.model_id == OTHER_ENDPOINT["model_id"]
    assert solution.provenance.model_version == OTHER_ENDPOINT["model_version"]


def test_without_its_own_backend_the_judge_is_the_generators_model() -> None:
    """D46's default, unchanged for every config written before RQ5."""
    backend, generator, judge = _build(_swapped(load_experiment_config(CONFIG)))
    assert generator.backend is backend
    assert judge.backend is backend


def test_a_declared_validator_backend_holds_the_judge_while_the_generator_moves() -> None:
    """What RQ5 needed and did not have: the runner hands the judge its own model (D111)."""
    from linalg_rag.experiments.run import _build_components

    original = load_experiment_config(CONFIG)
    assert original.llm_backend is not None
    config = _swapped(original).model_copy(update={"validator_backend": original.llm_backend})
    built = _build_components(config)

    assert built["agent"].backend.model_id == OTHER_ENDPOINT["model_id"]
    assert built["validator"].backend.model_id == "nvidia/nemotron-3-super-120b-a12b"
    assert built["validator"].backend is built["validator_backend"]
    assert built["agent"].backend is built["llm_backend"]
