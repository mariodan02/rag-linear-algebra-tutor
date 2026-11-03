"""RQ2 on the two open generators: four files that must stay Nemotron's (D138).

Each new arm is a copy of an RQ2 arm of Nemotron with the generator swapped:
the loop of `experiments/rq2_agentic/config.yaml` and the control of
`control.yaml`, for Llama-3.3-70B and for Qwen3-235B-A22B. A block edited in
Nemotron's file and not here would compare the loop on one model with the loop
of another design on the next, under names that say it is the same loop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from linalg_rag.config import ExperimentConfig, load_experiment_config

REPO = Path(__file__).resolve().parent.parent
NEMOTRON = {
    "loop": REPO / "experiments/rq2_agentic/config.yaml",
    "control": REPO / "experiments/rq2_agentic/control.yaml",
}
OPEN = REPO / "experiments/rq2_open"
MODELS = {
    "small_open": (
        "meta-llama/Llama-3.3-70B-Instruct",
        "6f6073b423013f6a7d4d9f39144961bfbfbc386b",
    ),
    "qwen3": (
        "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
        "e156cb4efae43fbee1a1ab073f946a1377e6b969",
    ),
}
ARMS = [(model, arm) for model in MODELS for arm in NEMOTRON]

IDENTITY = {"experiment_id", "description", "source_path"}


def _dump(config: ExperimentConfig) -> dict[str, Any]:
    dumped = config.model_dump(mode="json", exclude=IDENTITY | {"llm_backend"})
    dumped["agent"]["params"].pop("max_steps", None)
    return dumped


def _open(model: str, arm: str) -> ExperimentConfig:
    return load_experiment_config(OPEN / f"{model}_{arm}.yaml")


@pytest.mark.parametrize(("model", "arm"), ARMS)
def test_it_is_nemotrons_arm_but_for_the_generator_and_the_cap(model: str, arm: str) -> None:
    assert _dump(_open(model, arm)) == _dump(load_experiment_config(NEMOTRON[arm]))


@pytest.mark.parametrize(("model", "arm"), ARMS)
def test_the_generator_is_the_one_rq5_ran(model: str, arm: str) -> None:
    backend = _open(model, arm).llm_backend
    assert backend is not None
    repo, revision = MODELS[model]
    assert backend.params["model_id"] == repo
    assert backend.params["model_version"] == revision
    # The second node is reached through the relay, with the job's key (hpc/rq5_two_node.sbatch).
    assert backend.params["base_url"] == "http://127.0.0.1:8001/v1"
    assert backend.params["api_key_env"] == "RQ5_GENERATOR_API_KEY"


@pytest.mark.parametrize(("model", "arm"), ARMS)
def test_the_step_cap_is_rq5s_for_these_models(model: str, arm: str) -> None:
    config = _open(model, arm)
    assert config.agent is not None
    assert config.agent.params["max_steps"] == 60


@pytest.mark.parametrize(("model", "arm"), ARMS)
def test_the_judge_is_still_nemotron(model: str, arm: str) -> None:
    ours, theirs = _open(model, arm), load_experiment_config(NEMOTRON[arm])
    assert ours.validator_backend == theirs.validator_backend


def test_every_arm_has_its_own_identity() -> None:
    ids = {_open(model, arm).experiment_id for model, arm in ARMS}
    hashes = {_open(model, arm).config_hash() for model, arm in ARMS}
    assert len(ids) == len(hashes) == len(ARMS)
    assert not ids & {load_experiment_config(p).experiment_id for p in NEMOTRON.values()}
