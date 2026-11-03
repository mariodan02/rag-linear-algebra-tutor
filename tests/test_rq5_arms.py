"""RQ5's six arms, and the two guards that keep them one design (D111).

Three generators, two conditions, six files. What makes a difference between two
of them attributable is that they differ where the design says and nowhere else:
in the generator between models, in the retrieval blocks between conditions. A
block edited in one file and not in its siblings would make the comparison one
between two systems, and no run would notice.

The judge is the part most worth pinning, because it is the part D46 used to
move silently with the generator: every arm names the same judge, at the same
revision, and an RQ5 config that names none is refused.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from linalg_rag.config import ExperimentConfig, load_experiment_config
from linalg_rag.evaluation.benchmarks import run_rq5

REPO = Path(__file__).resolve().parent.parent
ARMS = REPO / "experiments/rq5_open_vs_commercial"
MODELS = ("small_open", "nemotron", "commercial", "qwen3")  # qwen3: D131
CONDITIONS = ("no_retrieval", "retrieval")
RETRIEVAL_BLOCKS = {"extractor", "chunker", "embedding_model", "retriever"}
ALWAYS_DIFFERENT = {"experiment_id", "description", "source_path"}

#: sha256 of `prompts/generation/formalise.yaml` at 37689e4, the commit of the
#: `rq3_gal_final` run the chapter cites (D103). The RQ5 arms use v17 so the
#: reference generator is measured under the prompt its earlier runs used.
V17_SHA256 = "b240921e5cb2dbdd6bd6fb35a315dcbd0ceff0460f52521cd39fbe72d13f6aab"


def _load(model: str, condition: str) -> ExperimentConfig:
    return load_experiment_config(ARMS / f"{model}_{condition}.yaml")


def _dump(config: ExperimentConfig, exclude: set[str]) -> dict[str, Any]:
    return config.model_dump(mode="json", exclude=exclude | ALWAYS_DIFFERENT)


def _load_downstream() -> ModuleType:
    path = REPO / "scripts" / "rq1_downstream.py"
    spec = importlib.util.spec_from_file_location("rq1_downstream", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_directory_holds_exactly_the_eight_arms() -> None:
    expected = {f"{m}_{c}.yaml" for m in MODELS for c in CONDITIONS}
    assert {p.name for p in ARMS.glob("*.yaml")} == expected


#: The differences outside the generator block, each held here by name so that a
#: third cannot hide behind them. Per path: the value each model carries, and the
#: value every model not named carries (`_ABSENT`: the key is not there).
#:
#: - D126: GPT-5.2 refuses temperature 0 --- measured, with OpenRouter asked to
#:   refuse rather than drop what it cannot honour --- so the commercial arm sends
#:   none. D112 had named this case in advance.
#: - D132: the two open generators are re-run with the step cap at 60, because
#:   they wrote past twenty steps on up to four solutions in ten. The other two
#:   keep the default of twenty, which is why the key is absent there.
_ABSENT = object()
ARM_ONLY: dict[tuple[str, ...], tuple[dict[str, Any], Any]] = {
    ("agent", "params", "temperature"): ({"commercial": None}, 0.0),
    ("agent", "params", "max_steps"): ({"small_open": 60, "qwen3": 60}, _ABSENT),
}


def _without(dump: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    """A copy of ``dump`` with the value at ``path`` removed, if it is there."""
    out = json.loads(json.dumps(dump))
    node = out
    for key in path[:-1]:
        node = node[key]
    node.pop(path[-1], None)
    return out


def _at(dump: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = dump
    for key in path:
        if key not in node:
            return _ABSENT
        node = node[key]
    return node


@pytest.mark.parametrize("condition", CONDITIONS)
def test_models_differ_in_the_generator_alone(condition: str) -> None:
    dumps = {m: _dump(_load(m, condition), {"llm_backend"}) for m in MODELS}
    for path, (named, default) in ARM_ONLY.items():
        for model, dump in dumps.items():
            assert _at(dump, path) == named.get(model, default), (model, path)
        dumps = {m: _without(d, path) for m, d in dumps.items()}
    first, *rest = dumps.values()
    assert all(d == first for d in rest)


@pytest.mark.parametrize("model", MODELS)
def test_conditions_differ_in_retrieval_alone(model: str) -> None:
    without, with_ = _load(model, "no_retrieval"), _load(model, "retrieval")
    exclude = RETRIEVAL_BLOCKS | {"extras"}
    assert _dump(without, exclude) == _dump(with_, exclude)
    assert without.retriever is None and with_.retriever is not None
    # Every extra the no-retrieval arm has, the retrieval arm has identically.
    assert {k: with_.extras[k] for k in without.extras} == dict(without.extras)


def test_every_arm_names_one_judge_the_reference_model_at_its_revision() -> None:
    reference = _load("nemotron", "no_retrieval").llm_backend
    assert reference is not None
    for model in MODELS:
        for condition in CONDITIONS:
            assert _load(model, condition).validator_backend == reference


def test_the_retrieval_arms_share_one_cell() -> None:
    cells = [_load(m, "retrieval").extras["retrieval_cell"] for m in MODELS]
    assert cells[0] == cells[1] == cells[2]


def test_the_arms_use_prompt_v17_byte_for_byte() -> None:
    config = _load("nemotron", "no_retrieval")
    assert config.agent is not None
    path = REPO / config.agent.params["formalise_prompt_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == V17_SHA256


class TestTheJudgeSlot:
    def test_an_rq5_config_without_its_own_judge_is_refused(self) -> None:
        raw = _load("nemotron", "no_retrieval").model_dump(exclude={"source_path"})
        raw["validator_backend"] = None
        with pytest.raises(ValueError, match="validator_backend"):
            ExperimentConfig(**raw)

    def test_a_judge_backend_with_no_judge_is_refused(self) -> None:
        raw = _load("nemotron", "no_retrieval").model_dump(exclude={"source_path"})
        raw.update(research_question="rq3", validator=None)
        with pytest.raises(ValueError, match="no validator"):
            ExperimentConfig(**raw)

    def test_an_unset_slot_leaves_the_hash_of_older_configs_alone(self) -> None:
        """Checkpoints and manifests of closed runs are keyed by this hash."""
        from linalg_rag.config import canonical_hash

        config = load_experiment_config(REPO / "experiments/rq3_gal_final/config.yaml")
        legacy = config.model_dump(mode="json", exclude={"source_path", "validator_backend"})
        assert config.config_hash() == canonical_hash(legacy)
        assert "validator_backend" not in config.snapshot()


class TestTheNoRetrievalProcedure:
    def _context(self, **update: Any) -> Any:
        config = _load("nemotron", "no_retrieval")
        return SimpleNamespace(config=config.model_copy(update=update), writer=None)

    def test_a_retriever_is_refused(self) -> None:
        retrieval = _load("nemotron", "retrieval")
        context = self._context(retriever=retrieval.retriever)
        with pytest.raises(ValueError, match="WITHOUT retrieval"):
            run_rq5(context)

    def test_a_benchmark_leg_is_refused(self) -> None:
        context = self._context(extras={"gal_items": "x", "umath_csv": "y"})
        with pytest.raises(ValueError, match="umath_csv"):
            run_rq5(context)


class TestTheCellGuard:
    downstream = _load_downstream()

    def _args(self, **update: Any) -> Namespace:
        cell = _load("nemotron", "retrieval").extras["retrieval_cell"]
        values = {
            "size": cell["size"],
            "k": cell["k"],
            "context_characters": cell["context_characters"],
            "reformulations": Path(cell["reformulations"]),
        }
        values.update(update)
        return Namespace(**values)

    def test_the_pinned_cell_runs(self) -> None:
        config = _load("nemotron", "retrieval")
        assert self.downstream.refuse_cell(config, self._args()) is None

    @pytest.mark.parametrize(
        "update", [{"k": 5}, {"size": 1024}, {"context_characters": 8000}, {"reformulations": None}]
    )
    def test_any_other_flag_is_refused(self, update: dict[str, Any]) -> None:
        config = _load("nemotron", "retrieval")
        assert "pins" in self.downstream.refuse_cell(config, self._args(**update))

    def test_a_config_that_pins_nothing_is_not_checked(self) -> None:
        config = load_experiment_config(REPO / "experiments/rq1_downstream/config.yaml")
        assert self.downstream.refuse_cell(config, self._args(k=99)) is None
