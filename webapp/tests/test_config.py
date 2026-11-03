"""The app's config is RQ2's agentic arm, except in what the app declares.

The solver must run the system the thesis measures, not a cousin of it: the same
index cell, prompts, generator, CAS budgets, judge and loop rules. It may differ
in exactly five things, each argued in the file's header --- its identity, the
dirty-worktree refusal, the key protecting its endpoint, the generator's step
cap (60, as RQ5's re-runs, D132) and, live, the language the steps are asked in ---
and this holds it there, as `tests/test_rq2_arms.py` does for RQ2's own arms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from linalg_rag.agent.loop import LoopRules
from linalg_rag.config import ExperimentConfig, load_experiment_config
from linalg_rag.retrieval.tool_face import TOOL_NAME

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "webapp/config/solver.yaml"
ARM = REPO / "experiments/rq2_agentic/config.yaml"

KEY_ENV = "LINALG_RAG_VLLM_KEY"


def _comparable(config: ExperimentConfig) -> dict[str, Any]:
    dumped = config.model_dump(
        mode="json",
        exclude={"experiment_id", "description", "source_path", "allow_dirty_worktree"},
    )
    for backend in ("llm_backend", "validator_backend"):
        dumped[backend]["params"].pop("api_key_env", None)
    dumped["agent"]["params"].pop("max_steps", None)
    # Where the page looks for recorded runs: about this machine, not the system.
    dumped["extras"].pop("webapp", None)
    return dumped


def test_it_is_the_rq2_arm_but_for_what_it_declares() -> None:
    assert _comparable(load_experiment_config(APP)) == _comparable(load_experiment_config(ARM))


def test_both_backends_name_the_key_and_never_hold_it() -> None:
    app = load_experiment_config(APP)
    for backend in (app.llm_backend, app.validator_backend):
        assert backend is not None
        assert backend.params["api_key_env"] == KEY_ENV
        assert "api_key" not in backend.params


def test_its_caps_are_the_ones_the_probes_fixed() -> None:
    """The caps were a fourth difference until D117 C fixed the thesis's."""
    app = LoopRules.from_extras(load_experiment_config(APP).extras, search_tool=TOOL_NAME)
    arm = LoopRules.from_extras(load_experiment_config(ARM).extras, search_tool=TOOL_NAME)
    assert app.caps_known
    assert (app.max_regenerations, app.max_searches) == (arm.max_regenerations, arm.max_searches)


def test_it_is_not_an_experiment_anyone_could_resume() -> None:
    """Its own id: a hash that collides with RQ2's would read as a run of it."""
    app, arm = load_experiment_config(APP), load_experiment_config(ARM)
    assert app.experiment_id != arm.experiment_id
    assert app.config_hash() != arm.config_hash()


def test_it_names_where_the_runs_are_and_no_absolute_path() -> None:
    """The extra roots are configured, not written in the code, and `~`-relative."""
    roots = load_experiment_config(APP).extras["webapp"]["extra_results_roots"]
    assert roots and all(str(r).startswith("~/") for r in roots)


def test_its_step_cap_is_rq5s_re_runs() -> None:
    """60, as D132 re-ran Llama and Qwen; the RQ2 arm keeps the default."""
    assert load_experiment_config(APP).agent.params["max_steps"] == 60  # type: ignore[union-attr]
    assert "max_steps" not in load_experiment_config(ARM).agent.params  # type: ignore[union-attr]


def test_its_fifth_difference_is_the_steps_language() -> None:
    """Live, the steps are asked in English (`language.py`); the RQ2 arm wrote Italian."""
    assert load_experiment_config(APP).extras["webapp"]["steps_language"] == "en"
    assert "webapp" not in load_experiment_config(ARM).extras
