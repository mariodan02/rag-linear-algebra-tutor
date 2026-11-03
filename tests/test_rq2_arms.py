"""RQ2's two arms, and what keeps them one design (D114, D117).

The agentic arm and its control must differ in the loop and in nothing else, or
the difference between their figures is a difference between two systems. The
control is in turn a copy of RQ5's Nemotron arm with retrieval, run at the
agentic arm's commit, so it has to stay a copy: an edit to the RQ5 file that did
not reach this one would move the control's generator, prompt or judge under a
name that says it did not move.

Written after `tests/test_rq5_arms.py` and in its shape, because the question is
the same one: a block edited in one file and not in its sibling, which no run
would notice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from linalg_rag.config import ExperimentConfig, load_experiment_config

REPO = Path(__file__).resolve().parent.parent
ARM = REPO / "experiments/rq2_agentic"
RQ5_NEMOTRON_RETRIEVAL = REPO / "experiments/rq5_open_vs_commercial/nemotron_retrieval.yaml"

#: What two files may legitimately differ in wherever they are compared: the
#: fields that name a run rather than configure one.
IDENTITY = {"experiment_id", "description", "source_path"}


def _dump(config: ExperimentConfig, exclude: set[str] = frozenset()) -> dict[str, Any]:  # type: ignore[assignment]
    return config.model_dump(mode="json", exclude=set(exclude) | IDENTITY)


def _agentic() -> ExperimentConfig:
    return load_experiment_config(ARM / "config.yaml")


def _control() -> ExperimentConfig:
    return load_experiment_config(ARM / "control.yaml")


def _third() -> ExperimentConfig:
    return load_experiment_config(ARM / "agent_verifies.yaml")


class TestTheControlIsACopyOfRq5sArm:
    def test_it_differs_only_in_its_identity_and_its_question(self) -> None:
        control, rq5 = _control(), load_experiment_config(RQ5_NEMOTRON_RETRIEVAL)
        assert _dump(control, {"research_question"}) == _dump(rq5, {"research_question"})

    def test_it_is_an_rq2_config(self) -> None:
        """Its own `experiment_id`, hence its own config hash and checkpoint: a
        re-run must not resume RQ5's, which is at another commit (D113, D117)."""
        control = _control()
        assert control.research_question == "rq2"
        assert control.experiment_id != load_experiment_config(RQ5_NEMOTRON_RETRIEVAL).experiment_id
        assert control.config_hash() != load_experiment_config(RQ5_NEMOTRON_RETRIEVAL).config_hash()


class TestTheTwoArmsDifferInTheLoopAlone:
    def test_every_component_is_the_same(self) -> None:
        assert _dump(_agentic(), {"extras"}) == _dump(_control(), {"extras"})

    def test_the_loop_is_the_agentic_arm_s_alone(self) -> None:
        assert "agent_loop" in _agentic().extras
        assert "agent_loop" not in _control().extras

    def test_the_index_is_the_same_cell(self) -> None:
        """The agentic arm names no reformulation file --- the agent writes its own
        query (D114) --- and must match the control everywhere else, or the two
        arms search different indexes."""
        tool = dict(_agentic().extras["retrieval_tool"])
        cell = {
            k: v for k, v in _control().extras["retrieval_cell"].items() if k != "reformulations"
        }
        assert tool == cell
        assert "reformulations" not in tool

    def test_the_items_are_the_same(self) -> None:
        assert _agentic().extras["gal_items"] == _control().extras["gal_items"]


class TestTheLoopRulesAreDeclared:
    """D114's four rules and D117's fifth, as values rather than as prose."""

    @pytest.mark.parametrize(
        "key", ["retrieval_policy", "regenerate_on", "diagnosis", "termination", "verification"]
    )
    def test_each_rule_is_present(self, key: str) -> None:
        assert key in _agentic().extras["agent_loop"]

    def test_the_refutation_detail_is_withheld(self) -> None:
        """Passing it would have the CAS supply the answer the loop then copies."""
        assert _agentic().extras["agent_loop"]["diagnosis"]["refutation_detail"] == "withheld"

    def test_retrieval_is_a_json_action_capped_like_the_control(self) -> None:
        """Native tool calls would put a per-family parser inside RQ5's fixed
        architecture, and a per-call cap would let the agent read several times
        the control's text (D118)."""
        policy = _agentic().extras["agent_loop"]["retrieval_policy"]
        assert policy["protocol"] == "json_action"
        assert policy["context_characters_scope"] == "per_pass_total"
        assert (
            _agentic().extras["retrieval_tool"]["context_characters"]
            == _control().extras["retrieval_cell"]["context_characters"]
        )

    def test_a_pass_is_the_unit_the_cap_counts(self) -> None:
        rule = _agentic().extras["agent_loop"]["regenerate_on"]
        assert rule["regenerate_from"] == "earliest_refuted_step"
        assert rule["reformalisations_per_step"] == 1
        assert rule["attempt_unit"] == "pass"

    def test_the_budget_is_fixed_and_the_same_in_both_agentic_arms(self) -> None:
        """Fixed from the probes on cost alone (D117 point C). The two arms must
        carry the same caps, or they would differ in more than who verifies."""
        loop = _agentic().extras["agent_loop"]
        assert loop["max_regenerations"] == 3
        assert loop["max_calls_per_tool"] == {"search_corpus": 3}
        assert _third().extras["agent_loop"]["max_regenerations"] == 3


class TestTheThirdArmDiffersInWhoChoosesAlone:
    """D120: the arm in which the agent chooses what the CAS checks is the agentic
    arm with one value changed, so the difference between them is that choice."""

    def test_every_component_is_the_same(self) -> None:
        assert _dump(_third(), {"extras"}) == _dump(_agentic(), {"extras"})

    def test_the_loop_differs_in_the_verification_value_alone(self) -> None:
        agentic = json_plain(_agentic().extras)
        third = json_plain(_third().extras)
        assert agentic["agent_loop"]["verification"] == "every_pass_by_loop"
        assert third["agent_loop"]["verification"] == "agent_chosen"
        third["agent_loop"]["verification"] = "every_pass_by_loop"
        assert third == agentic

    def test_it_is_its_own_run(self) -> None:
        assert _third().experiment_id not in (_agentic().experiment_id, _control().experiment_id)
        assert _third().config_hash() != _agentic().config_hash()


def json_plain(value: Any) -> Any:
    import json

    return json.loads(json.dumps(value))
