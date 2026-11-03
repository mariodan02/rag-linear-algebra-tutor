"""RQ2's runner: its refusals, its checkpoint name, and the cost curve it reads (D117).

What is pinned is what a person running it on the cluster relies on without
reading the code: that a run cannot start on unfixed caps or on caps typed at
the command line, that a probe cannot pass for a run, that the control's config
is refused here, that a resumed run cannot pick up a probe's items, and that the
correctness at cap *c* is read from attempt ``min(c, last)`` of each item.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from linalg_rag.agent.loop import Attempt, LoopRun, StopReason
from linalg_rag.config import load_experiment_config
from linalg_rag.evaluation.aggregation import CorrectnessRecord
from linalg_rag.evaluation.gal_evalset import load_gal_items
from linalg_rag.types import (
    ClaimKind,
    ClaimSyntax,
    ComponentProvenance,
    FormalClaim,
    Instrument,
    Solution,
    SolutionStep,
    VerifiabilityStratum,
    VerificationOutcome,
    VerificationResult,
)

REPO = Path(__file__).resolve().parent.parent
AGENTIC = REPO / "experiments/rq2_agentic/config.yaml"
CONTROL = REPO / "experiments/rq2_agentic/control.yaml"
PROVENANCE = ComponentProvenance(component="t", implementation="tests", config_hash="h")


def _runner() -> ModuleType:
    path = REPO / "scripts" / "rq2_agentic.py"
    spec = importlib.util.spec_from_file_location("rq2_agentic", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner = _runner()


def _args(**given: Any) -> Namespace:
    values = {"probe": False, "limit": None, "max_regenerations": None, "max_searches": None}
    return Namespace(**(values | given))


def _config_with_caps(regenerations: Any, searches: Any) -> Any:
    config = load_experiment_config(AGENTIC)
    extras = json.loads(json.dumps(dict(config.extras)))
    extras["agent_loop"]["max_regenerations"] = regenerations
    extras["agent_loop"]["max_calls_per_tool"] = searches
    return config.model_copy(update={"extras": extras})


class TestTheRefusals:
    """All of them happen before the index is built, which loads the embedder."""

    def test_the_agentic_config_is_accepted_and_the_control_is_not(self) -> None:
        assert runner.refuse_config(load_experiment_config(AGENTIC)) is None
        refusal = runner.refuse_config(load_experiment_config(CONTROL))
        assert refusal is not None and "rq1_downstream" in refusal

    def test_a_run_refuses_caps_the_probe_has_not_fixed(self) -> None:
        """The shipped config carries its caps since D117 point C closed, so the
        refusal is driven over a config that still reads the placeholder."""
        config = _config_with_caps("TODO_AFTER_PROBE", "TODO_AFTER_PROBE")
        refusal = runner.resolve_caps(config, _args())
        assert isinstance(refusal, str) and "TODO_AFTER_PROBE" in refusal

    def test_a_run_takes_the_caps_the_config_carries(self) -> None:
        assert runner.resolve_caps(load_experiment_config(AGENTIC), _args()) == (3, 3)

    def test_a_run_refuses_caps_typed_at_the_command_line(self) -> None:
        config = _config_with_caps(2, {"search_corpus": 3})
        refusal = runner.resolve_caps(config, _args(max_regenerations=5, max_searches=5))
        assert isinstance(refusal, str) and "config only" in refusal

    def test_a_run_reads_its_caps_from_the_config(self) -> None:
        config = _config_with_caps(2, {"search_corpus": 3})
        assert runner.resolve_caps(config, _args()) == (2, 3)

    @pytest.mark.parametrize(
        ("given", "fragment"),
        [
            ({"max_regenerations": 2, "max_searches": 2}, "--limit"),
            ({"limit": 5, "max_regenerations": 2}, "both"),
            ({"limit": 5, "max_regenerations": -1, "max_searches": 2}, "non-negative"),
        ],
    )
    def test_a_probe_needs_its_limit_and_both_caps(
        self, given: dict[str, Any], fragment: str
    ) -> None:
        refusal = runner.resolve_caps(load_experiment_config(AGENTIC), _args(probe=True, **given))
        assert isinstance(refusal, str) and fragment in refusal

    def test_a_probe_takes_its_caps_from_the_command_line(self) -> None:
        args = _args(probe=True, limit=5, max_regenerations=3, max_searches=2)
        assert runner.resolve_caps(load_experiment_config(AGENTIC), args) == (3, 2)


def test_the_checkpoint_name_keeps_probes_and_caps_apart() -> None:
    def name(**kw: Any) -> str:
        path = runner.checkpoint_path(Path("results"), "arm", "a" * 64, **kw)
        return str(path.name)

    run = name(max_regenerations=2, max_searches=3, probe=False)
    assert run != name(max_regenerations=2, max_searches=3, probe=True)
    assert run != name(max_regenerations=3, max_searches=3, probe=False)
    assert run != name(max_regenerations=2, max_searches=4, probe=False)


# ---------------------------------------------------------------------------
# The cost curve: attempt min(c, last)
# ---------------------------------------------------------------------------


def _record(item_id: str, correct: bool | None) -> CorrectnessRecord:
    return CorrectnessRecord(
        item_id=item_id,
        stratum=VerifiabilityStratum.FULLY,
        instrument=Instrument.LLM_JUDGE,
        correct=correct,
        derivation=None,
    )


def _scored(item_id: str, outcomes: list[bool | None]) -> Any:
    """An item whose attempts' judge rows read `outcomes`, one per attempt."""
    return runner.ScoredItem(
        item_id=item_id,
        attempts=tuple(
            runner.AttemptRow(item_id=item_id, stratum="fully_verifiable", attempt=i, is_last=False)
            for i in range(len(outcomes))
        ),
        results=(),
        records=tuple((_record(item_id, o),) for o in outcomes),
        claims=tuple(() for _ in outcomes),
        steps=tuple(() for _ in outcomes),
    )


#: Three items that stopped after three, one and two attempts.
CURVE_ITEMS = (
    _scored("three-attempts", [False, False, True]),
    _scored("one-attempt", [True]),
    _scored("two-attempts", [False, True]),
)


class TestTheCurve:
    @pytest.mark.parametrize(
        ("cap", "expected"),
        [
            (0, [False, True, False]),
            (1, [False, True, True]),
            (2, [True, True, True]),
            (7, [True, True, True]),  # a cap past every item's end changes nothing
        ],
    )
    def test_each_item_contributes_the_attempt_it_had_reached(
        self, cap: int, expected: list[bool]
    ) -> None:
        assert [r.correct for r in runner.records_at_cap(CURVE_ITEMS, cap)] == expected

    def test_one_table_per_cap(self) -> None:
        table = runner.correctness_by_cap(CURVE_ITEMS, 2)
        assert sorted(table) == ["0", "1", "2"]
        assert all(rows is not None for rows in table.values())


# ---------------------------------------------------------------------------
# Scoring a run, attempt by attempt, on the loop's own verdicts
# ---------------------------------------------------------------------------


class _JudgeUnavailable:
    """The harness records an unreachable judge as no judgement --- enough here."""

    def validate(self, *args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("judge down")


def _attempt(index: int, outcome: VerificationOutcome) -> Attempt:
    claim = FormalClaim(
        claim_id=f"c{index}", kind=ClaimKind.RANK, expression="{}", syntax=ClaimSyntax.CLAIM_JSON
    )
    step = SolutionStep(step_index=0, statement="rango", claims=(claim,), is_final=True)
    solution = Solution(
        solution_id=f"loop-x-a{index}",
        item_id="x",
        steps=(step,),
        latency_ms=float(index + 1),
        prompt_tokens=10 * (index + 1),
        completion_tokens=index + 1,
        provenance=PROVENANCE,
    )
    verdict = VerificationResult(claim_id=claim.claim_id, outcome=outcome, provenance=PROVENANCE)
    return Attempt(index=index, solution=solution, verdicts={0: (verdict,)}, pass_latency_ms=1.0)


def test_every_attempt_is_scored_on_the_verdicts_the_loop_acted_on() -> None:
    item = load_gal_items(REPO / "eval_sets/gal/items.yaml")[0]
    run = LoopRun(
        item_id=item.item_id,
        attempts=(
            _attempt(0, VerificationOutcome.REFUTED),
            _attempt(1, VerificationOutcome.VERIFIED),
        ),
        stop_reason=StopReason.NOTHING_TRIGGERS,
    )
    scored = runner.score_run(item, run, "P", "SympyVerifier", _JudgeUnavailable())
    assert [r.cas_refuted for r in scored.results] == [1, 0]
    assert [r.cas_verified for r in scored.results] == [0, 1]
    assert [a.stop_reason for a in scored.attempts] == ["", "nothing_triggers"]
    assert [a.prompt_tokens for a in scored.attempts] == [10, 20]
    # And it survives the checkpoint unchanged, so a resumed run reports the same.
    again = runner.ScoredItem.model_validate(json.loads(scored.model_dump_json()))
    assert again == scored


def test_the_preflight_check_refuses_or_passes_without_loading_anything() -> None:
    """The job calls `--check` before vLLM loads the model (half an hour of GPU)."""
    config = ["--config", str(AGENTIC)]
    assert runner.main([*config, "--check"]) == 0  # the caps are fixed (D117 C)
    probe = ["--probe", "--limit", "3", "--max-regenerations", "2", "--max-searches", "2"]
    assert runner.main([*config, *probe, "--check"]) == 0
    assert runner.main([*config, "--probe", "--check"]) == 2  # a probe needs --limit


# ---------------------------------------------------------------------------
# The third arm: the steps the agent did not choose are measured anyway (D120)
# ---------------------------------------------------------------------------


class _Formaliser:
    """Formalises a step into the claim its text names; counts what it was asked."""

    def __init__(self) -> None:
        self.asked: list[list[int]] = []

    def formalise_steps(self, solution: Solution, indices: Any, **_: Any) -> Solution:
        self.asked.append(sorted(indices))
        steps = tuple(
            s.model_copy(
                update={
                    "claims": (
                        FormalClaim(
                            claim_id=f"m{s.step_index}",
                            kind=ClaimKind.RANK,
                            expression=s.statement,
                            syntax=ClaimSyntax.CLAIM_JSON,
                        ),
                    )
                }
            )
            if s.step_index in indices
            else s
            for s in solution.steps
        )
        return solution.model_copy(
            update={"steps": steps, "prompt_tokens": 7, "completion_tokens": 1}
        )


class _ByText:
    """Refutes a claim whose text says `falso`, verifies the rest."""

    def verify_step(self, step: SolutionStep) -> tuple[VerificationResult, ...]:
        return tuple(
            VerificationResult(
                claim_id=c.claim_id,
                outcome=(
                    VerificationOutcome.REFUTED
                    if "falso" in c.expression
                    else VerificationOutcome.VERIFIED
                ),
                provenance=PROVENANCE,
            )
            for c in step.claims
        )


def _unexamined_attempt(index: int, texts: list[str], unexamined: tuple[int, ...]) -> Attempt:
    steps = tuple(
        SolutionStep(step_index=i, statement=t, is_final=i == len(texts) - 1)
        for i, t in enumerate(texts)
    )
    solution = Solution(solution_id=f"a{index}", item_id="x", steps=steps, provenance=PROVENANCE)
    return Attempt(
        index=index,
        solution=solution,
        verdicts={},
        pass_latency_ms=1.0,
        unexamined_steps=unexamined,
    )


class TestTheMeasurer:
    def test_unexamined_steps_are_formalised_and_checked_for_the_score(self) -> None:
        measurer = runner.Measurer(_Formaliser(), _ByText())
        solution, verdicts, measured, spent = measurer.complete(
            _unexamined_attempt(0, ["passo vero", "passo falso"], (0, 1))
        )
        assert measured == (0, 1)
        assert [v.outcome for v in verdicts[1]] == [VerificationOutcome.REFUTED]
        assert all(s.claims for s in solution.steps)
        assert spent == (7, 1)  # the measurement's cost, reported apart

    def test_a_step_unchanged_across_attempts_is_measured_once(self) -> None:
        formaliser = _Formaliser()
        measurer = runner.Measurer(formaliser, _ByText())
        measurer.complete(_unexamined_attempt(0, ["passo vero", "passo falso"], (0, 1)))
        _, _, _, spent = measurer.complete(
            _unexamined_attempt(1, ["passo vero", "passo corretto"], (0, 1))
        )
        assert formaliser.asked == [[0, 1], [1]]  # step 0 came from the cache
        assert spent == (7, 1)

    def test_where_the_loop_checks_every_step_nothing_is_measured(self) -> None:
        formaliser = _Formaliser()
        _, _, measured, _ = runner.Measurer(formaliser, _ByText()).complete(
            _unexamined_attempt(0, ["passo vero"], ())
        )
        assert measured == ()
        assert formaliser.asked == []

    def test_the_rows_say_what_was_measured_and_what_the_agent_missed(self) -> None:
        item = load_gal_items(REPO / "eval_sets/gal/items.yaml")[0]
        run = LoopRun(
            item_id=item.item_id,
            attempts=(_unexamined_attempt(0, ["passo vero", "passo falso"], (1,)),),
            stop_reason=StopReason.NOTHING_TRIGGERS,
        )
        scored = runner.score_run(
            item,
            run,
            "P",
            "SympyVerifier",
            _JudgeUnavailable(),
            runner.Measurer(_Formaliser(), _ByText()),
        )
        (row,) = scored.attempts
        assert (row.measured_steps, row.measured_refuted) == ("1", 1)
        assert row.measurement_prompt_tokens == 7
        assert scored.measured == ((1,),)
        assert scored.results[0].cas_refuted == 1  # the score sees the missed error


def test_the_third_arm_passes_the_preflight_and_the_control_script_refuses_it() -> None:
    third = REPO / "experiments/rq2_agentic/agent_verifies.yaml"
    probe = ["--probe", "--limit", "3", "--max-regenerations", "2", "--max-searches", "2"]
    assert runner.main(["--config", str(third), *probe, "--check"]) == 0
    downstream = runner._load_script("rq1_downstream")
    refusal = downstream.refuse_config(load_experiment_config(third), third)
    assert refusal is not None and "agent_loop" in refusal


class TestTheTurnsHaveTheirOwnCap:
    """D122: the search and verify turns do not inherit the generator's output cap."""

    def test_the_cap_is_the_rules_and_the_rest_is_the_generators(self) -> None:
        from linalg_rag.agent.loop import LoopRules

        config = load_experiment_config(AGENTIC)
        assert config.agent is not None
        agent = dict(config.agent.params)
        rules = LoopRules.from_extras(config.extras, search_tool="search_corpus")
        params = runner.turn_params(agent, rules)
        assert agent["max_output_tokens"] == 16384
        assert params.max_output_tokens == 512
        assert params.temperature == agent["temperature"]
        assert params.extra == {"response_format": {"type": "json_object"}}
