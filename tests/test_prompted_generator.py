"""The two-phase generator, driven against a scripted backend.

What is worth pinning is the second phase. Phase A either produces steps or
raises; phase B decides whether a step reaches the CAS at all, and **no failure
there may become a claim**. A repaired claim would produce a VERIFIED that
nothing backs, which is the failure this thesis exists to prevent.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from linalg_rag.generation.prompted import (
    CANDIDATE_BLOCKS,
    DEFAULT_FORMALISE_PROMPT,
    DEFAULT_SOLVE_PROMPT,
    FORMALISABLE_KINDS,
    DraftPromptError,
    GenerationError,
    PromptedSolutionGenerator,
    load_prompt,
)
from linalg_rag.protocols import (
    ChatMessage,
    GenerationParams,
    LLMResponse,
    SolutionGenerator,
    TokenUsage,
    ToolSpec,
)
from linalg_rag.types import ClaimKind, ClaimSyntax, ComponentProvenance

REPO = Path(__file__).resolve().parent.parent


class _ScriptedBackend:
    """Answers phase A once, then phase B once per step, from a script."""

    def __init__(self, replies: Sequence[str], finish_reason: str | None = "stop") -> None:
        self.replies = list(replies)
        self.finish_reason = finish_reason
        self.calls = 0
        self.sent: list[tuple[ChatMessage, ...]] = []
        self.model_id = "scripted-generator-model"
        self.model_version: str | None = "build-1"
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False

    def generate(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        *,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        self.sent.append(tuple(messages))
        # The last reply repeats, so a script need not enumerate every step.
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return LLMResponse(
            text=reply,
            finish_reason=self.finish_reason,
            provenance=ComponentProvenance(
                component="llm_backend",
                implementation="tests",
                config_hash="0" * 64,
                model_id=self.model_id,
                model_version=self.model_version,
            ),
        )


def _solution_reply(*statements: str) -> str:
    return json.dumps({"steps": [{"statement": s} for s in statements]})


DETERMINANT_CLAIM = {
    "kind": "determinant_value",
    "field": "QQ",
    "symbols": [],
    "matrix": [["1", "2"], ["3", "4"]],
    "scalar": "-2",
}


def _formalised(claim: dict[str, Any] | None = None) -> str:
    return json.dumps({"formalisable": True, "claim": claim or DETERMINANT_CLAIM})


RANK_CLAIM = {
    "kind": "rank",
    "field": "QQ",
    "symbols": [],
    "matrix": [["1", "2"], ["3", "4"]],
    "integer": 2,
}

DECLINED = json.dumps({"formalisable": False, "reason": "nessuna quantita' calcolabile"})


def _generator(replies: Sequence[str], **kwargs: Any) -> PromptedSolutionGenerator:
    backend = kwargs.pop("backend", None) or _ScriptedBackend(replies)
    return PromptedSolutionGenerator(
        backend=backend,
        solve_prompt_path=REPO / DEFAULT_SOLVE_PROMPT,
        formalise_prompt_path=REPO / DEFAULT_FORMALISE_PROMPT,
        allow_draft_prompts=True,
        **kwargs,
    )


class TestThePrompts:
    def test_both_shipped_prompts_load(self) -> None:
        for path in (DEFAULT_SOLVE_PROMPT, DEFAULT_FORMALISE_PROMPT):
            assert load_prompt(REPO / path, allow_draft=True).system

    def test_a_draft_prompt_is_refused_without_the_opt_in(self) -> None:
        """A prompt is part of the architecture RQ5 holds fixed (D48)."""
        with pytest.raises(DraftPromptError, match="provenance"):
            load_prompt(REPO / DEFAULT_SOLVE_PROMPT)

    def test_the_config_hash_follows_the_content_not_the_path(self, tmp_path: Path) -> None:
        copy = tmp_path / "same.yaml"
        copy.write_bytes((REPO / DEFAULT_SOLVE_PROMPT).read_bytes())
        here = _generator([_solution_reply("a")])
        there = PromptedSolutionGenerator(
            backend=_ScriptedBackend([_solution_reply("a")]),
            solve_prompt_path=copy,
            formalise_prompt_path=REPO / DEFAULT_FORMALISE_PROMPT,
            allow_draft_prompts=True,
        )
        assert here._params["solve_prompt_sha256"] == there._params["solve_prompt_sha256"]

    def test_the_prompt_versions_reach_the_solution(self) -> None:
        generator = _generator([_solution_reply("a"), DECLINED])
        parameters = generator.solve("p", item_id="i").provenance.parameters
        assert parameters["solve_prompt_version"] == 1
        assert parameters["formalise_prompt_version"] == 19


class TestPhaseA:
    def test_it_is_a_solution_generator(self) -> None:
        assert isinstance(_generator([_solution_reply("a"), DECLINED]), SolutionGenerator)

    def test_steps_come_out_in_order_with_the_last_marked_final(self) -> None:
        generator = _generator([_solution_reply("uno", "due", "tre"), DECLINED])
        solution = generator.solve("problema", item_id="i1")
        assert [s.statement for s in solution.steps] == ["uno", "due", "tre"]
        assert [s.step_index for s in solution.steps] == [0, 1, 2]
        assert [s.is_final for s in solution.steps] == [False, False, True]

    def test_the_problem_reaches_the_model(self) -> None:
        backend = _ScriptedBackend([_solution_reply("a"), DECLINED])
        _generator([], backend=backend).solve("Sia A la matrice...", item_id="i")
        assert "Sia A la matrice..." in backend.sent[0][1].content

    @pytest.mark.parametrize(
        "reply",
        [
            "non json",
            "[1, 2]",
            json.dumps({"steps": []}),
            json.dumps({"steps": "non una lista"}),
            json.dumps({"steps": [{"statement": ""}]}),
            json.dumps({"steps": [{"nessuno_statement": "x"}]}),
            json.dumps({"steps": ["non un oggetto"]}),
            json.dumps({"steps": [{"statement": "x"}] * 21}),
        ],
        ids=[
            "not-json",
            "not-an-object",
            "no-steps",
            "steps-not-a-list",
            "empty-statement",
            "no-statement",
            "step-not-an-object",
            "too-many-steps",
        ],
    )
    def test_a_malformed_solution_raises_rather_than_becoming_a_partial_one(
        self, reply: str
    ) -> None:
        """ "The model answered nothing" must not look like "answered badly"."""
        with pytest.raises(GenerationError):
            _generator([reply]).solve("p", item_id="i")

    def test_a_truncated_solution_raises(self) -> None:
        """A cut-off solution is not a short one; scoring it measures the budget."""
        backend = _ScriptedBackend([_solution_reply("a")], finish_reason="length")
        with pytest.raises(GenerationError, match="cut off"):
            _generator([], backend=backend).solve("p", item_id="i")


class TestPhaseB:
    def test_a_valid_envelope_becomes_a_claim_json_claim(self) -> None:
        generator = _generator([_solution_reply("a"), _formalised()])
        step = generator.solve("p", item_id="i1").steps[0]
        assert len(step.claims) == 1
        claim = step.claims[0]
        assert claim.kind is ClaimKind.DETERMINANT_VALUE
        assert claim.syntax is ClaimSyntax.CLAIM_JSON
        assert json.loads(claim.expression)["scalar"] == "-2"

    def test_the_claim_is_re_serialised_from_the_validated_envelope(self) -> None:
        """What the CAS reads is then exactly what was checked here."""
        noisy = dict(DETERMINANT_CLAIM)
        generator = _generator([_solution_reply("a"), _formalised(noisy)])
        expression = generator.solve("p", item_id="i").steps[0].claims[0].expression
        payload = json.loads(expression)
        # Absent operands are dropped rather than carried as nulls.
        assert "second_matrix" not in payload
        assert payload["kind"] == "determinant_value"

    def test_a_declined_step_carries_no_claim_and_is_not_a_failure(self) -> None:
        """Most steps assert no computable quantity; that is the judge's half."""
        generator = _generator([_solution_reply("a"), DECLINED])
        solution = generator.solve("p", item_id="i")
        assert solution.steps[0].claims == ()
        emission = solution.provenance.parameters["emission"]
        assert emission["declined"] == 1
        assert emission["malformed"] == 0

    @pytest.mark.parametrize(
        "reply",
        [
            "non json",
            "[1]",
            json.dumps({"formalisable": "si"}),
            json.dumps({"formalisable": True}),
            json.dumps({"formalisable": True, "claim": "non un oggetto"}),
            json.dumps({"formalisable": True, "claim": {"kind": "inventato", "field": "QQ"}}),
            # rank requires an integer alongside the matrix
            json.dumps(
                {
                    "formalisable": True,
                    "claim": {"kind": "rank", "field": "QQ", "matrix": [["1"]]},
                }
            ),
            # an operand the kind does not take
            json.dumps(
                {
                    "formalisable": True,
                    "claim": {
                        "kind": "determinant_value",
                        "field": "QQ",
                        "matrix": [["1"]],
                        "scalar": "1",
                        "integer": 3,
                    },
                }
            ),
        ],
        ids=[
            "not-json",
            "not-an-object",
            "formalisable-not-boolean",
            "no-claim-object",
            "claim-not-an-object",
            "unknown-kind",
            "missing-required-operand",
            "surplus-operand",
        ],
    )
    def test_no_malformed_emission_ever_becomes_a_claim(self, reply: str) -> None:
        """The whole point of phase B's error handling."""
        generator = _generator([_solution_reply("a"), reply])
        solution = generator.solve("p", item_id="i")
        assert solution.steps[0].claims == ()
        emission = solution.provenance.parameters["emission"]
        assert emission["malformed"] == 1
        assert emission["formalised"] == 0
        assert emission["reasons"], "a malformed emission must say what was wrong"

    def test_a_kind_outside_the_subset_is_dropped_and_counted_apart(self) -> None:
        """Counted apart from malformed: the envelope was well formed.

        It named something the prompt never explained, so the model was guessing
        at a shape nobody described to it.
        """
        # `OTHER` is the only kind left outside, and it is outside permanently:
        # it has no dispatch, so emitting it could only abstain.
        outside = {"kind": "other", "field": "QQ", "scalar": "1"}
        generator = _generator([_solution_reply("a"), _formalised(outside)])
        solution = generator.solve("p", item_id="i")
        assert solution.steps[0].claims == ()
        emission = solution.provenance.parameters["emission"]
        assert emission["out_of_subset"] == 1
        assert emission["malformed"] == 0

    def test_the_declared_subset_is_pinned_exactly(self) -> None:
        """Widening it is a decision (D48): each kind added is a new way to fail.

        Thirty-three of the thirty-four, admitted over five rounds on 2026-09-04
        and never on the argument that the GAL set needs them: the geometric
        eight on their rates, `PARAMETER_VALUES` on the corrected criterion ---
        what disqualifies a kind is failing by emitting the *wrong kind*, which
        refutes a true step, not failing by declining, which abstains.
        """
        assert {
            ClaimKind.DETERMINANT_VALUE,
            ClaimKind.TRACE_VALUE,
            ClaimKind.RANK,
            ClaimKind.NULLITY,
            ClaimKind.DIMENSION,
            ClaimKind.EIGENVALUES,
            ClaimKind.MATRIX_INVERSE,
            ClaimKind.MATRIX_EQUALITY,
            ClaimKind.EQUALITY,
            ClaimKind.PLANE_EQUATION,
            ClaimKind.RELATIVE_POSITION,
            ClaimKind.CONIC_CLASSIFICATION,
            ClaimKind.LINE_EQUATION,
            ClaimKind.POINT_INCIDENCE,
            ClaimKind.INTERSECTION,
            ClaimKind.DISTANCE_VALUE,
            ClaimKind.CONIC_CANONICAL_FORM,
            ClaimKind.PARAMETER_VALUES,
            ClaimKind.BASIS,
            ClaimKind.SPANS,
            ClaimKind.LINEAR_INDEPENDENCE,
            ClaimKind.SUBSPACE_EQUALITY,
            ClaimKind.INVERTIBILITY,
            ClaimKind.DIAGONALISABILITY,
            ClaimKind.EIGENVECTORS,
            ClaimKind.CHARACTERISTIC_POLYNOMIAL,
            ClaimKind.SOLUTION_SET,
            ClaimKind.NORM_VALUE,
            ClaimKind.INNER_PRODUCT_VALUE,
            ClaimKind.ANGLE_VALUE,
            ClaimKind.ORTHOGONAL_SET,
            ClaimKind.MEMBERSHIP,
            ClaimKind.LINEAR_MAP_MATRIX,
            ClaimKind.ROW_EQUIVALENCE,
            ClaimKind.EQUATION_EQUIVALENCE,
        } == FORMALISABLE_KINDS

    def test_every_admitted_kind_is_documented_by_the_base_prompt(self) -> None:
        """A scored run turns on no block, so a kind documented only in one
        would be emittable while nobody had described its shape --- the state
        `FORMALISABLE_KINDS` exists to prevent."""
        base = load_prompt(REPO / DEFAULT_FORMALISE_PROMPT, allow_draft=True).as_system_message()
        for kind in FORMALISABLE_KINDS:
            assert kind.value in base, kind.value

    def test_every_declared_kind_is_one_the_verifier_supports(self) -> None:
        """A kind the CAS cannot dispatch would be emitted only to abstain."""
        from linalg_rag.verification.schema import REQUIRED_OPERANDS

        assert set(REQUIRED_OPERANDS) >= FORMALISABLE_KINDS

    def test_a_candidate_block_is_not_a_widening(self) -> None:
        """The two sets answer different questions and must not overlap.

        A kind in both would be measured as a candidate while already being
        emittable, so the probe would report evidence for a decision that had
        silently been taken (D48).
        """
        for block, kinds in CANDIDATE_BLOCKS.items():
            assert kinds, block
            assert not kinds & FORMALISABLE_KINDS, block
        blocks = list(CANDIDATE_BLOCKS.values())
        for index, kinds in enumerate(blocks):
            for other in blocks[index + 1 :]:
                assert not kinds & other

    def test_every_candidate_kind_is_one_the_verifier_supports(self) -> None:
        """Measuring emission for a kind the CAS cannot decide would produce a
        figure nobody could act on: it would abstain even when emitted well."""
        from linalg_rag.verification.schema import REQUIRED_OPERANDS

        for kinds in CANDIDATE_BLOCKS.values():
            assert set(REQUIRED_OPERANDS) >= kinds

    def test_the_prompt_documents_every_block_and_no_other(self) -> None:
        """A block the prompt does not describe would ask the model for a shape
        nobody explained --- which is what `FORMALISABLE_KINDS` exists to prevent."""
        prompt = load_prompt(REPO / DEFAULT_FORMALISE_PROMPT, allow_draft=True)
        assert set(prompt.candidate_kinds or {}) == set(CANDIDATE_BLOCKS)

    def test_a_block_reaches_the_system_message_only_when_asked(self) -> None:
        """Checked on the section's own text, not on the block's name: `parametric`
        also occurs inside the Italian word the base section uses for a
        parametric description, so the name was a proxy that could pass while
        the section leaked."""
        prompt = load_prompt(REPO / DEFAULT_FORMALISE_PROMPT, allow_draft=True)
        plain = prompt.as_system_message()
        for block, section in (prompt.candidate_kinds or {}).items():
            head = section.strip().splitlines()[0]
            assert head not in plain
            assert head in prompt.as_system_message(candidates=[block])

    def test_a_block_the_prompt_lacks_is_refused_rather_than_dropped(self) -> None:
        """Silently omitting it would send the base prompt and score the answers
        as if the kinds had been described."""
        prompt = load_prompt(REPO / DEFAULT_FORMALISE_PROMPT, allow_draft=True)
        with pytest.raises(ValueError, match="documents no candidate block"):
            prompt.as_system_message(candidates=["nessun_blocco"])

    def test_phase_b_can_be_turned_off_entirely(self) -> None:
        """A prose-only control arm: every step goes to the judge, none to the CAS."""
        backend = _ScriptedBackend([_solution_reply("a", "b")])
        generator = _generator([], backend=backend, formalise=False)
        solution = generator.solve("p", item_id="i")
        assert all(step.claims == () for step in solution.steps)
        assert backend.calls == 1  # phase A only


class TestTheCandidateSubset:
    """Candidate blocks measure a widening; they do not perform one (D48).

    **Every shipped block has been emptied by admission**, so these tests plant
    their own rather than reading `CANDIDATE_BLOCKS`. That is deliberate: the
    mechanism is how the next widening gets measured, and one that no test
    exercises is one nobody notices breaking --- the same reason
    `test_package_claims.py` keeps falsifying its guard against planted
    positives once its live cases were gone.
    """

    BLOCK = "planted"
    KIND = ClaimKind.OTHER

    @pytest.fixture(autouse=True)
    def _plant_a_block(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        import linalg_rag.generation.prompted as module

        monkeypatch.setattr(module, "CANDIDATE_BLOCKS", {self.BLOCK: frozenset({self.KIND})})
        shipped = yaml.safe_load((REPO / DEFAULT_FORMALISE_PROMPT).read_text(encoding="utf-8"))
        shipped["candidate_kinds"] = {self.BLOCK: "Puoi usare anche other.\n"}
        self.prompt_path = tmp_path / "formalise_planted.yaml"
        self.prompt_path.write_text(yaml.safe_dump(shipped, allow_unicode=True), encoding="utf-8")

    def _planted(self, replies: Sequence[str], **kwargs: Any) -> PromptedSolutionGenerator:
        return PromptedSolutionGenerator(
            backend=_ScriptedBackend(replies),
            solve_prompt_path=REPO / DEFAULT_SOLVE_PROMPT,
            formalise_prompt_path=self.prompt_path,
            allow_draft_prompts=True,
            **kwargs,
        )

    def _envelope(self) -> str:
        return json.dumps(
            {
                "formalisable": True,
                "claim": {"kind": self.KIND.value, "field": "QQ", "scalar": "1"},
            }
        )

    def test_a_candidate_kind_is_out_of_subset_by_default(self) -> None:
        generator = self._planted([_solution_reply("a"), self._envelope()])
        solution = generator.solve("p", item_id="i")
        assert solution.steps[0].claims == ()
        emission = solution.provenance.parameters["emission"]
        assert emission["out_of_subset"] == 1
        assert emission["malformed"] == 0

    def test_the_same_emission_is_accepted_once_its_block_is_asked(self) -> None:
        generator = self._planted(
            [_solution_reply("a"), self._envelope()], candidate_blocks=(self.BLOCK,)
        )
        (claim,) = generator.solve("p", item_id="i").steps[0].claims
        assert claim.kind is self.KIND

    def test_the_run_records_which_subset_it_ran_under(self) -> None:
        """A provenance carrying only the union could not tell a named block
        from the admitted subset having moved."""
        plain = (
            self._planted([_solution_reply("a"), DECLINED])
            .solve("p", item_id="i")
            .provenance.parameters
        )
        assert plain["candidate_blocks"] == []
        assert plain["emittable_kinds"] == plain["formalisable_kinds"]

        widened = (
            self._planted([_solution_reply("a"), DECLINED], candidate_blocks=(self.BLOCK,))
            .solve("p", item_id="i")
            .provenance.parameters
        )
        assert widened["candidate_blocks"] == [self.BLOCK]
        assert widened["formalisable_kinds"] == plain["formalisable_kinds"]
        assert self.KIND.value in widened["emittable_kinds"]

    def test_a_misspelled_block_is_refused_at_construction(self) -> None:
        """It would widen nothing and be read as a measurement of the kinds it
        meant to name."""
        with pytest.raises(ValueError, match="no candidate block named"):
            self._planted([_solution_reply("a")], candidate_blocks=("inesistente",))


class TestWhatTheRunRecords:
    def test_the_emission_tally_rides_with_the_solution(self) -> None:
        """A result file can then say how much reasoning never reached the CAS."""
        generator = _generator([_solution_reply("a", "b", "c"), _formalised(), DECLINED, "boom"])
        emission = generator.solve("p", item_id="i").provenance.parameters["emission"]
        assert emission == {
            "formalised": 1,
            "declined": 1,
            "malformed": 1,
            "out_of_subset": 0,
            "gaps": 0,
            "unreachable": 0,
            "reasons": emission["reasons"],
        }

    def test_the_model_that_answered_is_recorded(self) -> None:
        generator = _generator([_solution_reply("a"), DECLINED])
        provenance = generator.solve("p", item_id="i").provenance
        assert provenance.model_id == "scripted-generator-model"
        assert provenance.model_version == "build-1"

    def test_json_mode_reaches_generation_params_and_the_hash(self) -> None:
        off = _generator([_solution_reply("a"), DECLINED])
        on = _generator([_solution_reply("a"), DECLINED], json_mode=True)
        assert off._generation.extra == {}
        assert on._generation.extra == {"response_format": {"type": "json_object"}}
        assert off._params["json_mode"] is not on._params["json_mode"]


class TestItIsReachableFromAConfig:
    def test_the_registry_builds_it_with_the_backend_injected(self) -> None:
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import build_component

        backend = _ScriptedBackend([_solution_reply("a"), DECLINED])
        agent = build_component(
            "agent",
            ComponentConfig(
                kind="prompted",
                params={
                    "solve_prompt_path": str(REPO / DEFAULT_SOLVE_PROMPT),
                    "formalise_prompt_path": str(REPO / DEFAULT_FORMALISE_PROMPT),
                    "allow_draft_prompts": True,
                },
            ),
            backend=backend,
        )
        assert isinstance(agent, PromptedSolutionGenerator)
        assert agent.solve("p", item_id="i").steps

    def test_it_is_refused_at_build_time_without_a_backend(self) -> None:
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import UnknownComponentError, build_component

        with pytest.raises(UnknownComponentError, match="llm_backend"):
            build_component("agent", ComponentConfig(kind="prompted", params={}))


class TestTheFinalStepOfAMultiAnswerItem:
    """One claim per sub-answer, each declaring which one it answers.

    The prize is large --- on U-MATH those items carry 117 checkable sub-answers
    against 54 for every single-answer item combined --- and so is the risk: a
    claim declaring the wrong index turns an abstention into a false REFUTED.
    Nothing here may be paired by position (D34).
    """

    def _multi(self, *claims: dict[str, Any]) -> str:
        return json.dumps({"formalisable": True, "claims": list(claims)})

    def _with_sub(self, claim: dict[str, Any], index: int) -> dict[str, Any]:
        return {**claim, "sub_answer": index}

    def test_two_declared_claims_both_reach_the_final_step(self) -> None:
        reply = self._multi(self._with_sub(DETERMINANT_CLAIM, 0), self._with_sub(RANK_CLAIM, 1))
        generator = _generator([_solution_reply("a", "b"), DECLINED, reply])
        solution = generator.solve("p", item_id="i", n_sub_answers=2)
        final = solution.steps[-1]
        assert len(final.claims) == 2
        assert [json.loads(c.expression)["sub_answer"] for c in final.claims] == [0, 1]
        assert solution.provenance.parameters["emission"]["gaps"] == 0

    def test_the_count_is_told_to_the_model(self) -> None:
        backend = _ScriptedBackend(
            [_solution_reply("a"), self._multi(self._with_sub(DETERMINANT_CLAIM, 0))]
        )
        _generator([], backend=backend).solve("p", item_id="i", n_sub_answers=3)
        assert "3 domande" in backend.sent[-1][1].content

    def test_a_single_sub_answer_still_takes_the_measured_single_path(self) -> None:
        """The single-claim contract was measured 7/7 and did not change."""
        backend = _ScriptedBackend([_solution_reply("a"), _formalised()])
        generator = _generator([], backend=backend)
        solution = generator.solve("p", item_id="i", n_sub_answers=1)
        assert len(solution.steps[-1].claims) == 1
        # The multi-answer section is not appended for a single question.
        assert "PIU' DOMANDE" not in backend.sent[-1][0].content

    def test_an_undeclared_claim_is_dropped_rather_than_paired_by_position(self) -> None:
        """Pairing by position is what D34 exists to remove."""
        reply = self._multi(DETERMINANT_CLAIM, self._with_sub(RANK_CLAIM, 1))
        generator = _generator([_solution_reply("a"), reply])
        solution = generator.solve("p", item_id="i", n_sub_answers=2)
        emitted = solution.steps[-1].claims
        assert len(emitted) == 1
        assert json.loads(emitted[0].expression)["sub_answer"] == 1
        emission = solution.provenance.parameters["emission"]
        assert emission["malformed"] == 1
        assert emission["gaps"] == 1

    def test_two_claims_for_one_sub_answer_keep_the_first_and_count_the_second(
        self,
    ) -> None:
        reply = self._multi(self._with_sub(DETERMINANT_CLAIM, 0), self._with_sub(RANK_CLAIM, 0))
        generator = _generator([_solution_reply("a"), reply])
        solution = generator.solve("p", item_id="i", n_sub_answers=2)
        assert len(solution.steps[-1].claims) == 1
        assert solution.provenance.parameters["emission"]["malformed"] == 1

    def test_an_index_the_item_does_not_have_is_dropped(self) -> None:
        reply = self._multi(self._with_sub(DETERMINANT_CLAIM, 7))
        generator = _generator([_solution_reply("a"), reply])
        solution = generator.solve("p", item_id="i", n_sub_answers=2)
        assert solution.steps[-1].claims == ()
        assert solution.provenance.parameters["emission"]["malformed"] == 1

    def test_a_sub_answer_nobody_claims_is_a_gap_not_a_malformation(self) -> None:
        """The verifier REFUTES it as a hole in the solution, which is right.

        Counting it as malformed would blame the emission for a limit of the
        claim IR: the model said it could not put that one in the form.
        """
        reply = self._multi(self._with_sub(DETERMINANT_CLAIM, 0))
        generator = _generator([_solution_reply("a"), reply])
        emission = generator.solve("p", item_id="i", n_sub_answers=3).provenance.parameters[
            "emission"
        ]
        assert emission["formalised"] == 1
        assert emission["gaps"] == 2
        assert emission["malformed"] == 0

    def test_declining_the_whole_final_step_counts_every_sub_answer_as_a_gap(self) -> None:
        generator = _generator([_solution_reply("a"), DECLINED])
        emission = generator.solve("p", item_id="i", n_sub_answers=4).provenance.parameters[
            "emission"
        ]
        assert emission["declined"] == 1 and emission["gaps"] == 4

    @pytest.mark.parametrize(
        "reply",
        [
            json.dumps({"formalisable": True, "claims": []}),
            json.dumps({"formalisable": True, "claims": "non una lista"}),
            json.dumps({"formalisable": True, "claim": DETERMINANT_CLAIM}),
            "non json",
            "[1, 2]",
        ],
        ids=[
            "empty-list",
            "not-a-list",
            "singular-key-in-multi-mode",
            "not-json",
            "not-an-object",
        ],
    )
    def test_a_malformed_multi_reply_yields_no_claims(self, reply: str) -> None:
        generator = _generator([_solution_reply("a"), reply])
        solution = generator.solve("p", item_id="i", n_sub_answers=2)
        assert solution.steps[-1].claims == ()
        assert solution.provenance.parameters["emission"]["malformed"] == 1

    @pytest.mark.parametrize(
        ("reply", "finish_reason"),
        [
            ("non json", "stop"),
            ('{"formalisable": true}', "stop"),
            ('{"claims": [', "length"),
        ],
        ids=["not-json", "no-claims-list", "truncated"],
    )
    def test_every_way_of_claiming_nothing_reports_the_same_hole(
        self, reply: str, finish_reason: str
    ) -> None:
        """`gaps` was raised only on the branch where the model declined.

        A truncated or unparseable reply then reported nought gaps while every
        sub-answer went unclaimed --- one observable outcome described two ways,
        and the smaller number was the wrong one. The tally exists to say how
        much of the item never reached the CAS.
        """
        backend = _ScriptedBackend([_solution_reply("a"), reply])
        # Phase A must answer normally; only phase B carries the finish reason.
        original = backend.generate

        def staged(messages, params, *, tools=None):  # type: ignore[no-untyped-def]
            response = original(messages, params, tools=tools)
            if backend.calls > 1:
                return response.model_copy(update={"finish_reason": finish_reason})
            return response

        backend.generate = staged  # type: ignore[method-assign]
        emission = (
            _generator([], backend=backend)
            .solve("p", item_id="i", n_sub_answers=10)
            .provenance.parameters["emission"]
        )
        assert emission["gaps"] == 10
        assert emission["formalised"] == 0

    def test_declining_reports_the_same_hole_as_failing(self) -> None:
        generator = _generator([_solution_reply("a"), DECLINED])
        emission = generator.solve("p", item_id="i", n_sub_answers=10).provenance.parameters[
            "emission"
        ]
        assert emission["gaps"] == 10 and emission["declined"] == 1

    def test_a_v1_prompt_cannot_be_asked_for_a_list(self, tmp_path: Path) -> None:
        """The section is what carries the contract; without it the ask is empty."""
        import yaml

        raw = yaml.safe_load((REPO / DEFAULT_FORMALISE_PROMPT).read_text(encoding="utf-8"))
        del raw["multi_answer"]
        path = tmp_path / "v1.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        prompt = load_prompt(path, allow_draft=True)
        with pytest.raises(ValueError, match="no `multi_answer` section"):
            prompt.as_system_message(multi_answer=True)


class TestTheVerifierAcceptsWhatTheGeneratorEmits:
    """The join the two sides have to agree on, exercised without a model."""

    def test_declared_claims_pair_with_the_references(self) -> None:
        from linalg_rag.types import VerificationOutcome
        from linalg_rag.verification.reference import adapt_ugmath
        from linalg_rag.verification.sympy_tool import SympyVerifier

        claims = json.dumps(
            {
                "formalisable": True,
                "claims": [
                    {**DETERMINANT_CLAIM, "sub_answer": 0},
                    {
                        "sub_answer": 1,
                        "kind": "rank",
                        "field": "QQ",
                        "symbols": [],
                        "matrix": [["1", "2"], ["3", "4"]],
                        "integer": 2,
                    },
                ],
            }
        )
        generator = _generator([_solution_reply("a"), claims])
        solution = generator.solve("p", item_id="i", n_sub_answers=2)

        references = adapt_ugmath(["-2", "2"], ["NV", "NV"])
        verifier = SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024)
        results = verifier.verify_answer(solution.steps[-1], references)
        # One row per sub-answer, and neither is the "undeclared" abstention.
        assert len(results) == 2
        assert all(r.outcome is VerificationOutcome.VERIFIED for r in results)


class TestABackendFailureDuringPhaseB:
    """Phase A raises on failure and phase B does not, and the asymmetry is right.

    Without steps there is no solution to score. But a step whose formalisation
    call never returned is still a step the judge can read --- and a backend
    error used to propagate out of `solve`, discarding prose that had already
    been generated *and* making the harness record it as a generation failure,
    which was false twice over.
    """

    class _FailsAfterPhaseA:
        model_id = "m"
        model_version: str | None = None
        context_window_tokens: int | None = None
        supports_tool_calls = False

        def __init__(self, n_steps: int = 2) -> None:
            self.calls = 0
            self.n_steps = n_steps

        def generate(self, messages, params, *, tools=None):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text=_solution_reply(*[f"passo {i}" for i in range(self.n_steps)]),
                    finish_reason="stop",
                    provenance=ComponentProvenance(
                        component="llm_backend", implementation="tests", config_hash="0" * 64
                    ),
                )
            raise TimeoutError("the endpoint went away")

    def test_the_prose_survives_and_the_judge_can_still_read_it(self) -> None:
        generator = _generator([], backend=self._FailsAfterPhaseA())
        solution = generator.solve("p", item_id="i")
        assert [s.statement for s in solution.steps] == ["passo 0", "passo 1"]
        assert all(step.claims == () for step in solution.steps)

    def test_it_is_counted_apart_from_a_malformed_emission(self) -> None:
        """Nobody was asked, so it says nothing about filling in the form.

        Folding it into `malformed` would put the network into a figure about
        emission reliability.
        """
        generator = _generator([], backend=self._FailsAfterPhaseA())
        emission = generator.solve("p", item_id="i").provenance.parameters["emission"]
        assert emission["unreachable"] == 2
        assert emission["malformed"] == 0
        assert any("TimeoutError" in reason for reason in emission["reasons"])

    def test_on_a_multi_answer_item_the_sub_answers_are_still_gaps(self) -> None:
        generator = _generator([], backend=self._FailsAfterPhaseA(n_steps=1))
        emission = generator.solve("p", item_id="i", n_sub_answers=4).provenance.parameters[
            "emission"
        ]
        assert emission["unreachable"] == 1 and emission["gaps"] == 4

    def test_phase_a_still_raises(self) -> None:
        """The asymmetry, asserted rather than assumed."""

        class _FailsImmediately:
            model_id = "m"
            model_version: str | None = None
            context_window_tokens: int | None = None
            supports_tool_calls = False

            def generate(self, messages, params, *, tools=None):  # type: ignore[no-untyped-def]
                raise TimeoutError("the endpoint went away")

        with pytest.raises(TimeoutError):
            _generator([], backend=_FailsImmediately()).solve("p", item_id="i")


class TestPhaseBSeesWhatTheSolutionAlreadySaid:
    """D63: a step is translated against the derivation that led to it.

    Measured before it was turned on --- "the reduced matrix A has two non-zero
    rows, so rank(A)=2" carries the rank and not the matrix, and a model shown
    that alone cannot fill in `matrix` without inventing it. 0/3 without the
    defining step, 3/3 with it.
    """

    def _sent(self, generator: PromptedSolutionGenerator, backend: _ScriptedBackend) -> str:
        generator.solve("p", item_id="i")
        # Phase A is the first call; the formalisation of step 1 is the third.
        return backend.sent[2][1].content

    def test_a_later_step_is_asked_with_the_earlier_ones(self) -> None:
        backend = _ScriptedBackend([_solution_reply("primo passo", "secondo passo"), DECLINED])
        generator = _generator([], backend=backend)
        sent = self._sent(generator, backend)
        assert "primo passo" in sent
        assert "secondo passo" in sent
        assert sent.index("primo passo") < sent.index("secondo passo")

    def test_the_earlier_steps_are_marked_as_reference_not_as_the_request(self) -> None:
        """A model asked to "formalise these" would produce a claim the current
        step never made, attributed to the step that did not make it."""
        backend = _ScriptedBackend([_solution_reply("primo passo", "secondo passo"), DECLINED])
        sent = self._sent(_generator([], backend=backend), backend)
        assert "NON tradurre" in sent
        assert sent.rstrip().endswith("secondo passo")

    def test_the_first_step_is_asked_alone(self) -> None:
        """Nothing precedes it, so nothing is prepended --- and the message is
        exactly what it was before this existed."""
        backend = _ScriptedBackend([_solution_reply("unico passo"), DECLINED])
        generator = _generator([], backend=backend)
        generator.solve("p", item_id="i")
        assert backend.sent[1][1].content == "Passo da tradurre: unico passo"

    def test_a_step_never_sees_what_comes_after_it(self) -> None:
        backend = _ScriptedBackend([_solution_reply("primo", "secondo", "terzo"), DECLINED])
        generator = _generator([], backend=backend)
        generator.solve("p", item_id="i")
        first_call = backend.sent[1][1].content
        assert "secondo" not in first_call and "terzo" not in first_call

    def test_it_can_be_turned_off_and_the_run_records_which(self) -> None:
        """The emission failure rate is a reported number and the two behaviours
        produce different ones, so the arm stays reachable and declared."""
        backend = _ScriptedBackend([_solution_reply("primo passo", "secondo passo"), DECLINED])
        generator = _generator([], backend=backend, step_context=False)
        solution = generator.solve("p", item_id="i")
        assert backend.sent[2][1].content == "Passo da tradurre: secondo passo"
        assert solution.provenance.parameters["step_context"] is False


class TestWhatASolutionCost:
    """RQ2 asks at what latency, RQ4 at what per-token cost, and until 2026-09-14
    the generator filled none of `Solution`'s three cost fields: only the judge's
    spend reached a result file."""

    class _Metered(_ScriptedBackend):
        def __init__(self, replies: Sequence[str], usage: Sequence[tuple[int | None, int | None]]):
            super().__init__(replies)
            self.usage = list(usage)

        def generate(self, messages, params, *, tools=None):  # type: ignore[no-untyped-def]
            response = super().generate(messages, params, tools=tools)
            prompt, completion = self.usage[min(self.calls - 1, len(self.usage) - 1)]
            return response.model_copy(
                update={"usage": TokenUsage(prompt_tokens=prompt, completion_tokens=completion)}
            )

    def test_tokens_are_summed_over_both_phases(self) -> None:
        backend = self._Metered(
            [_solution_reply("uno", "due"), DECLINED, DECLINED],
            [(100, 40), (30, 5), (31, 6)],
        )
        solution = _generator([], backend=backend).solve("p", item_id="i")
        assert backend.calls == 3
        assert (solution.prompt_tokens, solution.completion_tokens) == (161, 51)
        assert solution.provenance.parameters["model_calls"] == 3

    def test_one_call_without_usage_makes_the_total_unknown_not_smaller(self) -> None:
        """A sum over the calls that reported would read as the whole (D7)."""
        backend = self._Metered(
            [_solution_reply("uno", "due"), DECLINED, DECLINED],
            [(100, 40), (None, None), (31, 6)],
        )
        solution = _generator([], backend=backend).solve("p", item_id="i")
        assert solution.prompt_tokens is None and solution.completion_tokens is None

    def test_the_wall_clock_is_recorded(self) -> None:
        solution = _generator([_solution_reply("uno"), DECLINED]).solve("p", item_id="i")
        assert solution.latency_ms is not None and solution.latency_ms >= 0.0

    def test_an_unreachable_call_adds_no_cost_and_breaks_nothing(self) -> None:
        backend = TestABackendFailureDuringPhaseB._FailsAfterPhaseA()
        solution = _generator([], backend=backend).solve("p", item_id="i")
        assert solution.provenance.parameters["model_calls"] == 1
        # The scripted phase-A reply carries no usage, so the total is unknown.
        assert solution.prompt_tokens is None


class TestAFailedGenerationStillCost:
    """A reply that came back unusable was paid for. Before 2026-09-15 the
    exception carried nothing and a failed item was recorded as free, which on
    RQ4's long context is two hundred thousand prompt tokens gone missing."""

    def test_the_error_carries_the_phase_a_spend(self) -> None:
        too_many = _solution_reply(*[f"passo {i}" for i in range(25)])
        backend = TestWhatASolutionCost._Metered([too_many], [(207_000, 900)])
        with pytest.raises(GenerationError, match="exceeds the cap") as raised:
            _generator([], backend=backend).solve("p", item_id="i")
        assert (raised.value.prompt_tokens, raised.value.completion_tokens) == (207_000, 900)
        assert raised.value.latency_ms is not None and raised.value.latency_ms >= 0.0

    def test_a_reply_without_usage_leaves_the_spend_unknown(self) -> None:
        with pytest.raises(GenerationError) as raised:
            _generator(["not json"]).solve("p", item_id="i")
        assert raised.value.prompt_tokens is None


class TestReformaliseStep:
    """RQ2's first operation (D118): phase B again, on one step, and nothing else.

    What is pinned is what the loop will rely on without looking: the text of the
    solution does not move, the other steps are the very same objects, one call
    is made, a failed rewrite is not repaired, and the cost reported is the cost
    of this call rather than of the whole solution.
    """

    STATEMENTS = ("Calcoliamo det(A).", "Il rango di A e' 2.", "Quindi A e' invertibile.")
    NOTE = "Il claim precedente per questo passo non e' stato letto: nome `k` non dichiarato."

    def _solution(self) -> Any:
        """Step 0 formalised, step 1 unreadable, step 2 declined --- as a run leaves them."""
        first = _generator(
            [_solution_reply(*self.STATEMENTS), _formalised(), "non e' json", DECLINED]
        )
        return first.solve("Sia A = [[1,2],[3,4]].", item_id="gal-p001-a")

    def test_only_the_target_step_changes(self) -> None:
        before = self._solution()
        assert before.steps[1].claims == ()
        after = _generator([_formalised(RANK_CLAIM)]).reformalise_step(before, 1, self.NOTE)

        assert [s.statement for s in after.steps] == list(self.STATEMENTS)
        assert after.steps[1].claims[0].kind is ClaimKind.RANK
        # The same objects, not equal copies: nothing else was even rebuilt.
        assert after.steps[0] is before.steps[0]
        assert after.steps[2] is before.steps[2]

    def test_one_call_carrying_the_note_and_the_steps_before(self) -> None:
        backend = _ScriptedBackend([_formalised(RANK_CLAIM)])
        _generator([], backend=backend).reformalise_step(self._solution(), 1, self.NOTE)

        assert backend.calls == 1
        user = backend.sent[0][-1].content
        assert self.NOTE in user
        assert self.STATEMENTS[0] in user  # the step before, as reference
        assert self.STATEMENTS[2] not in user  # never a step that comes after
        assert user.endswith(self.STATEMENTS[1])  # the step to translate is last

    def test_a_failed_rewrite_is_not_repaired(self) -> None:
        after = _generator(["ancora non e' json"]).reformalise_step(self._solution(), 1, self.NOTE)
        assert after.steps[1].claims == ()
        assert after.provenance.parameters["emission"]["malformed"] == 1

    def test_the_cost_is_this_call_alone(self) -> None:
        after = _generator([_formalised(RANK_CLAIM)]).reformalise_step(
            self._solution(), 1, self.NOTE
        )
        assert after.provenance.parameters["model_calls"] == 1
        assert after.provenance.parameters["operation"] == "reformalise_step"

    @pytest.mark.parametrize(("index", "note"), [(3, NOTE), (-1, NOTE), (1, "   ")])
    def test_a_call_that_cannot_mean_anything_is_refused(self, index: int, note: str) -> None:
        with pytest.raises(ValueError):
            _generator([_formalised()]).reformalise_step(self._solution(), index, note)


class TestRewriteFrom:
    """RQ2's second operation (D118): phase A again from one step, phase B on what is new.

    Pinned: the steps before the refuted one are the same objects and are not
    formalised again; the model is shown them but never asked to rewrite them,
    and never shown the refuted step or anything after it as text to keep; the
    rewrite cannot outgrow the twenty-step cap; the cost is this operation's.
    """

    STATEMENTS = ("Calcoliamo det(A) = -2.", "Il rango di A e' 1.", "Quindi A non e' invertibile.")
    NEW = ("Il rango di A e' 2.", "Quindi A e' invertibile.")
    NOTE = "Il passo 2 e' stato refutato dal verificatore: il claim `rank` non vale."
    PROBLEM = "Sia A = [[1,2],[3,4]]. A e' invertibile?"

    def _solution(self) -> Any:
        first = _generator(
            [_solution_reply(*self.STATEMENTS), _formalised(), _formalised(RANK_CLAIM), DECLINED]
        )
        return first.solve(self.PROBLEM, item_id="gal-p001-a")

    def _rewrite(self, backend: Any, step_index: int = 1) -> Any:
        return _generator([], backend=backend).rewrite_from(
            self.PROBLEM, self._solution(), step_index, self.NOTE
        )

    def _backend(self) -> _ScriptedBackend:
        return _ScriptedBackend([_solution_reply(*self.NEW), _formalised(RANK_CLAIM), DECLINED])

    def test_the_kept_steps_stay_and_the_new_ones_follow(self) -> None:
        before = self._solution()
        after = _generator([], backend=self._backend()).rewrite_from(
            self.PROBLEM, before, 1, self.NOTE
        )
        assert after.steps[0] is before.steps[0]
        assert [s.statement for s in after.steps] == [self.STATEMENTS[0], *self.NEW]
        assert [s.step_index for s in after.steps] == [0, 1, 2]
        assert [s.is_final for s in after.steps] == [False, False, True]

    def test_only_the_new_steps_are_formalised(self) -> None:
        backend = self._backend()
        self._rewrite(backend)
        assert backend.calls == 1 + len(self.NEW)  # one phase A, one phase B per new step

    def test_what_phase_a_is_shown(self) -> None:
        backend = self._backend()
        self._rewrite(backend)
        user = backend.sent[0][-1].content
        assert self.PROBLEM in user
        assert f"1. {self.STATEMENTS[0]}" in user
        assert self.NOTE in user
        assert "dal passo 2" in user
        # The refuted step and what followed it are not offered as text to keep.
        assert self.STATEMENTS[1] not in user
        assert self.STATEMENTS[2] not in user

    def test_phase_b_reads_the_new_step_against_the_kept_one(self) -> None:
        backend = self._backend()
        self._rewrite(backend)
        assert self.STATEMENTS[0] in backend.sent[1][-1].content

    def test_from_the_first_step_nothing_is_kept(self) -> None:
        backend = self._backend()
        after = self._rewrite(backend, step_index=0)
        user = backend.sent[0][-1].content
        assert "Passi gia' scritti" not in user
        assert "dall'inizio" in user
        assert [s.statement for s in after.steps] == list(self.NEW)

    def test_a_rewrite_cannot_outgrow_the_cap(self) -> None:
        too_many = _solution_reply(*(f"Passo {i}." for i in range(20)))
        with pytest.raises(GenerationError, match="cap of 19"):
            self._rewrite(_ScriptedBackend([too_many]))

    def test_the_cost_is_this_operation_alone(self) -> None:
        after = self._rewrite(self._backend())
        assert after.provenance.parameters["operation"] == "rewrite_from"
        assert after.provenance.parameters["model_calls"] == 1 + len(self.NEW)

    @pytest.mark.parametrize(("index", "note"), [(3, NOTE), (-1, NOTE), (1, "  ")])
    def test_a_call_that_cannot_mean_anything_is_refused(self, index: int, note: str) -> None:
        with pytest.raises(ValueError):
            _generator([], backend=self._backend()).rewrite_from(
                self.PROBLEM, self._solution(), index, note
            )


class TestTheOperationsOfTheThirdArm:
    """D120: phase A alone, phase B on chosen steps, and a rewrite left unformalised."""

    STATEMENTS = ("Calcoliamo det(A) = -2.", "Il rango di A e' 2.", "Quindi A e' invertibile.")
    PROBLEM = "Sia A = [[1,2],[3,4]]."

    def _written(self) -> Any:
        backend = _ScriptedBackend([_solution_reply(*self.STATEMENTS)])
        solution = _generator([], backend=backend).write_steps(self.PROBLEM, item_id="gal-x")
        assert backend.calls == 1  # phase A only: no call per step
        return solution

    def test_write_steps_is_phase_a_alone(self) -> None:
        solution = self._written()
        assert [s.statement for s in solution.steps] == list(self.STATEMENTS)
        assert all(s.claims == () for s in solution.steps)
        assert solution.provenance.parameters["operation"] == "write_steps"

    def test_solve_keeps_the_provenance_keys_it_always_had(self) -> None:
        """The control arm's provenance must not grow a key: its hash would move."""
        backend = _ScriptedBackend([_solution_reply("Un passo."), DECLINED])
        solution = _generator([], backend=backend).solve("P", item_id="x")
        assert "operation" not in solution.provenance.parameters

    def test_formalise_steps_touches_only_the_chosen_steps(self) -> None:
        before = self._written()
        backend = _ScriptedBackend([_formalised(RANK_CLAIM)])
        after = _generator([], backend=backend).formalise_steps(before, [1])
        assert backend.calls == 1
        assert after.steps[1].claims[0].kind is ClaimKind.RANK
        assert after.steps[0] is before.steps[0] and after.steps[2] is before.steps[2]
        # Phase B read the step before it, as in `solve` (D63).
        assert self.STATEMENTS[0] in backend.sent[0][-1].content
        assert after.provenance.parameters["step_indices"] == [1]

    def test_a_step_that_already_has_claims_is_not_formalised_again(self) -> None:
        formalised = _generator([_formalised(RANK_CLAIM)]).formalise_steps(self._written(), [1])
        with pytest.raises(ValueError, match="reformalise_step"):
            _generator([_formalised()]).formalise_steps(formalised, [1])

    def test_a_rewrite_can_leave_its_new_steps_without_claims(self) -> None:
        backend = _ScriptedBackend([_solution_reply("Il rango di A e' 2.")])
        before = self._written()
        after = _generator([], backend=backend).rewrite_from(
            self.PROBLEM, before, 1, "Il passo 2 e' stato refutato.", formalise=False
        )
        assert backend.calls == 1  # phase A only
        assert after.steps[1].claims == ()
        assert after.provenance.parameters["formalised"] is False


class TestTheStepCap:
    """Twenty by default, as the solve prompt says; raised only by a config that
    declares it (D132), and recorded in the provenance either way."""

    def test_the_default_refuses_twenty_one_steps(self) -> None:
        reply = _solution_reply(*[f"passo {i}" for i in range(21)])
        with pytest.raises(GenerationError, match="21 steps exceeds the cap of 20"):
            _generator([reply]).solve("p", item_id="i")

    def test_a_raised_cap_accepts_them_and_says_so(self) -> None:
        reply = _solution_reply(*[f"passo {i}" for i in range(21)])
        generator = _generator([reply] + [DECLINED] * 21, max_steps=60)
        solution = generator.solve("p", item_id="i")
        assert len(solution.steps) == 21
        assert solution.provenance.parameters["max_steps"] == 60

    def test_a_raised_cap_still_refuses_past_it(self) -> None:
        reply = _solution_reply(*[f"passo {i}" for i in range(61)])
        with pytest.raises(GenerationError, match="61 steps exceeds the cap of 60"):
            _generator([reply], max_steps=60).solve("p", item_id="i")

    def test_the_default_is_recorded_too(self) -> None:
        solution = _generator([_solution_reply("uno"), DECLINED]).solve("p", item_id="i")
        assert solution.provenance.parameters["max_steps"] == 20

    @pytest.mark.parametrize("bad", [0, -1, True, 2.5, "60"])
    def test_a_cap_that_is_not_a_positive_integer_is_refused(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="max_steps"):
            _generator([], max_steps=bad)
