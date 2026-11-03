"""The verify-and-regenerate loop of RQ2, against a scripted generator and verifier.

Every behaviour RQ2 will report rests on something pinned here: which verdict
triggers what (D114, D118), that the correct value never travels back to the
model, that a step is re-formalised at most once, that the cap and the three stop
reasons behave, and --- the property the cost curve of D117 rests on --- that a
run at cap *c* returns what the run at a higher cap had as attempt ``min(c, last)``.

A claim's expression is a tag the fake verifier answers from: ``V`` verified,
``R`` refuted, ``U`` unreadable, ``K`` unsupported kind, ``D`` undecidable,
``E`` an error. So each case is written as the verdicts it needs, nothing more.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.agent.loop import (
    DraftNotesError,
    LoopNotes,
    StopReason,
    VerifyRegenerateLoop,
    load_loop_notes,
    plan_repair,
)
from linalg_rag.types import (
    AbstentionReason,
    ClaimKind,
    ClaimSyntax,
    ComponentProvenance,
    FormalClaim,
    Solution,
    SolutionStep,
    VerificationOutcome,
    VerificationResult,
)

REPO = Path(__file__).resolve().parent.parent
PROVENANCE = ComponentProvenance(
    component="agent", implementation="tests", config_hash="h", model_id="fake-model"
)
#: What a refutation knows and must never send back (D114).
SECRET_DETAIL = "they are ['0']"
SECRET_WITNESS = "h = 1"

Spec = Sequence[str | None]  # one tag per step; None is a step with no claim


def _step(index: int, tag: str | None, statement: str, *, final: bool) -> SolutionStep:
    claims = (
        ()
        if tag is None
        else (
            FormalClaim(
                claim_id=f"c{index}-{statement}",
                kind=ClaimKind.RANK,
                expression=tag,
                syntax=ClaimSyntax.CLAIM_JSON,
            ),
        )
    )
    return SolutionStep(step_index=index, statement=statement, claims=claims, is_final=final)


def _solution(steps: Sequence[SolutionStep], item_id: str = "gal-x") -> Solution:
    return Solution(
        solution_id="s",
        item_id=item_id,
        steps=tuple(steps),
        latency_ms=1.0,
        prompt_tokens=10,
        completion_tokens=5,
        provenance=PROVENANCE,
    )


class FakeGenerator:
    """Scripted answers to the three calls, and a record of every note it was sent."""

    def __init__(
        self,
        initial: Spec,
        rewrites: Sequence[Spec] = (),
        reformalisations: Sequence[str | None] = (),
        fail_on_rewrite: bool = False,
    ) -> None:
        self.initial = list(initial)
        self.rewrites = [list(r) for r in rewrites]
        self.reformalisations = list(reformalisations)
        self.fail_on_rewrite = fail_on_rewrite
        self.notes: list[str] = []
        self.calls: list[str] = []
        #: What phase A was handed each time it wrote: the problem, with any
        #: retrieved context framed in front of it.
        self.problems: list[str] = []
        #: The tag each written statement will carry once formalised: the third
        #: arm writes steps first and formalises only the chosen ones (D120).
        self.tags: dict[str, str | None] = {}
        self._written = 0

    def _statement(self) -> str:
        self._written += 1
        return f"passo scritto per {self._written}a volta"

    def solve(
        self, problem: str, *, item_id: str | None = None, n_sub_answers: int | None = None
    ) -> Solution:
        self.calls.append("solve")
        self.problems.append(problem)
        last = len(self.initial) - 1
        return _solution(
            [_step(i, t, self._statement(), final=i == last) for i, t in enumerate(self.initial)]
        )

    def rewrite_from(
        self,
        problem: str,
        solution: Solution,
        step_index: int,
        note: str,
        *,
        n_sub_answers: int | None = None,
        formalise: bool = True,
    ) -> Solution:
        self.calls.append(f"rewrite_from:{step_index}")
        self.notes.append(note)
        self.problems.append(problem)
        if self.fail_on_rewrite:
            error = RuntimeError("the endpoint did not answer")
            error.prompt_tokens = 7  # type: ignore[attr-defined]
            error.completion_tokens = 0  # type: ignore[attr-defined]
            raise error
        suffix = self.rewrites.pop(0) if len(self.rewrites) > 1 else self.rewrites[0]
        kept = list(solution.steps[:step_index])
        last = step_index + len(suffix) - 1
        new = [
            _step(step_index + i, t, self._statement(), final=step_index + i == last)
            for i, t in enumerate(suffix)
        ]
        if not formalise:
            new = [self._unclaimed(step) for step in new]
        return _solution([*kept, *new])

    def _unclaimed(self, step: SolutionStep) -> SolutionStep:
        self.tags[step.statement] = step.claims[0].expression if step.claims else None
        return step.model_copy(update={"claims": ()})

    def write_steps(
        self, problem: str, *, item_id: str | None = None, n_sub_answers: int | None = None
    ) -> Solution:
        self.calls.append("write_steps")
        self.problems.append(problem)
        last = len(self.initial) - 1
        steps = [
            _step(i, t, self._statement(), final=i == last) for i, t in enumerate(self.initial)
        ]
        return _solution([self._unclaimed(step) for step in steps])

    def formalise_steps(
        self, solution: Solution, step_indices: Sequence[int], *, n_sub_answers: int | None = None
    ) -> Solution:
        self.calls.append(f"formalise:{sorted(step_indices)}")
        steps = [
            _step(s.step_index, self.tags[s.statement], s.statement, final=s.is_final)
            if s.step_index in step_indices
            else s
            for s in solution.steps
        ]
        return _solution(steps)

    def reformalise_step(
        self, solution: Solution, step_index: int, note: str, *, n_sub_answers: int | None = None
    ) -> Solution:
        self.calls.append(f"reformalise:{step_index}")
        self.notes.append(note)
        tag = self.reformalisations.pop(0)
        target = solution.steps[step_index]
        replaced = _step(step_index, tag, target.statement, final=target.is_final)
        steps = [replaced if s.step_index == step_index else s for s in solution.steps]
        return _solution(steps)


class FakeVerifier:
    """Answers from the claim's tag, and counts the steps it was asked about."""

    def __init__(self) -> None:
        self.asked = 0

    def verify_step(self, step: SolutionStep) -> tuple[VerificationResult, ...]:
        self.asked += 1
        return tuple(self._one(claim) for claim in step.claims)

    @staticmethod
    def _one(claim: FormalClaim) -> VerificationResult:
        tag = claim.expression
        base: dict[str, Any] = {"claim_id": claim.claim_id, "provenance": PROVENANCE}
        if tag == "V":
            return VerificationResult(outcome=VerificationOutcome.VERIFIED, **base)
        if tag == "R":
            return VerificationResult(
                outcome=VerificationOutcome.REFUTED,
                detail=SECRET_DETAIL,
                counterexample=SECRET_WITNESS,
                **base,
            )
        if tag == "E":
            return VerificationResult(outcome=VerificationOutcome.ERROR, **base)
        reason = {
            "U": AbstentionReason.UNPARSEABLE,
            "K": AbstentionReason.UNSUPPORTED_CLAIM_KIND,
            "D": AbstentionReason.UNDECIDABLE,
        }[tag]
        return VerificationResult(
            outcome=VerificationOutcome.ABSTAINED,
            abstention_reason=reason,
            detail="name `k` is not declared",
            **base,
        )


def _notes() -> tuple[LoopNotes, str]:
    return load_loop_notes(REPO / "prompts/agent/loop_notes.yaml", allow_draft=True)


def _loop(generator: FakeGenerator, cap: int = 3, verifier: FakeVerifier | None = None) -> Any:
    notes, digest = _notes()
    return VerifyRegenerateLoop(
        generator=generator,
        verifier=verifier or FakeVerifier(),  # type: ignore[arg-type]
        notes=notes,
        notes_sha256=digest,
        max_regenerations=cap,
    )


def _verdicts(solution: Solution) -> dict[int, tuple[VerificationResult, ...]]:
    verifier = FakeVerifier()
    return {s.step_index: verifier.verify_step(s) for s in solution.steps if s.claims}


def _statements(solution: Solution) -> list[str]:
    return [step.statement for step in solution.steps]


# ---------------------------------------------------------------------------


class TestTheRule:
    """`plan_repair` alone: which verdict triggers what (D114, D118)."""

    @staticmethod
    def _plan(tags: Spec, done: frozenset[tuple[int, str]] = frozenset()) -> Any:
        solution = _solution([_step(i, t, f"p{i}", final=False) for i, t in enumerate(tags)])
        return plan_repair(solution, _verdicts(solution), done)

    @pytest.mark.parametrize("tags", [["V", "V"], ["D", None, "E", "V"], [None, None]])
    def test_nothing_repairable_is_an_empty_plan(self, tags: Spec) -> None:
        assert self._plan(tags).is_empty

    def test_the_first_refuted_step_is_rewritten(self) -> None:
        plan = self._plan(["V", "V", "R", "V", "R"])
        assert plan.rewrite_from == 2
        assert plan.reformalise == ()

    def test_unreadable_steps_before_it_are_reformalised_in_the_same_pass(self) -> None:
        plan = self._plan(["U", "V", "K", "R", "U"])
        assert plan.reformalise == (0, 2)  # step 4 is about to be rewritten anyway
        assert plan.rewrite_from == 3

    def test_without_a_refutation_every_unreadable_step_is_reformalised(self) -> None:
        assert self._plan(["U", "D", "K"]).reformalise == (0, 2)

    def test_a_step_is_reformalised_once_and_a_rewritten_one_is_a_new_step(self) -> None:
        assert self._plan(["V", "U"], frozenset({(1, "p1")})).is_empty
        assert self._plan(["V", "U"], frozenset({(1, "an earlier text")})).reformalise == (1,)


class TestTheLoop:
    def test_a_solution_with_nothing_to_repair_is_one_attempt(self) -> None:
        generator = FakeGenerator(["V", "D", None])
        run = _loop(generator).run("P", item_id="gal-x")
        assert len(run.attempts) == 1
        assert run.stop_reason is StopReason.NOTHING_TRIGGERS
        assert generator.calls == ["solve"]

    def test_a_refutation_is_rewritten_from_its_step_and_the_rest_is_kept(self) -> None:
        generator = FakeGenerator(["V", "R", "V"], rewrites=[["V", "V"]])
        run = _loop(generator).run("P", item_id="gal-x")
        first, second = run.attempts
        assert run.stop_reason is StopReason.NOTHING_TRIGGERS
        assert generator.calls == ["solve", "rewrite_from:1"]
        assert second.rewritten_from == 1
        assert second.solution.steps[0] is first.solution.steps[0]
        assert _statements(second.solution)[1:] != _statements(first.solution)[1:]

    def test_a_step_that_did_not_change_is_not_verified_again(self) -> None:
        verifier = FakeVerifier()
        _loop(FakeGenerator(["V", "R", "V"], rewrites=[["V", "V"]]), verifier=verifier).run("P")
        assert verifier.asked == 3 + 2  # three at first, then only the two new steps

    def test_an_unreadable_claim_is_reformalised_once_and_then_left(self) -> None:
        generator = FakeGenerator(["V", "U"], reformalisations=["U"])
        run = _loop(generator).run("P")
        assert [a.reformalised_steps for a in run.attempts] == [(), (1,)]
        assert run.stop_reason is StopReason.NOTHING_TRIGGERS
        assert generator.calls == ["solve", "reformalise:1"]

    def test_the_cap_ends_a_loop_that_would_go_on(self) -> None:
        run = _loop(FakeGenerator(["R"], rewrites=[["R"]]), cap=2).run("P")
        assert [a.index for a in run.attempts] == [0, 1, 2]
        assert run.stop_reason is StopReason.CAP_REACHED

    def test_a_cap_that_did_not_bind_is_not_reported_as_reached(self) -> None:
        assert _loop(FakeGenerator(["V"]), cap=0).run("P").stop_reason is (
            StopReason.NOTHING_TRIGGERS
        )

    def test_a_failed_repair_keeps_the_last_attempt_and_says_why(self) -> None:
        run = _loop(FakeGenerator(["R"], rewrites=[["V"]], fail_on_rewrite=True)).run("P")
        assert len(run.attempts) == 1
        assert run.stop_reason is StopReason.GENERATION_ERROR
        assert run.failure is not None and "did not answer" in run.failure
        assert run.failed_prompt_tokens == 7

    def test_a_failed_first_generation_propagates_as_in_the_control_arm(self) -> None:
        class Broken(FakeGenerator):
            def solve(self, problem: str, **_: Any) -> Solution:
                raise RuntimeError("no solution at all")

        with pytest.raises(RuntimeError, match="no solution"):
            _loop(Broken([])).run("P")

    def test_solve_returns_the_last_attempt_and_keeps_the_run(self) -> None:
        loop = _loop(FakeGenerator(["R"], rewrites=[["V"]]))
        solution = loop.solve("P", item_id="gal-x")
        assert solution is loop.runs[0].final.solution
        assert solution.solution_id == "loop-gal-x-a1"
        assert solution.regeneration_count == 1


class TestNothingOfTheAnswerGoesBack:
    """D114: the correct value a refutation carries never reaches the model."""

    def test_neither_the_detail_nor_the_witness_is_in_any_note(self) -> None:
        generator = FakeGenerator(["V", "R"], rewrites=[["R"]])
        run = _loop(generator, cap=3).run("P")
        sent = generator.notes + [note for a in run.attempts for note in a.notes]
        assert sent  # the loop did talk to the model
        for note in sent:
            assert SECRET_DETAIL not in note
            assert SECRET_WITNESS not in note

    def test_the_note_names_the_step_and_what_the_model_claimed(self) -> None:
        generator = FakeGenerator(["V", "R"], rewrites=[["V"]])
        _loop(generator).run("P")
        (note,) = generator.notes
        assert "passo 2" in note
        assert "R" in note  # the model's own claim, which is all it is told

    def test_an_unreadable_claim_is_told_why(self) -> None:
        generator = FakeGenerator(["U"], reformalisations=["V"])
        _loop(generator).run("P")
        assert "`k` is not declared" in generator.notes[0]

    def test_a_notes_file_with_a_slot_for_the_detail_is_refused(self) -> None:
        notes, _ = _notes()
        with pytest.raises(ValueError, match="detail"):
            LoopNotes.model_validate(
                {**notes.model_dump(), "refuted": "Il passo {step_number} vale {detail}"}
            )

    def test_the_shipped_notes_are_a_draft_and_say_so(self) -> None:
        with pytest.raises(DraftNotesError):
            load_loop_notes(REPO / "prompts/agent/loop_notes.yaml")


class TestOneRunIsEveryLowerCap:
    """D117: the result at cap *c* is attempt ``min(c, last)`` of a run at a higher cap."""

    SCRIPT: Sequence[Spec] = [["R", "V"], ["U", "R"], ["V", "V"]]

    def _run(self, cap: int) -> Any:
        generator = FakeGenerator(["V", "R", "V"], rewrites=self.SCRIPT, reformalisations=["V"])
        return _loop(generator, cap=cap).run("P", item_id="gal-x")

    @pytest.mark.parametrize("cap", [0, 1, 2, 3])
    def test_truncating_the_long_run_is_the_short_run(self, cap: int) -> None:
        long = self._run(5)
        short = self._run(cap)
        expected = long.attempts[min(cap, len(long.attempts) - 1)]
        assert short.final.index == expected.index
        assert _statements(short.final.solution) == _statements(expected.solution)
        assert short.final.solution.prompt_tokens == expected.solution.prompt_tokens

    def test_each_attempt_carries_the_cost_up_to_itself(self) -> None:
        run = self._run(5)
        for earlier, later in zip(run.attempts, run.attempts[1:], strict=False):
            assert later.solution.prompt_tokens == (
                (earlier.solution.prompt_tokens or 0) + (later.pass_prompt_tokens or 0)
            )
            assert later.solution.latency_ms is not None
            assert earlier.solution.latency_ms is not None
            assert later.solution.latency_ms >= earlier.solution.latency_ms


# ---------------------------------------------------------------------------
# The real components: the actual generator and the actual SymPy verifier.
# ---------------------------------------------------------------------------


class _RecitingBackend:
    """The one part that cannot be real here: the model's replies, recited in order.

    The model runs on the cluster. Everything else in these tests is the code a
    run uses --- the shipped prompts, the generator's parsing and phase B, the
    loop, and SymPy deciding real determinants and ranks.
    """

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.sent: list[str] = []
        self.model_id = "recited-model"
        self.model_version: str | None = None
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False

    def generate(self, messages: Sequence[Any], params: Any, *, tools: Any = None) -> Any:
        from linalg_rag.protocols import LLMResponse

        self.sent.append("\n".join(m.content for m in messages))
        return LLMResponse(text=self.replies.pop(0), finish_reason="stop", provenance=PROVENANCE)


def _steps(*statements: str) -> str:
    import json

    return json.dumps({"steps": [{"statement": s} for s in statements]})


def _claim(kind: str, matrix: list[list[str]], symbols: Sequence[str] = (), **value: Any) -> str:
    import json

    body = {
        "kind": kind,
        "field": "QQ",
        "symbols": [{"name": s, "type": "scalar"} for s in symbols],
        "matrix": matrix,
        **value,
    }
    return json.dumps({"formalisable": True, "claim": body})


A = [["1", "2"], ["3", "4"]]


class TestWithTheRealGeneratorAndTheRealCas:
    """The same loop, wired to `PromptedSolutionGenerator` and `SympyVerifier`."""

    @staticmethod
    def _loop(backend: _RecitingBackend) -> VerifyRegenerateLoop:
        from linalg_rag.generation.prompted import PromptedSolutionGenerator
        from linalg_rag.verification.sympy_tool import SympyVerifier

        generator = PromptedSolutionGenerator(
            backend=backend,  # type: ignore[arg-type]
            solve_prompt_path=REPO / "prompts/generation/solve.yaml",
            formalise_prompt_path=REPO / "prompts/generation/formalise_v17.yaml",
            allow_draft_prompts=True,
        )
        notes, digest = _notes()
        return VerifyRegenerateLoop(
            generator=generator,
            verifier=SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024),
            notes=notes,
            notes_sha256=digest,
            max_regenerations=3,
        )

    def test_a_wrong_rank_is_refuted_rewritten_and_then_verified(self) -> None:
        backend = _RecitingBackend(
            [
                _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 1."),  # phase A
                _claim("determinant_value", A, scalar="-2"),  # phase B, step 1: true
                _claim("rank", A, integer=1),  # phase B, step 2: false
                _steps("Il rango di A e' 2, quindi A e' invertibile."),  # the rewrite
                _claim("rank", A, integer=2),  # phase B on the new step
            ]
        )
        run = self._loop(backend).run("Sia A = [[1,2],[3,4]]. Qual e' il rango?", item_id="gal-x")

        first, second = run.attempts
        assert [r.outcome for r in first.verdicts[1]] == [VerificationOutcome.REFUTED]
        assert [r.outcome for r in second.verdicts[1]] == [VerificationOutcome.VERIFIED]
        assert second.rewritten_from == 1
        assert run.stop_reason is StopReason.NOTHING_TRIGGERS
        assert backend.replies == []  # every recited reply was asked for, no more

    def test_what_sympy_knew_about_the_right_rank_never_reached_the_model(self) -> None:
        """SymPy's refutation reads "the subspace has dimension 2, the claim says 1":
        the correct rank. The model must be told *which* step, never *that*."""
        backend = _RecitingBackend(
            [
                _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 1."),
                _claim("determinant_value", A, scalar="-2"),
                _claim("rank", A, integer=1),
                _steps("Il rango di A e' 2."),
                _claim("rank", A, integer=2),
            ]
        )
        run = self._loop(backend).run("Sia A = [[1,2],[3,4]].", item_id="gal-x")
        (refutation,) = run.attempts[0].verdicts[1]
        assert refutation.detail and "dimension 2" in refutation.detail  # SymPy did know
        rewrite_request = backend.sent[3]
        assert "passo 2" in rewrite_request
        assert refutation.detail not in rewrite_request
        assert "dimension" not in rewrite_request

    def test_an_unreadable_claim_is_written_again_with_sympys_reason(self) -> None:
        m = [["3k+1", "2"], ["1", "1"]]
        fixed = [["3*k+1", "2"], ["1", "1"]]
        backend = _RecitingBackend(
            [
                _steps("Sia A = [[3k+1,2],[1,1]]: det(A) = 3k - 1."),
                _claim("determinant_value", m, symbols=["k"], scalar="3*k-1"),
                _claim("determinant_value", fixed, symbols=["k"], scalar="3*k-1"),
            ]
        )
        run = self._loop(backend).run("Calcola det(A).", item_id="gal-x")

        first, second = run.attempts
        (unread,) = first.verdicts[0]
        assert unread.abstention_reason is AbstentionReason.UNPARSEABLE
        assert "invalid decimal literal" in backend.sent[2]  # SymPy's reason, passed on
        assert [r.outcome for r in second.verdicts[0]] == [VerificationOutcome.VERIFIED]
        assert _statements(second.solution) == _statements(first.solution)  # text untouched


# ---------------------------------------------------------------------------
# The loop with its search turn, and the rules read from the config.
# ---------------------------------------------------------------------------


class _Actions:
    """A recited model for the search turn only: each reply 10 + 2 tokens."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.sent: list[str] = []
        self.model_id = "recited"
        self.model_version: str | None = None
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False

    def generate(self, messages: Sequence[Any], params: Any, *, tools: Any = None) -> Any:
        from linalg_rag.protocols import LLMResponse, TokenUsage

        self.sent.append(messages[-1].content)
        return LLMResponse(
            text=self.replies.pop(0),
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=2),
            provenance=PROVENANCE,
        )


class _Shelf:
    """A retriever that answers every query with the same passages."""

    def __init__(self, ids: Sequence[str]) -> None:
        self.ids = list(ids)

    def tool_spec(self) -> Any:
        from linalg_rag.retrieval.tool_face import retrieval_tool_spec

        return retrieval_tool_spec(50)

    def invoke(self, arguments: Any) -> Any:
        from linalg_rag.protocols import ToolResult
        from linalg_rag.retrieval.tool_face import TOOL_NAME

        return ToolResult(
            tool_name=TOOL_NAME,
            succeeded=True,
            content="",
            payload={"hits": [{"chunk_id": cid, "rank": r} for r, cid in enumerate(self.ids)]},
            provenance=PROVENANCE,
        )


BOOK = {"teoria-1": "Un teorema sul rango. " * 10, "teoria-2": "Una definizione. " * 10}


def _search(query: str) -> str:
    import json

    return json.dumps({"action": "search", "query": query})


SOLVE_ACTION = '{"action": "solve"}'


def _searching_loop(generator: FakeGenerator, actions: _Actions, ids: Sequence[str]) -> Any:
    from linalg_rag.agent.search import SearchTurn
    from linalg_rag.generation.prompted import load_prompt
    from linalg_rag.protocols import GenerationParams

    notes, digest = _notes()
    searcher = SearchTurn(
        backend=actions,  # type: ignore[arg-type]
        prompt=load_prompt(REPO / "prompts/agent/search_turn.yaml", allow_draft=True),
        prompt_sha256="0" * 64,
        retriever=_Shelf(ids),  # type: ignore[arg-type]
        chunk_text=BOOK,
        k=20,
        max_searches=2,
        context_characters=28000,
        params=GenerationParams(temperature=0.0),
    )
    return VerifyRegenerateLoop(
        generator=generator,  # type: ignore[arg-type]
        verifier=FakeVerifier(),  # type: ignore[arg-type]
        notes=notes,
        notes_sha256=digest,
        max_regenerations=3,
        searcher=searcher,
    )


class TestTheLoopSearches:
    def test_the_first_pass_searches_and_phase_a_sees_the_framed_context(self) -> None:
        from linalg_rag.generation.retrieved import frame_context

        generator = FakeGenerator(["V"])
        actions = _Actions([_search("rango"), SOLVE_ACTION])
        run = _searching_loop(generator, actions, ["teoria-1"]).run("Calcola il rango.")
        (only,) = run.attempts
        assert generator.problems == [frame_context([BOOK["teoria-1"]]) + "Calcola il rango."]
        assert only.search is not None and only.search.queries == ("rango",)
        assert only.solution.retrieved_chunk_ids == ("teoria-1",)
        assert [c.tool_name for c in only.solution.tool_calls] == ["search_corpus"]
        # The search turn's two calls are part of the first pass's cost.
        assert only.pass_prompt_tokens == 10 + 10 + 10

    def test_a_rewrite_searches_again_with_the_note_and_what_it_had(self) -> None:
        generator = FakeGenerator(["V", "R"], rewrites=[["V"]])
        actions = _Actions([_search("rango"), SOLVE_ACTION, _search("rango pieno"), SOLVE_ACTION])
        run = _searching_loop(generator, actions, ["teoria-1", "teoria-2"]).run("P")
        second = run.attempts[1]
        assert "NOTA DEL VERIFICATORE" in actions.sent[2]
        assert second.search is not None
        assert second.search.carried == 2  # what the first pass had found stays
        assert second.search.duplicates == 2  # and is not admitted twice
        # The rewrite's phase A is handed the same framed context, carried whole.
        from linalg_rag.generation.retrieved import frame_context

        assert generator.problems[1] == frame_context([BOOK["teoria-1"], BOOK["teoria-2"]]) + "P"

    def test_a_pass_that_only_reformalises_does_not_search(self) -> None:
        generator = FakeGenerator(["U"], reformalisations=["V"])
        actions = _Actions([SOLVE_ACTION])
        run = _searching_loop(generator, actions, []).run("P")
        assert len(run.attempts) == 2
        assert run.attempts[1].search is None
        assert actions.replies == []  # one turn, before the first pass, and no more

    def test_the_trace_is_cumulative_and_numbered_across_passes(self) -> None:
        generator = FakeGenerator(["R"], rewrites=[["V"]])
        actions = _Actions([_search("a"), SOLVE_ACTION, _search("b"), SOLVE_ACTION])
        run = _searching_loop(generator, actions, ["teoria-1"]).run("P")
        calls = run.final.solution.tool_calls
        assert [c.sequence for c in calls] == [0, 1]
        assert run.attempts[0].solution.tool_calls == calls[:1]

    def test_a_failed_first_pass_is_charged_with_its_search(self) -> None:
        class Broken(FakeGenerator):
            def solve(self, problem: str, **_: Any) -> Solution:
                error = RuntimeError("phase A failed")
                error.prompt_tokens = 100  # type: ignore[attr-defined]
                error.completion_tokens = 0  # type: ignore[attr-defined]
                raise error

        actions = _Actions([_search("x"), SOLVE_ACTION])
        with pytest.raises(RuntimeError) as raised:
            _searching_loop(Broken([]), actions, ["teoria-1"]).run("P")
        assert raised.value.prompt_tokens == 100 + 20  # type: ignore[attr-defined]


class TestTheRulesAreReadFromTheConfig:
    @staticmethod
    def _extras() -> dict[str, Any]:
        from linalg_rag.config import load_experiment_config

        config = load_experiment_config(REPO / "experiments/rq2_agentic/config.yaml")
        return json_copy(dict(config.extras))

    def test_the_shipped_config_describes_this_code_and_carries_its_caps(self) -> None:
        """The caps were fixed from the probes on cost alone (D117 point C)."""
        from linalg_rag.agent.loop import LoopRules

        rules = LoopRules.from_extras(self._extras(), search_tool="search_corpus")
        assert (rules.max_regenerations, rules.max_searches) == (3, 3)
        assert rules.caps_known
        assert rules.turn_max_output_tokens == 512

    def test_a_placeholder_cap_is_still_read_as_unfixed(self) -> None:
        from linalg_rag.agent.loop import CAP_PLACEHOLDER, LoopRules

        extras = self._extras()
        extras["agent_loop"]["max_regenerations"] = CAP_PLACEHOLDER
        extras["agent_loop"]["max_calls_per_tool"] = CAP_PLACEHOLDER
        rules = LoopRules.from_extras(extras, search_tool="search_corpus")
        assert (rules.max_regenerations, rules.max_searches) == (None, None)
        assert not rules.caps_known

    def test_the_turns_cap_is_required_not_inherited(self) -> None:
        """D122: without it the turns would fall back to the generator's 16,384."""
        from linalg_rag.agent.loop import LoopRules

        extras = self._extras()
        del extras["agent_loop"]["turn_max_output_tokens"]
        with pytest.raises(ValueError, match="turn_max_output_tokens"):
            LoopRules.from_extras(extras, search_tool="search_corpus")

    def test_caps_once_the_probe_has_fixed_them(self) -> None:
        from linalg_rag.agent.loop import LoopRules

        extras = self._extras()
        extras["agent_loop"]["max_regenerations"] = 2
        extras["agent_loop"]["max_calls_per_tool"] = {"search_corpus": 3}
        rules = LoopRules.from_extras(extras, search_tool="search_corpus")
        assert (rules.max_regenerations, rules.max_searches) == (2, 3)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("verification", "at_the_agents_choice"),
            ("regenerate_on", {"refuted": "regenerate_from_step"}),
            ("an_invented_rule", True),
            ("max_calls_per_tool", 3),
            ("max_regenerations", "two"),
            ("turn_max_output_tokens", 0),
            ("turn_max_output_tokens", "512"),
            ("turn_max_output_tokens", True),
        ],
    )
    def test_a_config_describing_another_loop_is_refused(self, key: str, value: Any) -> None:
        from linalg_rag.agent.loop import LoopRules

        extras = self._extras()
        extras["agent_loop"][key] = value
        with pytest.raises(ValueError):
            LoopRules.from_extras(extras, search_tool="search_corpus")


def json_copy(value: Any) -> Any:
    import json

    return json.loads(json.dumps(value))


def test_the_whole_arm_with_real_components_one_recited_model() -> None:
    """Search, solve, refute, search again with the note, rewrite, verify --- in order.

    One recited model answers both the search turn and the generator, in the order
    a run would ask them: on the cluster they are the same model behind the same
    backend. Everything else is real: the shipped prompts, the generator, SymPy,
    the search turn and the loop. Only the retriever is scripted, because the real
    one needs the books and the embedder.
    """
    from linalg_rag.agent.search import SearchTurn
    from linalg_rag.generation.prompted import PromptedSolutionGenerator, load_prompt
    from linalg_rag.protocols import GenerationParams
    from linalg_rag.verification.sympy_tool import SympyVerifier

    backend = _RecitingBackend(
        [
            _search("rango di una matrice"),  # search turn, first pass
            SOLVE_ACTION,
            _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 1."),  # phase A
            _claim("determinant_value", A, scalar="-2"),  # phase B: true
            _claim("rank", A, integer=1),  # phase B: false -> REFUTED
            _search("rango e determinante non nullo"),  # search turn, after the note
            SOLVE_ACTION,
            _steps("Il rango di A e' 2."),  # the rewrite
            _claim("rank", A, integer=2),  # phase B on the new step: true
        ]
    )
    generator = PromptedSolutionGenerator(
        backend=backend,  # type: ignore[arg-type]
        solve_prompt_path=REPO / "prompts/generation/solve.yaml",
        formalise_prompt_path=REPO / "prompts/generation/formalise_v17.yaml",
        allow_draft_prompts=True,
    )
    searcher = SearchTurn(
        backend=backend,  # type: ignore[arg-type]
        prompt=load_prompt(REPO / "prompts/agent/search_turn.yaml", allow_draft=True),
        prompt_sha256="0" * 64,
        retriever=_Shelf(["teoria-1", "teoria-2"]),  # type: ignore[arg-type]
        chunk_text=BOOK,
        k=20,
        max_searches=2,
        context_characters=28000,
        params=GenerationParams(temperature=0.0),
    )
    notes, digest = _notes()
    loop = VerifyRegenerateLoop(
        generator=generator,
        verifier=SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024),
        notes=notes,
        notes_sha256=digest,
        max_regenerations=3,
        searcher=searcher,
    )

    run = loop.run("Sia A = [[1,2],[3,4]]. Qual e' il rango di A?", item_id="gal-x")

    assert backend.replies == []  # every recited reply was asked for, in this order
    first, second = run.attempts
    assert [r.outcome for r in first.verdicts[1]] == [VerificationOutcome.REFUTED]
    assert [r.outcome for r in second.verdicts[1]] == [VerificationOutcome.VERIFIED]
    assert run.stop_reason is StopReason.NOTHING_TRIGGERS
    assert first.search is not None and second.search is not None
    assert second.search.carried == 2
    # Phase A was handed the book in the control arm's framing, both times.
    assert "MATERIALE DI RIFERIMENTO" in backend.sent[2]
    assert "MATERIALE DI RIFERIMENTO" in backend.sent[7]
    # SymPy knew the right rank; nothing the model read after the refutation says so.
    (refutation,) = first.verdicts[1]
    assert refutation.detail and "dimension 2" in refutation.detail
    for message in backend.sent[5:]:
        assert refutation.detail not in message


# ---------------------------------------------------------------------------
# The third arm: the agent chooses which steps the CAS checks (D120).
# ---------------------------------------------------------------------------


def _verify(*numbers: int) -> str:
    import json

    return json.dumps({"action": "verify", "steps": list(numbers)})


DONE_ACTION = '{"action": "done"}'


def _choosing_loop(
    generator: FakeGenerator, replies: Sequence[str], verifier: FakeVerifier | None = None
) -> Any:
    from linalg_rag.agent.verify_turn import VerifyTurn
    from linalg_rag.generation.prompted import load_prompt
    from linalg_rag.protocols import GenerationParams

    notes, digest = _notes()
    return VerifyRegenerateLoop(
        generator=generator,  # type: ignore[arg-type]
        verifier=verifier or FakeVerifier(),  # type: ignore[arg-type]
        notes=notes,
        notes_sha256=digest,
        max_regenerations=3,
        verify_turn=VerifyTurn(
            backend=_Actions(replies),  # type: ignore[arg-type]
            prompt=load_prompt(REPO / "prompts/agent/verify_turn.yaml", allow_draft=True),
            prompt_sha256="0" * 64,
            params=GenerationParams(temperature=0.0),
        ),
    )


class TestTheAgentChooses:
    def test_choosing_nothing_checks_nothing_and_leaves_every_step_unexamined(self) -> None:
        verifier = FakeVerifier()
        run = _choosing_loop(FakeGenerator(["V", "R"]), [DONE_ACTION], verifier).run("P")
        (only,) = run.attempts
        assert run.stop_reason is StopReason.NOTHING_TRIGGERS
        assert verifier.asked == 0
        assert only.unexamined_steps == (0, 1)
        assert only.verify is not None and only.verify.stopped_by == "done"

    def test_not_choosing_the_wrong_step_means_the_loop_never_sees_it(self) -> None:
        """The refuted step is unexamined, so nothing triggers: the error the runner's
        measurement will find and the loop could not (D120)."""
        run = _choosing_loop(FakeGenerator(["V", "R"]), [_verify(1)]).run("P")
        (only,) = run.attempts
        assert run.stop_reason is StopReason.NOTHING_TRIGGERS
        assert list(only.verdicts) == [0]
        assert only.unexamined_steps == (1,)

    def test_choosing_the_wrong_step_rewrites_it_and_the_choice_is_asked_again(self) -> None:
        generator = FakeGenerator(["V", "R"], rewrites=[["V"]])
        run = _choosing_loop(generator, [_verify(2), _verify(2)]).run("P")
        first, second = run.attempts
        assert [v.outcome for v in first.verdicts[1]] == [VerificationOutcome.REFUTED]
        assert second.rewritten_from == 1
        assert second.verify is not None
        assert second.verify.offered == (0, 1)  # step 1 is new; step 0 was never chosen
        assert [v.outcome for v in second.verdicts[1]] == [VerificationOutcome.VERIFIED]
        assert second.unexamined_steps == (0,)
        assert run.stop_reason is StopReason.NOTHING_TRIGGERS
        assert "rewrite_from:1" in generator.calls

    def test_a_step_checked_before_a_rewrite_is_not_offered_again(self) -> None:
        generator = FakeGenerator(["V", "V", "R"], rewrites=[["V"]])
        run = _choosing_loop(generator, [_verify(1, 3), _verify(3)]).run("P")
        second = run.attempts[1]
        assert second.verify is not None and second.verify.offered == (1, 2)

    def test_the_choice_costs_what_the_turn_cost(self) -> None:
        run = _choosing_loop(FakeGenerator(["V"]), [_verify(1)]).run("P")
        (only,) = run.attempts
        # write_steps (10) + formalise_steps (10) + one verify turn (10) prompt tokens.
        assert only.pass_prompt_tokens == 10 + 10 + 10

    def test_a_generator_that_cannot_write_without_claims_is_refused(self) -> None:
        from linalg_rag.agent.verify_turn import VerifyTurn
        from linalg_rag.generation.prompted import load_prompt
        from linalg_rag.protocols import GenerationParams

        class OnlySolves:
            def solve(self, *a: Any, **k: Any) -> Solution: ...
            def reformalise_step(self, *a: Any, **k: Any) -> Solution: ...
            def rewrite_from(self, *a: Any, **k: Any) -> Solution: ...

        notes, digest = _notes()
        with pytest.raises(TypeError, match="write_steps"):
            VerifyRegenerateLoop(
                generator=OnlySolves(),  # type: ignore[arg-type]
                verifier=FakeVerifier(),  # type: ignore[arg-type]
                notes=notes,
                notes_sha256=digest,
                max_regenerations=1,
                verify_turn=VerifyTurn(
                    backend=_Actions([]),  # type: ignore[arg-type]
                    prompt=load_prompt(REPO / "prompts/agent/verify_turn.yaml", allow_draft=True),
                    prompt_sha256="0" * 64,
                    params=GenerationParams(),
                ),
            )


def test_the_third_arm_with_real_components_and_its_measurement() -> None:
    """Write, choose, formalise the chosen, refute, rewrite, choose again --- then
    measure the step the agent never chose. One recited model answers every call in
    the order a run would ask; the generator, SymPy, the verify turn and the runner's
    measurer are the real ones."""
    import importlib.util
    import sys

    from linalg_rag.agent.verify_turn import VerifyTurn
    from linalg_rag.generation.prompted import PromptedSolutionGenerator, load_prompt
    from linalg_rag.protocols import GenerationParams
    from linalg_rag.verification.sympy_tool import SympyVerifier

    backend = _RecitingBackend(
        [
            _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 1."),  # phase A, no claims
            _verify(2),  # the agent chooses step 2
            _claim("rank", A, integer=1),  # phase B on step 2: false
            _steps("Il rango di A e' 2."),  # the rewrite, left without claims
            _verify(2),  # it chooses the new step 2, not step 1
            _claim("rank", A, integer=2),  # phase B on it: true
            _claim("determinant_value", A, scalar="-2"),  # the runner measures step 1
        ]
    )
    generator = PromptedSolutionGenerator(
        backend=backend,  # type: ignore[arg-type]
        solve_prompt_path=REPO / "prompts/generation/solve.yaml",
        formalise_prompt_path=REPO / "prompts/generation/formalise_v17.yaml",
        allow_draft_prompts=True,
    )
    verifier = SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024)
    notes, digest = _notes()
    loop = VerifyRegenerateLoop(
        generator=generator,
        verifier=verifier,
        notes=notes,
        notes_sha256=digest,
        max_regenerations=3,
        verify_turn=VerifyTurn(
            backend=backend,  # type: ignore[arg-type]
            prompt=load_prompt(REPO / "prompts/agent/verify_turn.yaml", allow_draft=True),
            prompt_sha256="0" * 64,
            params=GenerationParams(temperature=0.0),
        ),
    )
    run = loop.run("Sia A = [[1,2],[3,4]]. Qual e' il rango di A?", item_id="gal-x")

    first, second = run.attempts
    assert [r.outcome for r in first.verdicts[1]] == [VerificationOutcome.REFUTED]
    assert [r.outcome for r in second.verdicts[1]] == [VerificationOutcome.VERIFIED]
    assert 0 not in second.verdicts  # the loop never checked step 1: nobody chose it
    assert second.unexamined_steps == (0,)
    assert run.stop_reason is StopReason.NOTHING_TRIGGERS

    path = REPO / "scripts" / "rq2_agentic.py"
    spec = importlib.util.spec_from_file_location("rq2_agentic_for_loop_test", path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    measurer = runner.Measurer(generator, verifier)
    _, verdicts, measured, _ = measurer.complete(second)
    assert measured == (0,)
    assert [r.outcome for r in verdicts[0]] == [VerificationOutcome.VERIFIED]
    # The first attempt's step 1 is the same step: measured once, from the cache.
    measurer.complete(first)
    assert backend.replies == []
