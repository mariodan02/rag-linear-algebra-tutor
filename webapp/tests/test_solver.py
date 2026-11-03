"""The solver's two modes, with the real generator, the real CAS and the real judge.

Only the model's replies are recited: Nemotron runs on the cluster. The shipped
prompts, phase B's parsing, the loop, SymPy deciding real ranks and the judge's
parsing are the code the app runs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest

from linalg_rag.agent.loop import VerifyRegenerateLoop, load_loop_notes
from linalg_rag.generation.prompted import PromptedSolutionGenerator
from linalg_rag.models.llm_judge import DEFAULT_RUBRIC_PATH, RubricJudge
from linalg_rag.protocols import ChatMessage, LLMResponse, MessageRole, TokenUsage
from linalg_rag.types import ComponentProvenance, VerificationOutcome
from linalg_rag.verification.sympy_tool import SympyVerifier
from linalg_solver.checker import check_solution, split_steps
from linalg_solver.progress import ModelCall, ObservedBackend, phase_of
from linalg_solver.solver import solve_problem

REPO = Path(__file__).resolve().parents[2]
PROVENANCE = ComponentProvenance(
    component="llm_backend", implementation="test", config_hash="0" * 64
)
A = [["1", "2"], ["3", "4"]]


class _Reciting:
    """The model's replies, in order. Implements ``LLMBackend``."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.sent: list[str] = []
        self.model_id = "recited-model"
        self.model_version: str | None = None
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False

    def generate(self, messages: Sequence[Any], params: Any, *, tools: Any = None) -> Any:
        self.sent.append("\n".join(m.content for m in messages))
        return LLMResponse(
            text=self.replies.pop(0),
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=2),
            provenance=PROVENANCE,
        )


class _Judging:
    """A judge model calling every step sound except those listed as unsound."""

    def __init__(self, unsound: Sequence[int] = ()) -> None:
        self.unsound = set(unsound)
        self.calls = 0
        self.model_id = "recited-judge"
        self.model_version: str | None = None
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False

    def generate(self, messages: Sequence[Any], params: Any, *, tools: Any = None) -> Any:
        self.calls += 1
        asked = re.search(r"step_index values: ([\d, ]+)", messages[-1].content)
        assert asked is not None
        indices = [int(i) for i in asked.group(1).split(",")]
        reply = {
            "steps": [
                {"step_index": i, "is_sound": i not in self.unsound, "rationale": f"r{i}"}
                for i in indices
            ],
            "overall_is_sound": not (self.unsound & set(indices)),
            "rationale": "letta",
        }
        return LLMResponse(text=json.dumps(reply), finish_reason="stop", provenance=PROVENANCE)


class _CountingVerifier(SympyVerifier):
    """The real CAS, counting how often it is asked."""

    def __init__(self) -> None:
        super().__init__(tolerance=None, seconds=10.0, max_entries=1024)
        self.asked = 0

    def verify_step(self, step: Any) -> Any:
        self.asked += 1
        return super().verify_step(step)


def _steps(*statements: str) -> str:
    return json.dumps({"steps": [{"statement": s} for s in statements]})


def _claim(kind: str, matrix: list[list[str]], **value: Any) -> str:
    body = {"kind": kind, "field": "QQ", "symbols": [], "matrix": matrix, **value}
    return json.dumps({"formalisable": True, "claim": body})


DECLINE = json.dumps({"formalisable": False, "reason": "prosa"})


def _generator(backend: Any) -> PromptedSolutionGenerator:
    return PromptedSolutionGenerator(
        backend=backend,
        solve_prompt_path=REPO / "prompts/generation/solve.yaml",
        formalise_prompt_path=REPO / "prompts/generation/formalise_v17.yaml",
        allow_draft_prompts=True,
    )


def _judge(backend: Any) -> RubricJudge:
    return RubricJudge(
        backend=backend, rubric_path=REPO / DEFAULT_RUBRIC_PATH, allow_draft_rubric=True
    )


class TestSolve:
    def _solve(self, unsound: Sequence[int] = ()) -> tuple[Any, _Reciting, _Judging, Any]:
        model = _Reciting(
            [
                _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 1."),
                _claim("determinant_value", A, scalar="-2"),
                _claim("rank", A, integer=1),
                _steps("Il rango di A e' 2."),
                _claim("rank", A, integer=2),
            ]
        )
        judge_model = _Judging(unsound)
        verifier = _CountingVerifier()
        notes, digest = load_loop_notes(REPO / "prompts/agent/loop_notes.yaml", allow_draft=True)
        loop = VerifyRegenerateLoop(
            generator=_generator(model),
            verifier=verifier,
            notes=notes,
            notes_sha256=digest,
            max_regenerations=3,
        )
        outcome = solve_problem(
            "Sia A = [[1,2],[3,4]]. Qual e' il rango?", loop=loop, judge=_judge(judge_model)
        )
        return outcome, model, judge_model, verifier

    def test_every_attempt_is_judged(self) -> None:
        outcome, _, judge_model, _ = self._solve()
        assert len(outcome.view.attempts) == 2
        assert judge_model.calls == 2
        assert all(a.judge.judged for a in outcome.view.attempts)

    def test_the_cas_is_not_asked_again_after_the_loop(self) -> None:
        """The screen shows the verdicts the loop acted on, not a second reading.

        Three steps reached the CAS inside the loop (two in the first pass, the
        rewritten one in the second); the unchanged step keeps its verdict.
        """
        _, _, _, verifier = self._solve()
        assert verifier.asked == 3

    def test_the_returned_attempt_is_verified_and_the_first_shows_the_refutation(self) -> None:
        outcome, _, _, _ = self._solve()
        first, last = outcome.view.attempts
        assert first.steps[1].outcome is VerificationOutcome.REFUTED
        assert first.steps[1].claims[0].detail_withheld_from_model
        assert last.returned and last.sympy.derivation is VerificationOutcome.VERIFIED
        assert last.rewritten_from == 2

    def test_the_judge_and_the_cas_stay_apart_on_the_same_step(self) -> None:
        outcome, _, _, _ = self._solve(unsound=[0])
        last = outcome.view.returned
        assert last.steps[0].outcome is VerificationOutcome.VERIFIED
        assert last.steps[0].judge_is_sound is False

    def test_an_unreachable_judge_is_undecided_not_unsound(self) -> None:
        class Broken:
            def judge(self, *args: Any, **kwargs: Any) -> Any:
                raise TimeoutError("no answer")

        model = _Reciting([_steps("det(A) = -2."), _claim("determinant_value", A, scalar="-2")])
        notes, digest = load_loop_notes(REPO / "prompts/agent/loop_notes.yaml", allow_draft=True)
        loop = VerifyRegenerateLoop(
            generator=_generator(model),
            verifier=SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024),
            notes=notes,
            notes_sha256=digest,
            max_regenerations=3,
        )
        outcome = solve_problem("det?", loop=loop, judge=Broken())
        (attempt,) = outcome.view.attempts
        assert attempt.judge.judged and attempt.judge.overall_is_sound is None
        assert attempt.steps[0].judge_is_sound is None


class TestCheck:
    def test_it_formalises_every_step_checks_and_never_rewrites(self) -> None:
        model = _Reciting(
            [
                _claim("determinant_value", A, scalar="-2"),
                DECLINE,
                _claim("rank", A, integer=1),
            ]
        )
        student = ["det(A) = -2", "Quindi A non e' la matrice nulla.", "Il rango di A e' 1."]
        outcome = check_solution(
            "Qual e' il rango di A = [[1,2],[3,4]]?",
            student,
            formaliser=_generator(model),
            verifier=SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024),
            judge=_judge(_Judging()),
        )
        assert [s.statement for s in outcome.steps] == student
        assert [s.outcome for s in outcome.steps] == [
            VerificationOutcome.VERIFIED,
            None,
            VerificationOutcome.REFUTED,
        ]
        assert outcome.sympy.steps_with_claims == 2 and outcome.sympy.n_steps == 3
        assert outcome.emission["declined"] == 1
        assert model.replies == []
        # Three calls, all phase B: nothing asked the model to write a solution.
        assert len(model.sent) == 3
        assert all("Passo da tradurre" in sent for sent in model.sent)
        assert not outcome.steps[2].claims[0].detail_withheld_from_model

    def test_nothing_to_check_is_refused(self) -> None:
        with pytest.raises(ValueError, match="one step per line"):
            check_solution(
                "p",
                [],
                formaliser=_generator(_Reciting([])),
                verifier=None,
                judge=None,  # type: ignore[arg-type]
            )

    def test_one_step_per_line_as_written(self) -> None:
        assert split_steps("  det(A) = -2 \n\n rango 2\n") == ["det(A) = -2", "rango 2"]


class TestObservedBackend:
    SIGNATURES: ClassVar[dict[str, str]] = {
        "solve": "SOLVE PROMPT",
        "formalise": "FORMALISE",
        "judge": "SOLVE PROMPT JUDGE",
    }

    def _messages(self, system: str) -> list[ChatMessage]:
        return [
            ChatMessage(role=MessageRole.SYSTEM, content=system),
            ChatMessage(role=MessageRole.USER, content="u"),
        ]

    def test_the_phase_is_read_from_the_system_message_longest_first(self) -> None:
        assert phase_of(self._messages("SOLVE PROMPT\n..."), self.SIGNATURES) == "solve"
        assert phase_of(self._messages("SOLVE PROMPT JUDGE\n"), self.SIGNATURES) == "judge"
        assert phase_of(self._messages("something else"), self.SIGNATURES) == "other"

    def test_it_forwards_unchanged_and_reports_start_and_end(self) -> None:
        inner = _Reciting(["reply"])
        events: list[ModelCall] = []
        observed = ObservedBackend(inner, signatures=self.SIGNATURES, listener=events.append)
        response = observed.generate(self._messages("FORMALISE x"), params=None)  # type: ignore[arg-type]
        assert response.text == "reply"
        assert [(e.number, e.phase, e.seconds is None) for e in events] == [
            (1, "formalise", True),
            (1, "formalise", False),
        ]
        assert events[1].prompt_tokens == 10

    def test_a_failure_is_reported_and_re_raised_untouched(self) -> None:
        class Failing(_Reciting):
            def generate(self, *args: Any, **kwargs: Any) -> Any:
                raise ConnectionError("down")

        events: list[ModelCall] = []
        observed = ObservedBackend(Failing([]), signatures={}, listener=events.append)
        with pytest.raises(ConnectionError, match="down"):
            observed.generate(self._messages("x"), params=None)  # type: ignore[arg-type]
        assert events[-1].outcome == "ConnectionError"


class TestTheCasOffTheMainThread:
    """The app runs every job on a thread where SIGALRM cannot be installed."""

    @staticmethod
    def _step() -> Any:
        from linalg_rag.types import ClaimKind, ClaimSyntax, FormalClaim, SolutionStep

        body = json.loads(_claim("rank", A, integer=1))["claim"]
        claim = FormalClaim(
            claim_id="c",
            kind=ClaimKind.RANK,
            expression=json.dumps(body),
            syntax=ClaimSyntax.CLAIM_JSON,
        )
        return SolutionStep(step_index=0, statement="rango 1", claims=(claim,), is_final=True)

    def test_in_a_thread_the_bare_verifier_cannot_bound_itself(self) -> None:
        import threading

        verifier = SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024)
        seen: list[Any] = []
        worker = threading.Thread(target=lambda: seen.extend(verifier.verify_step(self._step())))
        worker.start()
        worker.join()
        assert [r.outcome for r in seen] == [VerificationOutcome.ERROR]

    def test_the_process_verifier_gives_the_main_thread_verdict_from_any_thread(self) -> None:
        import threading

        from linalg_solver.cas_process import ProcessVerifier

        direct = SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024)
        expected = direct.verify_step(self._step())
        wrapped = ProcessVerifier(direct)
        seen: list[Any] = []
        try:
            worker = threading.Thread(target=lambda: seen.extend(wrapped.verify_step(self._step())))
            worker.start()
            worker.join()
        finally:
            wrapped.close()
        assert [r.outcome for r in expected] == [VerificationOutcome.REFUTED]
        assert [(r.outcome, r.detail) for r in seen] == [(r.outcome, r.detail) for r in expected]
