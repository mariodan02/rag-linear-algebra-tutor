"""How the app shows a solution: per step, both instruments apart, denominators kept.

Each test pins one rule the thesis states about reporting, applied to a screen:
the worst outcome governs (D3), ABSTAINED is neither success nor error, a step
without a claim was never checked, the CAS and the judge are never merged (D1),
and a refutation's detail is marked as something the model did not see (D114).
"""

from __future__ import annotations

import json
import re

import pytest

from linalg_rag.agent.loop import Attempt, LoopRun, StopReason
from linalg_rag.agent.search import SearchRecord
from linalg_rag.protocols import StepJudgement, TokenUsage, ValidationReport
from linalg_rag.types import (
    AbstentionReason,
    ClaimKind,
    ComponentProvenance,
    FormalClaim,
    Solution,
    SolutionStep,
    VerificationOutcome,
    VerificationResult,
)
from linalg_solver.trajectory import Completion, run_view
from linalg_solver.views import (
    NO_CLAIM_LABEL,
    StepView,
    judge_line,
    judge_summary,
    step_views,
    sympy_line,
    sympy_summary,
)

V, R, A, E = (
    VerificationOutcome.VERIFIED,
    VerificationOutcome.REFUTED,
    VerificationOutcome.ABSTAINED,
    VerificationOutcome.ERROR,
)
PROV = ComponentProvenance(component="agent", implementation="test", config_hash="0" * 64)


def _claim(claim_id: str) -> FormalClaim:
    return FormalClaim(claim_id=claim_id, kind=ClaimKind.RANK, expression='{"kind":"rank"}')


def _solution(claims_per_step: list[int], solution_id: str = "s") -> Solution:
    last = len(claims_per_step) - 1
    return Solution(
        solution_id=solution_id,
        item_id="free",
        steps=tuple(
            SolutionStep(
                step_index=i,
                statement=f"passo {i}",
                claims=tuple(_claim(f"s{i}-c{j}") for j in range(n)),
                is_final=i == last,
            )
            for i, n in enumerate(claims_per_step)
        ),
        latency_ms=10.0,
        prompt_tokens=100,
        completion_tokens=20,
        provenance=PROV,
    )


def _verdict(claim_id: str, outcome: VerificationOutcome, detail: str = "") -> VerificationResult:
    return VerificationResult(
        claim_id=claim_id,
        outcome=outcome,
        abstention_reason=AbstentionReason.UNDECIDABLE if outcome is A else None,
        detail=detail or None,
        provenance=PROV,
    )


def _report(
    verdicts: list[bool | None], overall: bool | None, solution_id: str = "s"
) -> ValidationReport:
    return ValidationReport(
        item_id="free",
        solution_id=solution_id,
        step_judgements=tuple(
            StepJudgement(step_index=i, is_sound=v, rationale=f"r{i}")
            for i, v in enumerate(verdicts)
        ),
        overall_is_sound=overall,
        rationale="overall",
        usage=TokenUsage(prompt_tokens=7, completion_tokens=3),
        latency_ms=5.0,
        provenance=PROV,
    )


class TestTheWorstOutcomeGoverns:
    def test_verified_and_abstained_is_abstained(self) -> None:
        solution = _solution([2])
        views = step_views(solution, {0: [_verdict("s0-c0", V), _verdict("s0-c1", A)]})
        assert views[0].outcome is A
        assert "non ha potuto decidere" in views[0].sympy_label
        assert "verificato" not in views[0].sympy_label

    def test_one_refuted_claim_refutes_the_step_and_the_derivation(self) -> None:
        solution = _solution([1, 2])
        views = step_views(
            solution,
            {0: [_verdict("s0-c0", V)], 1: [_verdict("s1-c0", V), _verdict("s1-c1", R)]},
        )
        assert views[1].outcome is R
        assert sympy_summary(views).derivation is R

    def test_a_claim_with_no_result_is_an_error_not_an_absence(self) -> None:
        views = step_views(_solution([2]), {0: [_verdict("s0-c0", V)]})
        assert views[0].outcome is E
        assert len(views[0].claims) == 2


class TestAStepWithoutAClaim:
    def test_it_says_the_cas_never_looked(self) -> None:
        views = step_views(_solution([0, 1]), {1: [_verdict("s1-c0", V)]})
        assert views[0].outcome is None
        assert views[0].sympy_label == NO_CLAIM_LABEL

    def test_it_is_outside_the_cas_denominators_but_inside_the_step_count(self) -> None:
        views = step_views(_solution([0, 1, 0]), {1: [_verdict("s1-c0", V)]})
        summary = sympy_summary(views)
        assert (summary.n_steps, summary.steps_with_claims, summary.steps_decided) == (3, 1, 1)


class TestTheSummary:
    def _views(self) -> tuple[StepView, ...]:
        solution = _solution([1, 1, 0, 2, 1])
        verdicts = {
            0: [_verdict("s0-c0", V)],
            1: [_verdict("s1-c0", A)],
            3: [_verdict("s3-c0", V), _verdict("s3-c1", V)],
            4: [_verdict("s4-c0", R)],
        }
        return step_views(solution, verdicts, _report([True, True, None, True, False], False))

    def test_the_cas_line_carries_reach_and_decisions_with_denominators(self) -> None:
        line = sympy_line(sympy_summary(self._views()))
        assert "da 4 passi su 5" in line
        assert "deciso 3 su 5" in line
        assert "%" not in line

    def test_no_line_carries_a_percentage_or_a_mark(self) -> None:
        views = self._views()
        for line in (sympy_line(sympy_summary(views)), judge_line(judge_summary(views, None))):
            assert "%" not in line
            assert not re.search(r"\d+\s*/\s*10\b", line)

    def test_the_judge_line_is_its_own_and_counts_undecided_apart(self) -> None:
        views = self._views()
        line = judge_line(judge_summary(views, _report([True, True, None, True, False], False)))
        assert line.startswith("Giudice")
        assert "3 corretti, 1 non corretto, 1 senza verdetto" in line
        assert "SymPy" not in line

    def test_the_cas_line_never_speaks_for_the_judge(self) -> None:
        assert "giudice" not in sympy_line(sympy_summary(self._views())).lower()

    def test_a_judge_not_asked_is_not_a_judge_that_abstained(self) -> None:
        views = step_views(_solution([1]), {0: [_verdict("s0-c0", V)]})
        assert views[0].judge_label == "giudice non consultato"
        assert "non consultato" in judge_line(judge_summary(views, None))

    def test_nothing_formalised_says_so(self) -> None:
        line = sympy_line(sympy_summary(step_views(_solution([0, 0]), {})))
        assert "non ha controllato niente" in line


class TestTheWithheldDetail:
    def test_a_refutation_inside_the_loop_is_labelled_withheld(self) -> None:
        views = step_views(
            _solution([1]), {0: [_verdict("s0-c0", R, "they are ['2']")]}, in_loop=True
        )
        assert views[0].claims[0].detail_withheld_from_model

    def test_outside_the_loop_nobody_was_told_anything(self) -> None:
        views = step_views(_solution([1]), {0: [_verdict("s0-c0", R, "they are ['2']")]})
        assert not views[0].claims[0].detail_withheld_from_model


def _attempt(
    index: int, solution: Solution, verdicts: dict[int, tuple[VerificationResult, ...]]
) -> Attempt:
    return Attempt(
        index=index,
        solution=solution,
        verdicts=verdicts,
        rewritten_from=1 if index else None,
        notes=("Il passo 2 è stato refutato.",) if index else (),
        pass_latency_ms=3.0,
        pass_prompt_tokens=None,
        pass_completion_tokens=9,
        search=SearchRecord(queries=("rango",), chunk_ids=("c1", "c2"), stopped_by="solve"),
        context_chunk_ids=("c1", "c2"),
    )


class TestTheTrajectory:
    def _run(self) -> LoopRun:
        first = _solution([1, 1], "a0")
        second = _solution([1, 1], "a1")
        return LoopRun(
            item_id="free",
            attempts=(
                _attempt(0, first, {0: (_verdict("s0-c0", V),), 1: (_verdict("s1-c0", R, "2"),)}),
                _attempt(1, second, {0: (_verdict("s0-c0", V),), 1: (_verdict("s1-c0", V),)}),
            ),
            stop_reason=StopReason.NOTHING_TRIGGERS,
        )

    def test_every_attempt_is_judged_and_the_last_is_the_one_returned(self) -> None:
        view = run_view(
            self._run(), [_report([True, False], False, "a0"), _report([True, True], True, "a1")]
        )
        assert [a.judge.judged for a in view.attempts] == [True, True]
        assert [a.returned for a in view.attempts] == [False, True]
        assert view.returned.sympy.derivation is V

    def test_a_report_missing_for_an_attempt_is_refused(self) -> None:
        with pytest.raises(ValueError, match="2 attempts"):
            run_view(self._run(), [None])

    def test_steps_are_numbered_from_one_and_unknown_cost_stays_unknown(self) -> None:
        view = run_view(self._run(), [None, None])
        repaired = view.attempts[1]
        assert repaired.rewritten_from == 2
        assert repaired.pass_cost.prompt_tokens is None
        assert repaired.judge_cost is None

    def test_the_view_carries_chunk_ids_and_never_text(self) -> None:
        view = run_view(self._run(), [None, None])
        dumped = json.dumps(view.model_dump(mode="json"))
        assert '"c1"' in dumped
        assert view.attempts[0].search is not None
        assert view.attempts[0].search.chunk_ids == ("c1", "c2")

    def test_steps_the_agent_did_not_choose_are_marked_as_measured_after(self) -> None:
        run = self._run()
        completed = [
            Completion(a.solution, dict(a.verdicts), (0,) if a.index == 0 else ())
            for a in run.attempts
        ]
        view = run_view(run, [None, None], completed=completed)
        assert view.attempts[0].steps[0].measured_after
        assert not view.attempts[1].steps[0].measured_after
