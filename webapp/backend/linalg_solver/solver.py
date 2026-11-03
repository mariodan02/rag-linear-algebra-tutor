"""The solver: "Risolvi", as calls on components that are already built.

**"Risolvi"** runs RQ2's loop (`VerifyRegenerateLoop.run`) --- search, steps, the
CAS on every step, repairs under the declared rule --- and then asks the judge
about **every** attempt, as the RQ2 runner does (D117): the author's choice for
the app, so a student sees how each repair changed both readings. The verdicts
shown are the ones the loop acted on; nothing is sent to the CAS a second time.
Where the agent chooses what is verified (D120), the steps it did not choose are
completed after the loop by `Measurer`, and marked as such.

The student's own steps --- "Controlla" and "Esercitati" --- are the checker's
(`checker.py`), which shares the judge's protocol and fallback defined here.

**No stratum is assigned to what a student types** (Chapter 2, §2.7.3): nobody
curated it. So no `EvaluationItem` and no `CorrectnessRecord` is ever built
here, and the judge is reached through `RubricJudge.judge`, which asks for an id
rather than an item.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from linalg_rag.agent.loop import Attempt, LoopRun
from linalg_rag.config import describe_component
from linalg_rag.protocols import StepJudgement, ValidationReport
from linalg_rag.types import FrozenModel, Solution, VerificationResult
from linalg_solver.trajectory import Completion, RunView, run_view

__all__ = [
    "SOLVER_ITEM",
    "Completer",
    "Judge",
    "SolveOutcome",
    "StepFormaliser",
    "judged",
    "solve_problem",
]

#: The id every free-input problem carries. One per session is enough: nothing
#: is written to disk and nothing is compared across problems.
SOLVER_ITEM = "solver"


class Judge(Protocol):
    """What the app needs of the judge: `RubricJudge.judge`, not `validate`."""

    def judge(
        self, item_id: str, solution: Solution, *, problem: str | None = None, evidence: Any = None
    ) -> ValidationReport: ...


class StepFormaliser(Protocol):
    """Phase B on given steps: `PromptedSolutionGenerator.formalise_steps`."""

    def formalise_steps(
        self, solution: Solution, step_indices: Sequence[int], *, n_sub_answers: int | None = None
    ) -> Solution: ...


class Completer(Protocol):
    """`Measurer` in `scripts/rq2_agentic.py`: the steps the agent did not choose."""

    def complete(
        self, attempt: Attempt
    ) -> tuple[Solution, dict[int, tuple[VerificationResult, ...]], tuple[int, ...], Any]: ...


def _unavailable(solution: Solution, reason: str) -> ValidationReport:
    """A judge that could not be reached: undecided on every step, never unsound.

    `benchmarks.unavailable_judgement` for a solution with no evaluation item.
    """
    return ValidationReport(
        item_id=solution.item_id,
        solution_id=solution.solution_id,
        step_judgements=tuple(
            StepJudgement(step_index=step.step_index, is_sound=None, rationale=reason)
            for step in solution.steps
        ),
        overall_is_sound=None,
        rationale=f"judge unavailable: {reason}",
        provenance=describe_component(
            None, {}, component="validator", implementation="unavailable", config_hash="0" * 64
        ),
    )


def judged(judge: Judge, solution: Solution, problem: str) -> ValidationReport:
    """The judge's reading; one unreachable judgement costs that reading, not the page."""
    try:
        return judge.judge(solution.item_id, solution, problem=problem)
    except Exception as exc:
        return _unavailable(solution, f"{type(exc).__name__}: {exc}")


class SolveOutcome(FrozenModel):
    run: LoopRun
    view: RunView


def solve_problem(
    problem: str,
    *,
    loop: Any,
    judge: Judge,
    measurer: Completer | None = None,
    judged_problem: str | None = None,
) -> SolveOutcome:
    """RQ2's loop on one problem, then the judge on every attempt.

    `loop` is a `VerifyRegenerateLoop`. A failure of the first pass propagates,
    exactly as in the harness: there is no solution to show. `judged_problem` is
    what the judge reads when the loop was given more than the problem (a second
    method's instruction, `methods.py`); by default the judge reads `problem`.
    """
    run: LoopRun = loop.run(problem, item_id=SOLVER_ITEM)
    completed: list[Completion] | None = None
    if measurer is not None:
        completed = []
        for attempt in run.attempts:
            solution, verdicts, measured, _ = measurer.complete(attempt)
            completed.append(Completion(solution, verdicts, measured))
    reports = [
        judged(
            judge,
            completed[i].solution if completed else attempt.solution,
            judged_problem if judged_problem is not None else problem,
        )
        for i, attempt in enumerate(run.attempts)
    ]
    return SolveOutcome(run=run, view=run_view(run, reports, completed=completed))
