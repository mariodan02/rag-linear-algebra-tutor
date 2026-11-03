"""The checker: "Controlla" and "Esercitati", on the student's own steps.

**"Controlla la mia soluzione"** takes the student's own steps, one per line, and
runs phase B on them, the CAS, and the judge. It **never rewrites**: it is the
student's solution, and the point is to say where it holds and where it does not.

**"Esercitati"** does the same one step at a time (`add_step`), as the student
writes.

No stratum is assigned to what a student types, as for the solver (`solver.py`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from linalg_rag.config import describe_component
from linalg_rag.protocols import VerificationTool
from linalg_rag.types import FrozenModel, Solution, SolutionStep, VerificationResult
from linalg_solver.solver import SOLVER_ITEM, Judge, StepFormaliser, judged
from linalg_solver.views import (
    JudgeSummary,
    StepView,
    SympySummary,
    judge_summary,
    step_views,
    sympy_summary,
)

__all__ = [
    "CheckOutcome",
    "Practice",
    "PracticeState",
    "add_step",
    "check_solution",
    "split_steps",
]


def split_steps(text: str) -> list[str]:
    """One step per non-empty line, as the student wrote it."""
    return [line.strip() for line in text.splitlines() if line.strip()]


class CheckOutcome(FrozenModel):
    solution: Solution
    steps: tuple[StepView, ...]
    sympy: SympySummary
    judge: JudgeSummary
    #: Phase B's own tally: how many steps it formalised, declined, or could
    #: not read --- why a step has no claim, in the generator's words.
    emission: Mapping[str, Any]


def check_solution(
    problem: str,
    steps: Sequence[str],
    *,
    formaliser: StepFormaliser,
    verifier: VerificationTool,
    judge: Judge,
) -> CheckOutcome:
    """Phase B, the CAS and the judge on the student's own steps. Nothing is rewritten."""
    if not steps:
        raise ValueError("no step to check: write one step per line")
    last = len(steps) - 1
    written = Solution(
        solution_id="student",
        item_id=SOLVER_ITEM,
        steps=tuple(
            SolutionStep(step_index=i, statement=text, is_final=i == last)
            for i, text in enumerate(steps)
        ),
        provenance=describe_component(
            None, {}, component="agent", implementation="student", config_hash="0" * 64
        ),
    )
    formalised = formaliser.formalise_steps(written, range(len(steps)))
    verdicts = {
        step.step_index: tuple(verifier.verify_step(step))
        for step in formalised.steps
        if step.claims
    }
    report = judged(judge, formalised, problem)
    views = step_views(formalised, verdicts, report)
    return CheckOutcome(
        solution=formalised,
        steps=views,
        sympy=sympy_summary(views),
        judge=judge_summary(views, report),
        emission=dict(formalised.provenance.parameters.get("emission", {})),
    )


# ---------------------------------------------------------------------------
# One step at a time: the student writes, the instruments answer immediately
# ---------------------------------------------------------------------------


class PracticeState(FrozenModel):
    """What the next step needs of the earlier ones: their formalisation and verdicts.

    The page keeps it and sends it back with each step, so the server remembers
    nothing between steps. A page that sent back a forged state would mislead only
    its own reader: the judge rereads the statements, and the CAS checks only the
    step just written.
    """

    solution: Solution
    verdicts: Mapping[int, tuple[VerificationResult, ...]]


class Practice(PracticeState):
    """A solution being written, with every verdict taken so far.

    The CAS is asked **once per step**, when the step is written: the verdicts of
    the earlier steps are carried, never taken again. Two readings of the same
    claim can differ through the CAS's time budget (D34), and a student would see
    a verdict change under a step they had not touched.

    The judge is asked on the **whole** solution after each step (the author's
    choice for the app): its verdict on a step depends on what precedes it, so a
    judgement taken once and frozen would answer a question about a shorter
    solution than the one on screen.
    """

    steps: tuple[StepView, ...]
    sympy: SympySummary
    judge: JudgeSummary
    #: Phase B's tally for the step just written: formalised, declined, malformed.
    emission: Mapping[str, Any]


def add_step(
    problem: str,
    statement: str,
    *,
    previous: PracticeState | None,
    formaliser: StepFormaliser,
    verifier: VerificationTool,
    judge: Judge,
) -> Practice:
    """One more step: formalise it, check it, and let the judge read the lot."""
    if not statement.strip():
        raise ValueError("an empty step is not a step")
    earlier = (
        tuple(step.model_copy(update={"is_final": False}) for step in previous.solution.steps)
        if previous is not None
        else ()
    )
    index = len(earlier)
    written = (previous.solution if previous is not None else _blank_solution()).model_copy(
        update={
            "steps": (
                *earlier,
                SolutionStep(step_index=index, statement=statement.strip(), is_final=True),
            )
        }
    )
    formalised = formaliser.formalise_steps(written, [index])
    verdicts = dict(previous.verdicts) if previous is not None else {}
    step = formalised.steps[index]
    if step.claims:
        verdicts[index] = tuple(verifier.verify_step(step))
    report = judged(judge, formalised, problem)
    views = step_views(formalised, verdicts, report)
    return Practice(
        solution=formalised,
        verdicts=verdicts,
        steps=views,
        sympy=sympy_summary(views),
        judge=judge_summary(views, report),
        emission=dict(formalised.provenance.parameters.get("emission", {})),
    )


def _blank_solution() -> Solution:
    """The empty solution a practice starts from: the student's, not a model's."""
    return Solution(
        solution_id="student",
        item_id=SOLVER_ITEM,
        steps=(),
        provenance=describe_component(
            None, {}, component="agent", implementation="student", config_hash="0" * 64
        ),
    )
