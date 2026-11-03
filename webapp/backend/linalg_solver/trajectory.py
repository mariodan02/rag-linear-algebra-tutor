"""A loop's trajectory as the app shows it: every attempt, and why the next one ran.

Each attempt is shown with the verdicts **the loop acted on** (`Attempt.verdicts`),
never a second reading of the CAS: a claim near the time budget could read
differently the second time, and the screen would then explain a repair by a
verdict the loop never saw (D118 §5). Every attempt carries the judge's reading
too, as the RQ2 runner scores them (D117) --- the author's choice for the app.

What the model was told is shown verbatim (the notes). What it was *not* told ---
a refutation's detail, which often states the right value (D114) --- is shown
with that label, so a student reading it knows the model found its correction
without it.

Corpus text never enters these views: a search shows its queries and chunk ids.
The live record adds the text of each retrieved chunk beside them, for display
only (`excerpts.py`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from linalg_rag.agent.loop import Attempt, LoopRun, StopReason
from linalg_rag.protocols import ValidationReport
from linalg_rag.types import FrozenModel, Solution, VerificationResult
from linalg_solver.views import (
    JudgeSummary,
    StepView,
    SympySummary,
    judge_summary,
    step_views,
    sympy_summary,
)

__all__ = [
    "STOP_LABEL",
    "AttemptView",
    "Completion",
    "Cost",
    "RunView",
    "SearchView",
    "VerifyView",
    "attempt_view",
    "run_view",
]

STOP_LABEL: Mapping[StopReason, str] = {
    StopReason.NOTHING_TRIGGERS: "nessun passo refutato né illeggibile: niente da riparare",
    StopReason.CAP_REACHED: "raggiunto il numero massimo di rigenerazioni",
    StopReason.GENERATION_ERROR: "una rigenerazione è fallita; resta l'ultimo tentativo riuscito",
}


class Completion(NamedTuple):
    """An attempt with the steps the agent did not choose formalised and checked (D120).

    What `Measurer.complete` in `scripts/rq2_agentic.py` returns, minus its spend.
    """

    solution: Solution
    verdicts: Mapping[int, Sequence[VerificationResult]]
    measured: Sequence[int]


class Cost(FrozenModel):
    """Time and tokens. `None` is unknown, never zero (D7)."""

    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class SearchView(FrozenModel):
    """One search turn, by query and chunk id."""

    queries: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    carried: int
    dropped: int
    duplicates: int
    malformed_actions: int
    stopped_by: str


class VerifyView(FrozenModel):
    """The agent's choice of steps to check (D120), as step numbers from 1."""

    offered: tuple[int, ...]
    chosen: tuple[int, ...]
    stopped_by: str


class AttemptView(FrozenModel):
    index: int
    returned: bool
    steps: tuple[StepView, ...]
    sympy: SympySummary
    judge: JudgeSummary
    #: Step numbers from 1, as a student reads them.
    reformalised: tuple[int, ...] = ()
    rewritten_from: int | None = None
    notes: tuple[str, ...] = ()
    search: SearchView | None = None
    verify: VerifyView | None = None
    pass_cost: Cost
    #: Everything up to and including this attempt, the loop's own spend.
    cumulative_cost: Cost
    #: The judge's spend on this attempt, never added to the loop's.
    judge_cost: Cost | None = None


class RunView(FrozenModel):
    attempts: tuple[AttemptView, ...]
    stop_reason: StopReason
    stop_label: str
    failure: str | None = None

    @property
    def returned(self) -> AttemptView:
        return self.attempts[-1]


def attempt_view(
    attempt: Attempt,
    *,
    returned: bool,
    report: ValidationReport | None,
    completion: Completion | None = None,
) -> AttemptView:
    """One attempt; `completion` adds the steps the agent did not choose (D120)."""
    steps = step_views(
        completion.solution if completion is not None else attempt.solution,
        completion.verdicts if completion is not None else attempt.verdicts,
        report,
        in_loop=True,
        measured=completion.measured if completion is not None else (),
    )
    search = attempt.search
    verify = attempt.verify
    return AttemptView(
        index=attempt.index,
        returned=returned,
        steps=steps,
        sympy=sympy_summary(steps),
        judge=judge_summary(steps, report),
        reformalised=tuple(i + 1 for i in attempt.reformalised_steps),
        rewritten_from=attempt.rewritten_from + 1 if attempt.rewritten_from is not None else None,
        notes=attempt.notes,
        search=(
            SearchView(
                queries=search.queries,
                chunk_ids=search.chunk_ids,
                carried=search.carried,
                dropped=search.dropped,
                duplicates=search.duplicates,
                malformed_actions=search.malformed_actions,
                stopped_by=search.stopped_by,
            )
            if search is not None
            else None
        ),
        verify=(
            VerifyView(
                offered=tuple(i + 1 for i in verify.offered),
                chosen=tuple(i + 1 for i in verify.chosen),
                stopped_by=verify.stopped_by,
            )
            if verify is not None
            else None
        ),
        pass_cost=Cost(
            latency_ms=attempt.pass_latency_ms,
            prompt_tokens=attempt.pass_prompt_tokens,
            completion_tokens=attempt.pass_completion_tokens,
        ),
        cumulative_cost=Cost(
            latency_ms=attempt.solution.latency_ms,
            prompt_tokens=attempt.solution.prompt_tokens,
            completion_tokens=attempt.solution.completion_tokens,
        ),
        judge_cost=(
            Cost(
                latency_ms=report.latency_ms,
                prompt_tokens=report.usage.prompt_tokens,
                completion_tokens=report.usage.completion_tokens,
            )
            if report is not None
            else None
        ),
    )


def run_view(
    run: LoopRun,
    reports: Sequence[ValidationReport | None],
    *,
    completed: Sequence[Completion] | None = None,
) -> RunView:
    """The whole trajectory, one view per attempt, in order.

    `reports` holds the judge's reading of each attempt, in the same order.
    `completed` --- only where the agent chose what to verify --- holds one
    `Completion` per attempt.
    """
    if len(reports) != len(run.attempts):
        raise ValueError(f"{len(reports)} judge reports for {len(run.attempts)} attempts")
    if completed is not None and len(completed) != len(run.attempts):
        raise ValueError(f"{len(completed)} completions for {len(run.attempts)} attempts")
    last = len(run.attempts) - 1
    views = []
    for position, (attempt, report) in enumerate(zip(run.attempts, reports, strict=True)):
        views.append(
            attempt_view(
                attempt,
                returned=position == last,
                report=report,
                completion=completed[position] if completed is not None else None,
            )
        )
    return RunView(
        attempts=tuple(views),
        stop_reason=run.stop_reason,
        stop_label=STOP_LABEL[run.stop_reason],
        failure=run.failure,
    )
