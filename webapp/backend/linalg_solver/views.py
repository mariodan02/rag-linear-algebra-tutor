"""One solution as the app shows it: a verdict per step, and a two-line summary.

**The CAS and the judge are two instruments and stay two** (D1, D4). A step
carries the CAS's outcome and the judge's verdict side by side; the summary is
one line for each; nothing here computes a score, a mark or an accuracy, because
any single number would average a certification with a judgement.

**The worst outcome governs** (D3). A step's outcome is `worst_outcome` over its
claims, and the solution's over every claim, so a step with `[VERIFIED,
ABSTAINED]` shows as ABSTAINED. That is not rewritten here; it is called.

**ABSTAINED is neither success nor failure.** It means the CAS could not decide,
and it is shown with its reason. A step that produced no claim at all is
something else again --- the CAS was never asked --- and says so.

**Coverage travels with the verdicts.** Five VERIFIED over five claims in a
twenty-step solution is not a verified solution, so the summary always says how
many steps the CAS decided out of how many there are.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from linalg_rag.evaluation.gal_harness import collate_verdicts
from linalg_rag.protocols import ValidationReport
from linalg_rag.types import (
    AbstentionReason,
    FrozenModel,
    Solution,
    VerificationOutcome,
    VerificationResult,
    worst_outcome,
)

__all__ = [
    "ABSTENTION_LABEL",
    "NO_CLAIM_LABEL",
    "OUTCOME_LABEL",
    "WITHHELD_LABEL",
    "ClaimView",
    "JudgeSummary",
    "StepView",
    "SympySummary",
    "judge_line",
    "judge_summary",
    "step_views",
    "sympy_line",
    "sympy_summary",
]

OUTCOME_LABEL: Mapping[VerificationOutcome, str] = {
    VerificationOutcome.VERIFIED: "verificato da SymPy",
    VerificationOutcome.REFUTED: "refutato da SymPy",
    VerificationOutcome.ABSTAINED: "SymPy non ha potuto decidere",
    VerificationOutcome.ERROR: "errore del verificatore",
}

ABSTENTION_LABEL: Mapping[str, str] = {
    AbstentionReason.UNDECIDABLE.value: "non decidibile con i metodi di SymPy",
    AbstentionReason.TIMEOUT.value: "tempo scaduto",
    AbstentionReason.UNPARSEABLE.value: "claim illeggibile per SymPy",
    AbstentionReason.UNSUPPORTED_CLAIM_KIND.value: "tipo di claim non supportato",
    AbstentionReason.NO_FORMAL_CLAIM.value: "nessun claim formale",
    AbstentionReason.MISSING_REFERENCE.value: "manca il valore di riferimento",
}

NO_CLAIM_LABEL = "non verificabile da SymPy: il passo non ha prodotto un claim"

#: Inside the loop a refutation's detail is never sent back (D114): the verifier
#: often knows the right value, and the model must find it itself.
WITHHELD_LABEL = "ciò che SymPy sa e che il modello non ha visto"


class ClaimView(FrozenModel):
    """One claim: what the model asserted and what the CAS answered."""

    claim_id: str
    kind: str
    expression: str
    outcome: VerificationOutcome
    #: Empty unless ABSTAINED; the raw value, labelled by `ABSTENTION_LABEL`.
    abstention_reason: str = ""
    detail: str = ""
    #: True when the model producing this solution never saw `detail` (D114).
    detail_withheld_from_model: bool = False

    @property
    def label(self) -> str:
        base = OUTCOME_LABEL[self.outcome]
        if self.abstention_reason:
            return (
                f"{base} ({ABSTENTION_LABEL.get(self.abstention_reason, self.abstention_reason)})"
            )
        return base


class StepView(FrozenModel):
    """One step, with both instruments' readings and neither folded into the other."""

    step_index: int
    statement: str
    is_final: bool = False
    claims: tuple[ClaimView, ...] = ()
    #: `worst_outcome` over the claims; `None` when the step produced none.
    outcome: VerificationOutcome | None = None
    #: Formalised and checked after the loop, because the agent did not choose
    #: it (D120). The model never saw these verdicts.
    measured_after: bool = False
    #: Whether the judge was asked about this solution at all.
    judged: bool = False
    #: The judge's verdict on this step. `None` is undecided, never unsound.
    judge_is_sound: bool | None = None
    judge_rationale: str = ""

    @property
    def number(self) -> int:
        """The step as a student counts it, from 1."""
        return self.step_index + 1

    @property
    def sympy_label(self) -> str:
        if self.outcome is None:
            return NO_CLAIM_LABEL
        label = OUTCOME_LABEL[self.outcome]
        if self.outcome is VerificationOutcome.ABSTAINED:
            reasons = sorted({c.abstention_reason for c in self.claims if c.abstention_reason})
            if reasons:
                label += " (" + ", ".join(ABSTENTION_LABEL.get(r, r) for r in reasons) + ")"
        return label

    @property
    def judge_label(self) -> str:
        if not self.judged:
            return "giudice non consultato"
        if self.judge_is_sound is None:
            return "il giudice non si è pronunciato"
        return "corretto per il giudice" if self.judge_is_sound else "non corretto per il giudice"


def step_views(
    solution: Solution,
    verdicts: Mapping[int, Sequence[VerificationResult]],
    report: ValidationReport | None = None,
    *,
    in_loop: bool = False,
    measured: Collection[int] = (),
) -> tuple[StepView, ...]:
    """Every step of `solution`, with its claims' verdicts and the judge's reading.

    The claims are collated by `collate_verdicts`, the harness's own reading, so
    a claim the verifier returned nothing for shows as ERROR here exactly as it
    would in a results file --- never as absent. `in_loop` marks a refutation's
    detail as withheld from the model, which is true of the loop's own verdicts
    and of nothing else.
    """
    rows = collate_verdicts(solution, verdicts, verifier_impl="").claim_rows
    judged = {j.step_index: j for j in report.step_judgements} if report is not None else {}
    views: list[StepView] = []
    for step in solution.steps:
        claims = tuple(
            ClaimView(
                claim_id=row.claim_id,
                kind=row.kind,
                expression=row.expression,
                outcome=row.outcome or VerificationOutcome.ERROR,
                abstention_reason=row.abstention_reason,
                detail=row.detail,
                detail_withheld_from_model=(
                    in_loop
                    and step.step_index not in measured
                    and row.outcome is VerificationOutcome.REFUTED
                ),
            )
            for row in rows
            if row.step_index == step.step_index
        )
        judgement = judged.get(step.step_index)
        views.append(
            StepView(
                step_index=step.step_index,
                statement=step.statement,
                is_final=step.is_final,
                claims=claims,
                outcome=worst_outcome([c.outcome for c in claims]),
                measured_after=step.step_index in measured,
                judged=report is not None,
                judge_is_sound=judgement.is_sound if judgement is not None else None,
                judge_rationale=(judgement.rationale or "") if judgement is not None else "",
            )
        )
    return tuple(views)


# ---------------------------------------------------------------------------
# The summary: two lines, one per instrument
# ---------------------------------------------------------------------------


class SympySummary(FrozenModel):
    """What the CAS did with one solution, every count with its denominator."""

    n_steps: int
    #: Steps that produced at least one claim: the CAS's reach.
    steps_with_claims: int
    #: Steps whose worst outcome is VERIFIED or REFUTED: what the CAS decided.
    steps_decided: int
    #: Steps by worst outcome, over the steps with claims.
    steps_by_outcome: Mapping[VerificationOutcome, int]
    n_claims: int
    #: Worst over every claim (D3, D21): does the derivation hold.
    derivation: VerificationOutcome | None
    #: Worst over the final step's claims: is the stated answer true.
    answer: VerificationOutcome | None


class JudgeSummary(FrozenModel):
    """What the judge said about one solution, or that it was not asked."""

    judged: bool
    overall_is_sound: bool | None = None
    n_steps: int = 0
    sound: int = 0
    unsound: int = 0
    undecided: int = 0
    rationale: str = ""


def sympy_summary(steps: Sequence[StepView]) -> SympySummary:
    with_claims = [s for s in steps if s.outcome is not None]
    by_outcome = {o: sum(1 for s in with_claims if s.outcome is o) for o in VerificationOutcome}
    every_claim = [c.outcome for s in steps for c in s.claims]
    final = [c.outcome for s in steps if s.is_final for c in s.claims]
    return SympySummary(
        n_steps=len(steps),
        steps_with_claims=len(with_claims),
        steps_decided=by_outcome[VerificationOutcome.VERIFIED]
        + by_outcome[VerificationOutcome.REFUTED],
        steps_by_outcome=by_outcome,
        n_claims=len(every_claim),
        derivation=worst_outcome(every_claim),
        answer=worst_outcome(final),
    )


def judge_summary(steps: Sequence[StepView], report: ValidationReport | None) -> JudgeSummary:
    if report is None:
        return JudgeSummary(judged=False, n_steps=len(steps))
    return JudgeSummary(
        judged=True,
        overall_is_sound=report.overall_is_sound,
        n_steps=len(steps),
        sound=sum(1 for s in steps if s.judge_is_sound is True),
        unsound=sum(1 for s in steps if s.judge_is_sound is False),
        undecided=sum(1 for s in steps if s.judge_is_sound is None),
        rationale=report.rationale or "",
    )


def _counted(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def sympy_line(summary: SympySummary) -> str:
    """The CAS's line: reach, then what it decided, then the governing outcome."""
    n = summary.n_steps
    if summary.steps_with_claims == 0:
        return (
            f"SymPy: nessuno degli {n} passi ha prodotto un claim, quindi SymPy non ha "
            "controllato niente."
            if n != 1
            else "SymPy: l'unico passo non ha prodotto un claim, quindi SymPy non ha "
            "controllato niente."
        )
    by = summary.steps_by_outcome
    parts = [
        _counted(by[VerificationOutcome.VERIFIED], "verificato", "verificati"),
        _counted(by[VerificationOutcome.REFUTED], "refutato", "refutati"),
        _counted(by[VerificationOutcome.ABSTAINED], "non deciso", "non decisi"),
        _counted(by[VerificationOutcome.ERROR], "errore", "errori"),
    ]
    derivation = OUTCOME_LABEL[summary.derivation] if summary.derivation else "nessun claim"
    return (
        f"SymPy: ha ricevuto un claim da {summary.steps_with_claims} passi su {n} e ne ha "
        f"deciso {summary.steps_decided} su {n}. Passi con claim: {', '.join(parts)}. "
        f"Esito della derivazione (vince il peggiore): {derivation}."
    )


def judge_line(summary: JudgeSummary) -> str:
    """The judge's line, kept apart from the CAS's: a judgement, not a certification."""
    if not summary.judged:
        return "Giudice: non consultato su questa soluzione."
    overall = {
        True: "la soluzione è corretta",
        False: "la soluzione non è corretta",
        None: "non si è pronunciato sulla soluzione",
    }[summary.overall_is_sound]
    return (
        f"Giudice (LLM): {overall}. Sui {summary.n_steps} passi: "
        f"{_counted(summary.sound, 'corretto', 'corretti')}, "
        f"{_counted(summary.unsound, 'non corretto', 'non corretti')}, "
        f"{summary.undecided} senza verdetto."
    )
