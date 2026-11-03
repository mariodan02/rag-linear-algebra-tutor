"""RQ3 on the course's own material, rather than on an external benchmark.

U-MATH and UGMathBench say whether step-level verification catches what a judge
misses **in general**. This says it for the GAL course, which is the corpus the
system is grounded in and the setting the thesis actually claims something
about. The two are reported separately and are not the same measurement --- see
below, because the difference is easy to lose.

**What "correct" means here, and how it differs from the benchmark harnesses.**
There is no stored reference answer. The GAL exercise book's solutions are
authored LaTeX prose, not a parsed answer field, so nothing plays the role
`ReferenceAnswer` plays for the benchmarks and `verify_answer` is not called. An
item is correct when **the claims of its final step are true** --- true of the
mathematics, checked by the CAS against the problem's own objects, not matched
against a stored string. That is the design D15 already commits to for bases and
solution sets, where comparing against one stored answer would refute correct
work.

So a GAL CAS figure and a U-MATH CAS figure answer different questions: *is the
final claim true* against *does the final claim match the benchmark's answer*.
Both are certifications; they are not interchangeable, and no code here produces
a number spanning them.

**Why this refuses harder than the benchmark harnesses.** A benchmark run
without a curated stratification still reports something worth having --- the
judge-versus-CAS columns need no strata --- so it runs and writes down that no
stratified report exists (D35). Here the evaluation set *is* the experiment: an
unsigned or half-stratified `items.yaml` leaves nothing to report, so
`load_gal_items` raises and the run stops (D30). Different treatment, same rule:
never report a partition nobody curated.

**Where the correctness records are built matters.** They are built inside the
per-item loop, where the real claim ids and per-claim outcomes still exist, and
:func:`~linalg_rag.evaluation.aggregation.solution_correctness` is called with
them. The benchmark harnesses cannot do this --- their result rows keep counts,
not claim ids --- which is why they re-implement the rule instead. This module is
the caller that function was written for and never had.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from pydantic import Field

from linalg_rag.evaluation.aggregation import (
    CorrectnessRecord,
    aggregate_correctness,
    solution_correctness,
)
from linalg_rag.evaluation.benchmarks import (
    failed_generation_spend,
    scored_subset,
    unavailable_judgement,
)
from linalg_rag.evaluation.gal_evalset import load_gal_items
from linalg_rag.experiments.run import RunContext
from linalg_rag.protocols import (
    SolutionGenerator,
    ValidationReport,
    Validator,
    VerificationTool,
)
from linalg_rag.safety import assert_not_versioned
from linalg_rag.types import (
    EvaluationItem,
    FrozenModel,
    Instrument,
    Solution,
    VerifiabilityStratum,
    VerificationOutcome,
    VerificationResult,
    worst_outcome,
)

if TYPE_CHECKING:
    from linalg_rag.manifest import ResultsWriter

__all__ = [
    "GAL_RESULT_COLUMNS",
    "GalEvaluation",
    "GalResult",
    "evaluate_gal",
    "load_problem_text",
    "run_gal_experiment",
    "summarise_gal",
]


class GalClaimRow(FrozenModel):
    """One claim, with what it said and what the CAS answered.

    **`GalResult` counts refutations; this is what lets anyone look at one.**
    RQ3's whole question is the disagreement between the judge and the CAS, and
    a run that records `cas_refuted: 2` without the claims cannot support the
    audit D24 mandates, cannot show an example in the thesis, and cannot tell a
    real catch from a bug in the verifier. The counts were the measurement and
    the evidence was thrown away.

    The expression is the generator's own `CLAIM_JSON`, and `statement` the
    generator's own prose, so nothing here is corpus text --- and `results/` is
    outside version control regardless.
    """

    item_id: str
    step_index: int = Field(ge=0)
    is_final: bool = False
    claim_id: str
    kind: str = ""
    expression: str = ""
    #: The step the claim was formalised FROM. Without it a refutation cannot be
    #: classified: the 2026-09-06 audit of this run's 47 refutations had to infer
    #: three of them from the problem text, because a claim alone does not say
    #: whether the model reasoned wrongly or formalised a right step wrongly.
    #: Those are opposite findings --- one is the result RQ3 reports, the other
    #: is an artefact of the IR --- and keeping the claim without the sentence it
    #: came from left them indistinguishable. D65 said a refutation is kept and
    #: not merely counted; this is what "kept" has to mean.
    statement: str = ""
    outcome: VerificationOutcome | None = None
    abstention_reason: str = ""
    #: The verifier's own sentence. This is the line a human auditor reads first.
    detail: str = ""


GAL_CLAIM_COLUMNS: tuple[str, ...] = tuple(GalClaimRow.model_fields)


class GalStepRow(FrozenModel):
    """One step of one solution, with the judge's verdict on it (D73).

    **A claim row cannot stand in for this**, and the 2026-09-06 audit is what
    showed it. Two gaps, both falling exactly where the judge is the only
    instrument there is:

    * a step that produced **no claim** leaves no claim row, so its text is
      absent from the record entirely. Sixteen of the first run's 312 items
      wrote a whole solution and formalised nothing, and three of the nine
      solutions the judge called unsound are among them --- unauditable, on the
      `not_verifiable` stratum where §2.7.3 says LLM validation and human coding
      are all there is;
    * the judge answers **per step** (`ValidationReport.step_judgements`) and
      only `overall_is_sound` was being kept. "Step 8 does not follow from the
      preceding reasoning" was in the rationale and nowhere in the data.

    D24 mandates a human audit of these verdicts. It cannot be performed against
    a record that holds neither the sentence judged nor the verdict on it.
    """

    item_id: str
    step_index: int = Field(ge=0)
    is_final: bool = False
    #: The generator's own prose, as `GalClaimRow.statement` is. No corpus text.
    statement: str = ""
    #: Zero is the case this row exists for.
    n_claims: int = Field(default=0, ge=0)
    #: The judge's verdict on THIS step. `None` is undecided, never unsound.
    judge_is_sound: bool | None = None
    judge_rationale: str = ""


GAL_STEP_COLUMNS: tuple[str, ...] = tuple(GalStepRow.model_fields)


class GalResult(FrozenModel):
    """One GAL item's outcome under both instruments.

    The stratum travels on the row because it is a property of the *item*, fixed
    at curation time: reading it back from a results file must not require
    re-opening the evaluation set, which is how a stratum and a number drift
    apart.
    """

    item_id: str
    stratum: VerifiabilityStratum
    topic: str = ""
    solution_id: str = ""
    n_steps: int = Field(default=0, ge=0)
    n_claims: int = Field(default=0, ge=0)
    #: Claims the verifier returned no result for, counted rather than dropped.
    #: They are recorded as ERROR so they cannot be absent from the worst-outcome
    #: rule, and counted here so the fault is visible instead of only being
    #: survived.
    n_claims_unanswered: int = Field(default=0, ge=0)

    cas_verified: int = Field(default=0, ge=0)
    cas_refuted: int = Field(default=0, ge=0)
    cas_abstained: int = Field(default=0, ge=0)
    cas_error: int = Field(default=0, ge=0)

    #: Worst outcome over the *final* step's claims: whether the answer is true.
    answer_outcome: VerificationOutcome | None = None
    #: Worst outcome over every claim: whether the derivation holds (D21).
    derivation_outcome: VerificationOutcome | None = None

    judge_sound: bool | None = None
    judge_rationale: str | None = None
    #: What the judgement cost. The backend measures both, `ValidationReport`
    #: carries them, and until now the row dropped them --- so the judge's spend
    #: existed in memory and in no file anyone could read. RQ2 asks what a
    #: configuration costs; a cost that never reaches an output cannot answer it.
    judge_prompt_tokens: int | None = Field(default=None, ge=0)
    judge_completion_tokens: int | None = Field(default=None, ge=0)
    judge_latency_ms: float | None = Field(default=None, ge=0.0)
    #: The judge's reply verbatim when it was refused as malformed
    #: (`ValidationReport.raw_reply`); empty otherwise. Model output, never
    #: corpus text.
    judge_raw_reply: str | None = None
    #: The generator's spend, beside the judge's. `latency_ms` below is the
    #: generator's wall-clock; these are its tokens over every call (phase A and
    #: one phase B per step). `None` is unknown, never zero (D7).
    generator_prompt_tokens: int | None = Field(default=None, ge=0)
    generator_completion_tokens: int | None = Field(default=None, ge=0)

    #: How many results the reference solution cites (D31). Not a score --- it is
    #: the ground truth the generated side will be measured against once
    #: invocation extraction exists, carried here so a run records what was
    #: available to it.
    n_syllabus_refs: int = Field(default=0, ge=0)

    generator_model: str | None = None
    verifier_impl: str | None = None
    judge_model: str | None = None
    latency_ms: float | None = None
    error: str | None = None


GAL_RESULT_COLUMNS: tuple[str, ...] = tuple(GalResult.model_fields)


#: Everything scoring one item produces. Named because it is four things now:
#: the result row, the two correctness records, the per-claim evidence (D65) and
#: the per-step evidence (D73). Spelled out at each site it no longer fits a line.
ItemOutputs = tuple[GalResult, list[CorrectnessRecord], list[GalClaimRow], list[GalStepRow]]


class GalEvaluation(FrozenModel):
    """Both products of a run, returned together.

    Separate calls would mean rebuilding the per-claim outcomes from the result
    rows, and those rows keep counts rather than claim ids --- so the rebuild
    would have to invent identifiers to satisfy a signature. Returning both is
    what keeps `solution_correctness` reading the real thing.
    """

    results: tuple[GalResult, ...]
    records: tuple[CorrectnessRecord, ...]
    #: One row per claim (D65): what was asserted and what the CAS answered.
    claim_rows: tuple[GalClaimRow, ...] = ()
    #: One row per STEP (D73): the sentence, and the judge's verdict on it.
    #: Covers the steps that produced no claim, which no claim row can.
    step_rows: tuple[GalStepRow, ...] = ()


#: Carried on every GAL CAS record, because the column name is the same as the
#: benchmark harnesses' and the measurement is not. Without it a reader lines up
#: two "cas" accuracies that answer different questions.
CAS_SCOPE_NOTE = (
    "correct means the final step's claims are true of the mathematics, checked against "
    "the problem's own objects. The GAL evaluation set stores no parsed reference "
    "answer, so this is not a match against a stored answer as it is on the external "
    "benchmarks."
)

#: The same asymmetry the benchmark harnesses record, for the same reason.
JUDGE_SCOPE_NOTE = (
    "the judge scores the soundness of the whole solution; the CAS row on the same item "
    "scores the final step's claims (D21). The two are not the same question and their "
    "difference is not a disagreement rate."
)


def load_problem_text(item: EvaluationItem, content_root: Path) -> str:
    """Read an item's problem statement from outside version control.

    `ContentRef.resolve` refuses a content root that git tracks, so pointing a
    run at a versioned directory fails here rather than one ``git add`` later.
    """
    return item.problem_ref.resolve(content_root).read_text(encoding="utf-8")


def _read_checkpoint(
    path: Path | None,
) -> dict[str, ItemOutputs]:
    """Items already scored by an earlier attempt at the same work.

    A line that will not parse is **dropped rather than raising**: a checkpoint
    is a recovery aid, and a run that refuses to start because its own crash
    truncated the last line would defeat the point. The item is simply scored
    again.

    **An item the endpoint never answered is not "already scored" either** (D69).
    The
    first full GAL run lost `gal-p009-b` to a 120 s timeout at item 9 of 312,
    and the honest bookkeeping around it was already right --- `_not_scored`
    records it `correct=None` and `summarise_gal` counts it outside every rate
    (D2). What was wrong is that it was *unrecoverable*: the checkpoint said
    done, so no resume would ever ask again, and re-asking meant discarding the
    whole run. Network noise is not a verdict, so it does not get to shrink a
    312-item denominator permanently. A retry appends a second line for the same
    item and the later one wins, so a run that eventually succeeds leaves the
    right answer behind; one that keeps failing costs one timeout per resume and
    still terminates.
    """
    done: dict[str, ItemOutputs] = {}
    if path is None or not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            result = GalResult.model_validate(payload["result"])
            records = [CorrectnessRecord.model_validate(r) for r in payload["records"]]
            rows = [GalClaimRow.model_validate(r) for r in payload.get("claims", [])]
            steps = [GalStepRow.model_validate(r) for r in payload.get("steps", [])]
        except Exception:
            continue
        if result.error:
            # Unreachable, not decided: leave it out so a resume asks again.
            # Never *remove* a result already read: a decided outcome outranks
            # an error line for the same item whichever order they arrive in.
            continue
        done[result.item_id] = (result, records, rows, steps)
    return done


def evaluate_gal(
    items: Sequence[EvaluationItem],
    generator: SolutionGenerator,
    verifier: VerificationTool,
    validator: Validator,
    *,
    content_root: Path,
    writer: ResultsWriter | None = None,
    checkpoint: Path | None = None,
) -> GalEvaluation:
    """Solve each item, then check it twice: by the CAS and by the judge.

    **Each item is persisted as it finishes** when a `checkpoint` is given. A
    full GAL run is ~23 hours over ~3,400 network calls, so an interruption at
    item 300 used to discard 300 items of work --- and the endpoint's own error
    log shows it does drop requests under load. On restart the scored items are
    read back and not re-asked, which is safe because the work is deterministic
    in the only sense that matters here: the same item under the same config
    hash is the same question.
    """
    done = _read_checkpoint(checkpoint)
    results: list[GalResult] = []
    records: list[CorrectnessRecord] = []
    claim_rows: list[GalClaimRow] = []
    step_rows: list[GalStepRow] = []
    for item in items:
        if item.item_id in done:
            result, item_records, item_claims, item_steps = done[item.item_id]
        else:
            result, item_records, item_claims, item_steps = _evaluate_item(
                item, generator, verifier, validator, content_root=content_root
            )
            if checkpoint is not None:
                # Appended and flushed before the next call goes out: a line
                # written after the crash it was meant to survive is no line.
                with checkpoint.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "result": result.model_dump(mode="json"),
                                "records": [r.model_dump(mode="json") for r in item_records],
                                "claims": [r.model_dump(mode="json") for r in item_claims],
                                "steps": [r.model_dump(mode="json") for r in item_steps],
                            }
                        )
                        + "\n"
                    )
                    handle.flush()
        results.append(result)
        records.extend(item_records)
        claim_rows.extend(item_claims)
        step_rows.extend(item_steps)

    evaluation = GalEvaluation(
        results=tuple(results),
        records=tuple(records),
        claim_rows=tuple(claim_rows),
        step_rows=tuple(step_rows),
    )
    if writer is not None:
        writer.write_csv("results_gal.csv", results, GAL_RESULT_COLUMNS)
        writer.write_csv("correctness_gal.csv", records, tuple(CorrectnessRecord.model_fields))
        # The evidence behind every count above (D65).
        writer.write_csv("claims_gal.csv", claim_rows, GAL_CLAIM_COLUMNS)
        # The steps themselves, judged (D73). The only record of a solution that
        # formalised nothing --- which is where the judge stands alone.
        writer.write_csv("steps_gal.csv", step_rows, GAL_STEP_COLUMNS)
    return evaluation


def _not_scored(
    item: EvaluationItem,
    reason: str,
    spend: tuple[int | None, int | None, float | None] = (None, None, None),
) -> ItemOutputs:
    """An item that produced no solution: undecided under both instruments.

    Not incorrect. Nothing was generated, so nothing was wrong, and charging an
    infrastructure failure to the system's accuracy is the same error as folding
    an abstention into it (D2). **Not free either**: what the failed generation
    had spent is recorded, so an arm that fails more does not look cheaper.
    """
    prompt, completion, latency = spend
    result = GalResult(
        item_id=item.item_id,
        stratum=item.stratum,
        topic=item.topic,
        n_syllabus_refs=len(item.syllabus_refs),
        error=reason,
        latency_ms=latency,
        generator_prompt_tokens=prompt,
        generator_completion_tokens=completion,
    )
    records = [
        CorrectnessRecord(
            item_id=item.item_id,
            stratum=item.stratum,
            instrument=instrument,
            correct=None,
            derivation=None,
            note=f"not scored: {reason}",
        )
        for instrument in (Instrument.CAS, Instrument.LLM_JUDGE)
    ]
    return result, records, [], []


#: Public for RQ2's runner, whose loop owns the solve step and so records an
#: item that never produced a solution the same way this harness does (D118).
not_scored = _not_scored


class Verified(NamedTuple):
    """One solution's claims, as the harness needs them: keyed, selected, counted."""

    outcomes: dict[str, VerificationOutcome]
    final_claim_ids: list[str]
    unanswered: int
    #: One row per claim, so a refutation can be looked at and not merely counted.
    claim_rows: list[GalClaimRow]
    #: Which instrument answered. It travels WITH the verdicts because the result
    #: row names it, and scoring is now separate from asking (D118): a name taken
    #: from whatever verifier the scorer happens to hold could attribute these
    #: answers to an instrument that did not give them.
    verifier_impl: str


def verify_solution(solution: Solution, verifier: VerificationTool) -> Verified:
    """Ask the CAS about every claim of every step, then collate the answers.

    Split from :func:`collate_verdicts` for RQ2 (D118): the loop has already
    asked the verifier --- its answers are the signal it regenerated on --- and
    scoring an attempt must report *those* answers rather than a second reading.
    The CAS is deterministic except in one respect that matters here, its ten
    second budget (D34): a claim near the limit can be ABSTAINED once and decided
    the next time, and the two readings would then disagree about a run nobody
    re-ran.

    Keyed by step index rather than flattened, because that is how the verifier
    is asked --- one call per step --- and a flat mapping would let a result
    returned for one step answer for a claim in another.
    """
    per_step = {
        step.step_index: tuple(verifier.verify_step(step)) for step in solution.steps if step.claims
    }
    return collate_verdicts(solution, per_step, verifier_impl=type(verifier).__name__)


def collate_verdicts(
    solution: Solution,
    per_step: Mapping[int, Sequence[VerificationResult]],
    *,
    verifier_impl: str,
) -> Verified:
    """Every claim's outcome, the final step's ids, and the claims left unanswered.

    `verify_step` promises one result per claim, and a claim that got none used
    to be dropped here --- filtered out of `final_claim_ids` and absent from
    `outcomes`. The answer outcome was then the worst over whatever *did* come
    back, so two verified claims out of three certified the answer while a third
    was never decided. That is the rule D3 exists to forbid, arriving through a
    gap rather than through the rule.

    ERROR rather than ABSTAINED, and the distinction is the point: ABSTAINED says
    the CAS looked and could not decide; this says it returned nothing at all,
    which is a fault in the instrument. Under D3 either would stop a VERIFIED,
    but only ERROR says which happened. Unreachable with `SympyVerifier`, which
    returns one result per claim; kept because the cost of the gap is a
    reliability figure that is too high.
    """
    outcomes: dict[str, VerificationOutcome] = {}
    final_claim_ids: list[str] = []
    rows: list[GalClaimRow] = []
    unanswered = 0
    for step in solution.steps:
        if step.claims:
            verdicts = {v.claim_id: v for v in per_step.get(step.step_index, ())}
            for claim_id, verdict in verdicts.items():
                outcomes[claim_id] = verdict.outcome
            for claim in step.claims:
                answered = verdicts.get(claim.claim_id)
                if answered is None:
                    outcomes[claim.claim_id] = VerificationOutcome.ERROR
                    unanswered += 1
                rows.append(
                    GalClaimRow(
                        item_id=solution.item_id,
                        step_index=step.step_index,
                        is_final=step.is_final,
                        claim_id=claim.claim_id,
                        kind=claim.kind.value,
                        expression=claim.expression,
                        statement=step.statement,
                        outcome=(
                            answered.outcome if answered is not None else VerificationOutcome.ERROR
                        ),
                        abstention_reason=(
                            answered.abstention_reason.value
                            if answered is not None and answered.abstention_reason is not None
                            else ""
                        ),
                        detail=(
                            (answered.detail or "")
                            if answered is not None
                            else "the verifier returned no result for this claim"
                        ),
                    )
                )
        if step.is_final:
            final_claim_ids.extend(claim.claim_id for claim in step.claims)
    return Verified(outcomes, final_claim_ids, unanswered, rows, verifier_impl)


def _evaluate_item(
    item: EvaluationItem,
    generator: SolutionGenerator,
    verifier: VerificationTool,
    validator: Validator,
    *,
    content_root: Path,
) -> ItemOutputs:
    try:
        problem = load_problem_text(item, content_root)
    except OSError as exc:
        # The text lives outside git by design, so a missing file is a fact
        # about this machine, not a result. Recorded per item rather than
        # raised: one unreadable item must not end a run over the other 492.
        return _not_scored(item, f"problem text unreadable: {exc}")

    try:
        # Left unset on purpose. A GAL item IS one sub-question --- the builder
        # splits a problem's lettered parts into separate items (D30) --- and
        # the set keeps no parsed reference to count against anyway (D36).
        solution = generator.solve(problem, item_id=item.item_id)
    except Exception as exc:
        return _not_scored(item, f"{type(exc).__name__}: {exc}", failed_generation_spend(exc))

    return score_solution(
        item, solution, verify_solution(solution, verifier), validator, problem=problem
    )


def score_solution(
    item: EvaluationItem,
    solution: Solution,
    verified: Verified,
    validator: Validator,
    *,
    problem: str,
) -> ItemOutputs:
    """One solved item's rows and records, from verdicts already taken.

    Everything after the CAS, and nothing before it: the judge, the per-claim and
    per-step rows, and the two `CorrectnessRecord`s. `_evaluate_item` calls it
    after solving and verifying; RQ2's runner calls it on **every attempt** of
    one loop (D117, D118), which is the reason it takes the verdicts instead of
    the verifier --- an attempt is scored on the answers the loop acted on.
    """
    outcomes, final_claim_ids, unanswered, claim_rows, verifier_impl = verified

    # Guarded for the same reason as the benchmark harness: one unreachable
    # judge must cost one item's judgement, not the run.
    try:
        report = validator.validate(item, solution, problem=problem)
    except Exception as exc:
        report = unavailable_judgement(item, solution, f"{type(exc).__name__}: {exc}")
    counts = _counts(outcomes)

    judged = {j.step_index: j for j in report.step_judgements}
    claims_per_step = Counter(row.step_index for row in claim_rows)
    step_rows = [
        GalStepRow(
            item_id=item.item_id,
            step_index=step.step_index,
            is_final=step.is_final,
            statement=step.statement,
            n_claims=claims_per_step.get(step.step_index, 0),
            judge_is_sound=judged[step.step_index].is_sound if step.step_index in judged else None,
            judge_rationale=(
                (judged[step.step_index].rationale or "") if step.step_index in judged else ""
            ),
        )
        for step in solution.steps
    ]

    result = GalResult(
        item_id=item.item_id,
        stratum=item.stratum,
        topic=item.topic,
        n_syllabus_refs=len(item.syllabus_refs),
        solution_id=solution.solution_id,
        n_steps=len(solution.steps),
        n_claims=len(outcomes),
        n_claims_unanswered=unanswered,
        cas_verified=counts[VerificationOutcome.VERIFIED],
        cas_refuted=counts[VerificationOutcome.REFUTED],
        cas_abstained=counts[VerificationOutcome.ABSTAINED],
        cas_error=counts[VerificationOutcome.ERROR],
        answer_outcome=worst_outcome([outcomes[cid] for cid in final_claim_ids]),
        derivation_outcome=worst_outcome(list(outcomes.values())),
        judge_sound=report.overall_is_sound,
        judge_rationale=report.rationale,
        judge_prompt_tokens=report.usage.prompt_tokens,
        judge_completion_tokens=report.usage.completion_tokens,
        judge_latency_ms=report.latency_ms,
        judge_raw_reply=report.raw_reply,
        generator_model=solution.provenance.model_id,
        verifier_impl=verifier_impl,
        judge_model=report.provenance.model_id,
        latency_ms=solution.latency_ms,
        generator_prompt_tokens=solution.prompt_tokens,
        generator_completion_tokens=solution.completion_tokens,
    )

    if not outcomes:
        # `solution_correctness` refuses an item with nothing to check, and it is
        # right to: an item the CAS never saw has no CAS correctness. The judge
        # still has a verdict, so only the CAS row becomes an explicit blank.
        cas = CorrectnessRecord(
            item_id=item.item_id,
            stratum=item.stratum,
            instrument=Instrument.CAS,
            correct=None,
            derivation=None,
            note="the solution stated no formal claim, so the CAS was never asked anything",
        )
    else:
        scored = solution_correctness(
            item.item_id,
            item.stratum,
            outcomes,
            final_claim_ids=final_claim_ids,
            instrument=Instrument.CAS,
        )
        cas = scored.model_copy(
            update={"note": f"{scored.note}. {CAS_SCOPE_NOTE}" if scored.note else CAS_SCOPE_NOTE}
        )

    judge = CorrectnessRecord(
        item_id=item.item_id,
        stratum=item.stratum,
        instrument=Instrument.LLM_JUDGE,
        correct=report.overall_is_sound,
        derivation=None,
        note=JUDGE_SCOPE_NOTE,
    )
    return result, [cas, judge], claim_rows, step_rows


def apply_judgement(outputs: ItemOutputs, report: ValidationReport) -> ItemOutputs:
    """``outputs`` as `score_solution` would have written them with ``report`` as the judge's.

    Only what the judge decides moves: the result's `judge_*` fields, the
    LLM_JUDGE record's verdict and each step's judgement. The claims, the CAS
    record and every CAS count are returned untouched, so a solution judged
    again keeps the verifier's reading exactly (D136). A test holds this equal
    to scoring the same solution with ``report`` from the start.
    """
    result, records, claims, steps = outputs
    judged = {j.step_index: j for j in report.step_judgements}
    return (
        result.model_copy(
            update={
                "judge_sound": report.overall_is_sound,
                "judge_rationale": report.rationale,
                "judge_prompt_tokens": report.usage.prompt_tokens,
                "judge_completion_tokens": report.usage.completion_tokens,
                "judge_latency_ms": report.latency_ms,
                "judge_raw_reply": report.raw_reply,
                "judge_model": report.provenance.model_id,
            }
        ),
        [
            r.model_copy(update={"correct": report.overall_is_sound})
            if r.instrument is Instrument.LLM_JUDGE
            else r
            for r in records
        ],
        list(claims),
        [
            row.model_copy(
                update={
                    "judge_is_sound": judged[row.step_index].is_sound
                    if row.step_index in judged
                    else None,
                    "judge_rationale": (judged[row.step_index].rationale or "")
                    if row.step_index in judged
                    else "",
                }
            )
            for row in steps
        ],
    )


def _counts(outcomes: Mapping[str, VerificationOutcome]) -> dict[VerificationOutcome, int]:
    counts = dict.fromkeys(VerificationOutcome, 0)
    for outcome in outcomes.values():
        counts[outcome] += 1
    return counts


def summarise_gal(results: Sequence[GalResult]) -> dict[str, object]:
    """Counts only, and per stratum.

    No accuracy: that is the report's job, and computing one here would produce a
    figure spanning three strata --- which is what `StratifiedCorrectnessReport`
    refuses to compute and what a summary helper could quietly restore.
    """
    strata = sorted({r.stratum for r in results}, key=lambda s: s.value)
    return {
        "n_items": len(results),
        "n_items_not_scored": sum(1 for r in results if r.error),
        "items_by_stratum": {
            stratum.value: sum(1 for r in results if r.stratum is stratum) for stratum in strata
        },
        "n_claims_unanswered": sum(r.n_claims_unanswered for r in results),
        "cas_claim_outcomes": {
            "verified": sum(r.cas_verified for r in results),
            "refuted": sum(r.cas_refuted for r in results),
            "abstained": sum(r.cas_abstained for r in results),
            "error": sum(r.cas_error for r in results),
        },
        "n_items_with_syllabus_refs": sum(1 for r in results if r.n_syllabus_refs),
    }


def run_gal_experiment(context: RunContext) -> None:
    """Driver: RQ3 over the course evaluation set.

    Reads `extras.gal_items`. Called by `run_rq3` when configured, not registered
    separately --- one procedure per research question, and `register_experiment`
    refuses a duplicate.
    """
    items_path = Path(str(context.config.extras.get("gal_items", "")))
    if not items_path.is_file():
        raise FileNotFoundError(
            f"extras.gal_items does not point at a file: {items_path!r}. "
            "Run scripts/build_gal_evalset.py first."
        )
    content_root = Path(context.config.paths.content_root)

    # Raises on an unsigned or half-stratified set (D30). That is the intended
    # end of the run: unlike a benchmark, this evaluation set *is* the
    # experiment, and there is nothing left to report without it.
    items, scope = scored_subset(load_gal_items(items_path), context)

    # Keyed by the config hash and living outside the run directory on purpose:
    # a resumed attempt gets a new run id, so a checkpoint inside the run would
    # never be found by the run that needs it. The hash is what makes reuse
    # legitimate --- a different configuration is different work and gets a
    # different file (D64).
    checkpoint = (
        Path(context.config.paths.output_root)
        / context.config.experiment_id
        / f".checkpoint-{context.config.config_hash()[:16]}.jsonl"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    assert_not_versioned(checkpoint, reason="GAL run checkpoint")
    resumed = len(_read_checkpoint(checkpoint))
    scope = {**scope, "resumed_from_checkpoint": resumed, "checkpoint": str(checkpoint)}

    evaluation = evaluate_gal(
        items,
        generator=context.components["agent"],
        verifier=context.components["verifier"],
        validator=context.components["validator"],
        content_root=content_root,
        writer=context.writer,
        checkpoint=checkpoint,
    )
    context.writer.write_json(
        "summary_gal.json", summarise_gal(list(evaluation.results)) | {"scope": scope}
    )
    context.writer.write_json(
        "correctness_gal.json",
        {
            "eval_set": str(items_path),
            "scope": scope,
            "report": aggregate_correctness(list(evaluation.records)).as_rows()
            if evaluation.records
            else None,
            "reason": None if evaluation.records else "the evaluation set scored no items",
        },
    )
