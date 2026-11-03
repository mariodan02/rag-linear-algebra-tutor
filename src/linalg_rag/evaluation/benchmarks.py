"""Evaluation harnesses for the two external benchmarks.

**U-MATH (double validation).** Each solution is judged twice, independently: by
an LLM judge and by the CAS. The measurement is the *disagreement*, because RQ3
asks whether step-level symbolic verification catches errors LLM validation
misses. The interesting cell is :attr:`DoubleVerdict.JUDGE_FALSE_POSITIVE` ---
the judge called a derivation sound and the CAS refuted it.

**UGMathBench (variant consistency).** Each item ships three rephrased variants
with matching answers. Solving one is compatible with pattern-matching a
memorised text; solving all three is not. *Effective accuracy* counts an item
only when every variant is verified.

Three rules this module enforces, all of them consequences of the project's own
methodology rather than preferences:

1. **Undecided is never folded into wrong.** A CAS abstention is not evidence of
   an error. ``correct`` is ``bool | None`` everywhere, and an item with any
   abstained variant is ``None``, not ``False``.
2. **Nothing is scored that cannot be scored.** U-MATH items with an image are
   excluded and *counted*, because a text-only pipeline silently failing them
   would corrupt the denominator.
3. **Judge and CAS outcomes are never averaged together.** They are different
   instruments; they are recorded in separate columns and compared, never
   combined into one accuracy.

The agent, the CAS verifier and the judge are injected through the protocols in
:mod:`linalg_rag.protocols`. This module contains no model, no CAS and no
prompt: it is the harness they plug into.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeVar

from pydantic import Field

from linalg_rag.config import describe_component
from linalg_rag.evaluation.aggregation import CorrectnessRecord, aggregate_correctness
from linalg_rag.evaluation.strata import (
    UnstratifiedItemError,
    collapse_to_item,
    load_stratification,
    require_stratum,
)
from linalg_rag.experiments.run import RunContext, register_experiment
from linalg_rag.protocols import (
    SolutionGenerator,
    StepJudgement,
    ValidationReport,
    Validator,
    VerificationTool,
)
from linalg_rag.safety import assert_not_versioned
from linalg_rag.types import (
    ContentRef,
    EvaluationItem,
    FrozenModel,
    Instrument,
    Solution,
    SolutionStep,
    VerifiabilityStratum,
    VerificationOutcome,
    VerificationResult,
    worst_outcome,
)
from linalg_rag.verification.reference import (
    MismatchedAnswerListsError,
    ReferenceAnswer,
    adapt_ugmath,
    adapt_umath,
)

if TYPE_CHECKING:
    from linalg_rag.manifest import ResultsWriter

__all__ = [
    "BENCHMARK_CLAIM_COLUMNS",
    "UGMATH_RESULT_COLUMNS",
    "UMATH_RESULT_COLUMNS",
    "BenchmarkClaimRow",
    "DoubleVerdict",
    "UGMathItem",
    "UGMathResult",
    "UGMathVariant",
    "UMathItem",
    "UMathResult",
    "evaluate_ugmath",
    "evaluate_umath",
    "item_limit",
    "load_ugmath",
    "load_umath",
    "scored_subset",
    "ugmath_correctness_records",
    "umath_correctness_records",
    "unavailable_judgement",
]

VARIANTS: tuple[int, ...] = (1, 2, 3)

_T = TypeVar("_T")


class MalformedBenchmarkError(ValueError):
    """Raised when a prepared CSV cannot be read back faithfully."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _decode_list_cell(raw: str, *, column: str, row_id: str) -> tuple[str, ...]:
    """Decode a JSON-encoded list cell written by ``scripts/prepare_datasets.py``.

    Refuses the numpy-repr form (``"['=' '-6']"``) rather than parsing it. That
    string is *valid Python* --- and evaluates to ``['=-6']``, one element
    instead of two, because adjacent string literals concatenate. It fails
    silently, so it has to be rejected explicitly here or every sub-answer count
    downstream is quietly wrong.
    """
    text = (raw or "").strip()
    if not text:
        return ()
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        hint = ""
        if text.startswith("[") and "'" in text and "," not in text:
            hint = (
                " This looks like a numpy repr, not JSON. Regenerate the CSV with "
                "scripts/prepare_datasets.py --force: parsing it would silently "
                "merge adjacent values into one."
            )
        raise MalformedBenchmarkError(
            f"{column} of item {row_id!r} is not JSON: {text[:60]!r}.{hint}"
        ) from exc

    if not isinstance(decoded, list):
        raise MalformedBenchmarkError(f"{column} of item {row_id!r} is not a list")
    return tuple(
        json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v) for v in decoded
    )


def _is_true(raw: str) -> bool:
    return str(raw).strip().lower() in {"true", "1", "yes"}


class UMathItem(FrozenModel):
    """One U-MATH problem. Open-ended answer, no per-part type information."""

    item_id: str
    problem: str
    golden_answer: str
    subject: str
    has_image: bool = False

    @property
    def references(self) -> tuple[ReferenceAnswer, ...]:
        """The golden answer segmented and routed.

        A property rather than a field: routing is a *reading* of the CSV, and
        computing it at load time would make a change to the routing rules
        require re-loading rather than re-running.
        """
        return adapt_umath(self.golden_answer)


class UGMathVariant(FrozenModel):
    """One of the three rephrasings of a UGMathBench item.

    ``answers`` and ``answer_types`` are **documented** as parallel --- one type
    per sub-answer --- and the export violates it for one item, in all three of
    its variants. So the invariant is exposed rather than assumed: see
    :attr:`answers_are_parallel`, and :attr:`references`, which refuses instead
    of zipping.
    """

    variant: int = Field(ge=1)
    problem: str
    answers: tuple[str, ...] = ()
    answer_types: tuple[str, ...] = ()

    @property
    def n_sub_answers(self) -> int:
        return len(self.answers)

    @property
    def answers_are_parallel(self) -> bool:
        """Whether this variant can be routed at all.

        Checked by the harness before :attr:`references`, so a malformed item is
        recorded as undecided *with its reason* instead of ending the run. One
        bad item out of several hundred must not block the experiment, and it
        must not vanish either --- the same treatment the image-carrying U-MATH
        items get.
        """
        return len(self.answers) == len(self.answer_types)

    @property
    def references(self) -> tuple[ReferenceAnswer, ...]:
        """The sub-answers routed by their declared type.

        Raises :class:`MismatchedAnswerListsError` when the lists are not
        parallel; guard with :attr:`answers_are_parallel`.
        """
        return adapt_ugmath(self.answers, self.answer_types)


class UGMathItem(FrozenModel):
    """One UGMathBench item: the same question in three rephrasings."""

    item_id: str
    topic: str
    subtopic: str | None = None
    level: str | None = None
    #: At least one, and the bound is not decoration. A row whose three variant
    #: problems are all empty produced an item with no variants, which
    #: `evaluate_ugmath` then scored `effective_accuracy=False`: a data defect
    #: reported as the system failing a question it was never asked. Such a row
    #: is an exclusion (`ugmath_exclusions`), never a result.
    variants: tuple[UGMathVariant, ...] = Field(min_length=1)


def load_umath(path: str | Path, *, include_image_items: bool = False) -> list[UMathItem]:
    """Load the prepared U-MATH CSV.

    ``include_image_items`` defaults to False (D8): those items reference an image
    and are not answerable from text alone. They are dropped here and their count
    is recorded by :func:`evaluate_umath`, so the exclusion appears in the results
    rather than only in someone's memory.
    """
    items: list[UMathItem] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            has_image = _is_true(row.get("has_image", ""))
            if has_image and not include_image_items:
                continue
            items.append(
                UMathItem(
                    item_id=row["uuid"],
                    problem=row["problem_statement"],
                    golden_answer=row.get("golden_answer", ""),
                    subject=row.get("subject", ""),
                    has_image=has_image,
                )
            )
    return items


def count_image_items(path: str | Path) -> int:
    """How many U-MATH rows carry an image, for the excluded-items count."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return sum(1 for row in csv.DictReader(handle) if _is_true(row.get("has_image", "")))


#: The sentinel UGMathBench writes where it has no reference answer. Detected
#: rather than listed: it is the benchmark stating, in the data, that nothing was
#: recorded for that sub-answer --- so an item carrying it has no reference for
#: either instrument to work against. Scoring one would put a row in a
#: correctness table whose denominator nothing can justify.
NO_REFERENCE_SENTINEL = "No correct answer specified"

#: Items excluded for a reason no field in the file states, so they are named
#: here with it. Kept deliberately short: an exclusion list is a place where a
#: run can quietly stop covering its benchmark, and every entry has to survive
#: being read aloud.
DECLARED_UGMATH_EXCLUSIONS: Mapping[str, str] = MappingProxyType(
    {
        "Linear_algebra_0197": (
            "a cipher-decoding exercise: the reference answer is the word "
            "'decals'. Exact string match over natural language, no mathematics "
            "--- the CAS has nothing to decide and the judge has no derivation to "
            "assess, so the item measures neither instrument."
        ),
    }
)


def ugmath_exclusions(path: str | Path) -> dict[str, str]:
    """Which items :func:`load_ugmath` drops, and why --- one reason per item.

    Returned rather than logged so a run can record the exclusion alongside its
    results, the way `count_image_items` does for U-MATH (D8). An exclusion that
    lives only in this module is an exclusion a reader of the results cannot see.
    """
    reasons = dict(DECLARED_UGMATH_EXCLUSIONS)
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["id"] in reasons:
                continue
            if any(NO_REFERENCE_SENTINEL in row.get(f"answer_v{n}", "") for n in VARIANTS):
                reasons[row["id"]] = (
                    f"the benchmark ships {NO_REFERENCE_SENTINEL!r} in place of a "
                    "reference answer, so there is nothing to certify or judge against."
                )
            elif not any(row.get(f"problem_v{n}") for n in VARIANTS):
                # No variant carries a problem statement. Nothing to solve, so
                # nothing to score --- and scoring it anyway is what happened
                # before: the item reached `evaluate_ugmath` with no variants and
                # came out `effective_accuracy=False`, dragging a data defect
                # into the reported accuracy. Zero rows in the shipped export are
                # like this; the export is regenerable and has been regenerated
                # once already.
                reasons[row["id"]] = (
                    "no variant carries a problem statement, so there is nothing to "
                    "solve; an item with no variants is a defect in the export, not a "
                    "question the system got wrong."
                )
    return reasons


def load_ugmath(path: str | Path, *, include_unreferenced: bool = False) -> list[UGMathItem]:
    """Load the prepared UGMathBench CSV, decoding the JSON list columns.

    ``include_unreferenced`` defaults to False: items with no usable reference
    answer are dropped, and :func:`ugmath_exclusions` says which and why. The
    shape is U-MATH's image exclusion (D8) rather than a new mechanism --- drop at
    load, report the count, and leave a flag for anyone who wants to look at what
    was dropped.

    Excluding is the honest treatment and stratifying was not. Such an item
    cannot be scored by the CAS, cannot be judged, and cannot be coded by a
    human; filing it under `not_verifiable` would put it in the stratum reserved
    for material the instruments genuinely cannot reach, next to real proofs,
    and inflate that stratum with a data defect.

    **A variant with no reference answers is dropped too, and by the same
    argument** (D88). Exactly one exists in the shipped export ---
    `Linear_algebra_0306` variant 3, whose problem column reads *"Problem 1 2.
    ERROR caught by Translator while processing this problem"* and whose answer
    list is empty --- and re-running it would change nothing, because the defect
    is in the benchmark's own row. It used to survive the `problem_v{n}`
    non-empty test (an error message is a non-empty string), be sent to the
    model, come back UNDECIDED, and make its item's `effective_accuracy` `None`
    forever: a data defect deciding a reported figure. The other two variants of
    that item are ordinary null-space problems and stay.
    """
    dropped = {} if include_unreferenced else ugmath_exclusions(path)
    items: list[UGMathItem] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            item_id = row["id"]
            if item_id in dropped:
                continue
            variants = tuple(
                UGMathVariant(
                    variant=n,
                    problem=row[f"problem_v{n}"],
                    answers=_decode_list_cell(
                        row.get(f"answer_v{n}", ""), column=f"answer_v{n}", row_id=item_id
                    ),
                    answer_types=_decode_list_cell(
                        row.get(f"answer_type_v{n}", ""),
                        column=f"answer_type_v{n}",
                        row_id=item_id,
                    ),
                )
                for n in VARIANTS
                if row.get(f"problem_v{n}")
                and _decode_list_cell(
                    row.get(f"answer_v{n}", ""), column=f"answer_v{n}", row_id=item_id
                )
            )
            items.append(
                UGMathItem(
                    item_id=item_id,
                    topic=row.get("topic", ""),
                    subtopic=row.get("subtopic") or None,
                    level=row.get("level") or None,
                    variants=variants,
                )
            )
    return items


# ---------------------------------------------------------------------------
# Phase 2 --- U-MATH double validation (RQ3)
# ---------------------------------------------------------------------------


class DoubleVerdict(StrEnum):
    """How the LLM judge and the CAS compared on one step.

    ``JUDGE_FALSE_POSITIVE`` is the cell RQ3 turns on: the judge accepted a
    derivation the CAS refuted. ``OUTSIDE_SYMBOLIC_REACH`` is the other half of
    the research question --- the CAS could not decide, so the judge is the only
    instrument available and its verdict cannot be audited against anything.
    """

    AGREE_SOUND = "agree_sound"
    AGREE_UNSOUND = "agree_unsound"
    JUDGE_FALSE_POSITIVE = "judge_false_positive"
    JUDGE_FALSE_NEGATIVE = "judge_false_negative"
    OUTSIDE_SYMBOLIC_REACH = "outside_symbolic_reach"
    UNDECIDED = "undecided"


def compare_verdicts(
    judge_says_sound: bool | None,
    cas_outcome: VerificationOutcome | None,
) -> DoubleVerdict:
    """Combine the two instruments' verdicts without averaging them.

    Order of the checks matters: an abstained or absent CAS result is reported as
    ``OUTSIDE_SYMBOLIC_REACH`` *before* anything is concluded about the judge,
    because the judge cannot be scored against an instrument that did not decide.
    """
    if cas_outcome in (None, VerificationOutcome.ABSTAINED, VerificationOutcome.ERROR):
        return DoubleVerdict.OUTSIDE_SYMBOLIC_REACH
    if judge_says_sound is None:
        return DoubleVerdict.UNDECIDED
    cas_sound = cas_outcome is VerificationOutcome.VERIFIED
    if judge_says_sound and cas_sound:
        return DoubleVerdict.AGREE_SOUND
    if not judge_says_sound and not cas_sound:
        return DoubleVerdict.AGREE_UNSOUND
    return (
        DoubleVerdict.JUDGE_FALSE_POSITIVE
        if judge_says_sound
        else DoubleVerdict.JUDGE_FALSE_NEGATIVE
    )


class BenchmarkClaimRow(FrozenModel):
    """One claim from a benchmark solution, with the verdicts on its step (D67).

    **The counts were the measurement and the evidence was discarded**, exactly
    as `GalResult` did before D65 --- and here it matters more, because U-MATH is
    the leg that *answers* RQ3. `n_judge_false_positive` is the cell the research
    question turns on: the judge accepted a derivation the CAS refuted. Recorded
    as an integer it can be counted and never examined, so nobody can tell a real
    catch from a mis-formalisation --- which is precisely the confusion the first
    GAL run produced, where six refutations were all the same missing claim kind
    (D66).

    `double_verdict` travels on the row so the disagreement can be selected
    without recomputing it from two columns that were compared elsewhere.

    **And `statement` carries the step the claim was formalised from**, which
    the paragraph above predicted would be needed and this row did not have. The
    2026-09-06 U-MATH run made the cost concrete: all eight of its
    `judge_false_positive` rows dissolved under hand audit --- three dropped
    units (`1 = 4/3` from a 1.5in : 2ft scale), two were roundings the problem
    itself asked for, one was an equation read as an identity --- and none of
    that is legible from the claim alone.
    """

    benchmark: str
    item_id: str
    variant: int | None = None
    step_index: int = Field(ge=0)
    claim_id: str
    kind: str = ""
    expression: str = ""
    #: The step the claim was formalised FROM: the line that separates "the
    #: model reasoned wrongly" from "the model formalised a right step wrongly".
    statement: str = ""
    outcome: VerificationOutcome | None = None
    abstention_reason: str = ""
    detail: str = ""
    #: The judge's verdict on the step this claim belongs to.
    judge_sound: bool | None = None
    #: How the two instruments compared on that step.
    double_verdict: str = ""
    #: Which of the two questions produced this row --- `step` for internal
    #: truth (`verify_step`), `answer` for the final step against the item's
    #: reference (`verify_answer`, D28). They combine under D3 into one outcome,
    #: and once combined nothing downstream can tell them apart --- which is
    #: exactly what UGMathBench's 1,198 refutations needed and did not have
    #: (D88): "the derivation asserts something false" and "the final answer is
    #: not the benchmark's" are different findings with different remedies.
    check: str = "step"


BENCHMARK_CLAIM_COLUMNS: tuple[str, ...] = tuple(BenchmarkClaimRow.model_fields)


class UMathResult(FrozenModel):
    """One U-MATH item's outcome under both instruments.

    Judge and CAS columns are kept apart on purpose. There is deliberately no
    combined "correct" column: producing one would require deciding that a judged
    result and a certified result are the same kind of measurement, which is the
    claim the thesis argues against.
    """

    item_id: str
    solution_id: str
    n_steps: int = Field(ge=0)
    n_steps_with_claims: int = Field(ge=0)

    judge_sound: bool | None = None
    judge_rationale: str | None = None
    #: What the judgement cost. The backend measures both, `ValidationReport`
    #: carries them, and until now the row dropped them --- so the judge's spend
    #: existed in memory and in no file anyone could read. RQ2 asks what a
    #: configuration costs; a cost that never reaches an output cannot answer it.
    judge_prompt_tokens: int | None = Field(default=None, ge=0)
    judge_completion_tokens: int | None = Field(default=None, ge=0)
    judge_latency_ms: float | None = Field(default=None, ge=0.0)
    #: The generator's spend, beside the judge's. `latency_ms` below is the
    #: generator's wall-clock; these are its tokens over every call (phase A and
    #: one phase B per step). `None` is unknown, never zero (D7).
    generator_prompt_tokens: int | None = Field(default=None, ge=0)
    generator_completion_tokens: int | None = Field(default=None, ge=0)

    cas_verified: int = Field(default=0, ge=0)
    cas_refuted: int = Field(default=0, ge=0)
    cas_abstained: int = Field(default=0, ge=0)
    cas_error: int = Field(default=0, ge=0)

    step_verdicts: str = ""  # ";"-joined DoubleVerdict values, one per step
    n_judge_false_positive: int = Field(default=0, ge=0)
    n_judge_false_negative: int = Field(default=0, ge=0)
    n_outside_symbolic_reach: int = Field(default=0, ge=0)

    #: The final step checked against the item's `golden_answer` (D28), in its
    #: own column and folded into nothing. The counts above measure
    #: judge-versus-CAS disagreement on the *derivation*; this measures agreement
    #: with the benchmark. They are different questions, and D1 forbids a figure
    #: spanning them.
    #:
    #: Expect a lot of ABSTAINED: U-MATH's answers are LaTeX prose, and D27 marks
    #: a span that is not already ASCII-infix as OPAQUE rather than parsing it.
    #: That is the reach of the instrument on this benchmark, not a fault.
    #: ``None`` means the item supplied no reference at all.
    answer_outcome: VerificationOutcome | None = None

    item_verdict: DoubleVerdict
    generator_model: str | None = None
    verifier_impl: str | None = None
    judge_model: str | None = None
    latency_ms: float | None = None
    error: str | None = None


UMATH_RESULT_COLUMNS: tuple[str, ...] = tuple(UMathResult.model_fields)


#: What an external benchmark item's stratum is before anyone has curated it.
#:
#: `EvaluationItem` requires a stratum, so the item handed to the judge has to
#: carry one, and there is no honest value: §2.7.3's partition is fixed at
#: curation time and U-MATH ships no field that states it (D35). `NOT` is the
#: **conservative** placeholder --- it means "no CAS certification may be claimed
#: for this item", which is exactly the epistemic state of an uncurated item,
#: whereas the `PARTIALLY` that used to sit here licenses one.
#:
#: It is never reported. A `CorrectnessRecord`'s stratum comes only from a
#: curated stratification (`evaluation.strata`), never from this constant, and
#: `correctness_records` refuses to run without one. The placeholder exists to
#: satisfy a type, not to label a measurement.
UNCURATED_STRATUM = VerifiabilityStratum.NOT


def _as_evaluation_item(
    item_id: str, source_csv: str, *, stratum: VerifiabilityStratum
) -> EvaluationItem:
    """A metadata-only item pointing at the gitignored CSV row.

    The problem text stays where it is; only a reference to it travels.
    """
    return EvaluationItem(
        item_id=item_id,
        topic="external_benchmark",
        stratum=stratum,
        problem_ref=ContentRef(relative_path=source_csv, key=item_id),
    )


def _read_umath_checkpoint(
    path: Path | None,
) -> dict[str, tuple[UMathResult, list[BenchmarkClaimRow]]]:
    """Items already scored by an earlier attempt at the same work (D64, D69).

    Same two rules as the GAL reader, for the same measured reasons: a line that
    will not parse is dropped rather than fatal, because a checkpoint that
    refuses to load after the crash it exists for is no checkpoint; and an item
    carrying an `error` is **not** treated as done, because the endpoint dropped
    six of GAL's 312 items and network noise does not get to shrink a benchmark
    permanently. A decided result outranks an error line for the same item
    whichever order the two arrive in.
    """
    done: dict[str, tuple[UMathResult, list[BenchmarkClaimRow]]] = {}
    if path is None or not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            result = UMathResult.model_validate(payload["result"])
            rows = [BenchmarkClaimRow.model_validate(r) for r in payload.get("claims", [])]
        except Exception:
            continue
        if result.error:
            continue
        done[result.item_id] = (result, rows)
    return done


def evaluate_umath(
    items: Sequence[UMathItem],
    generator: SolutionGenerator,
    verifier: VerificationTool,
    validator: Validator,
    *,
    source_csv: str = "raw/umath_algebra_test.csv",
    writer: ResultsWriter | None = None,
    checkpoint: Path | None = None,
) -> list[UMathResult]:
    """Phase 2: solve, then judge each solution twice and record both verdicts.

    Writes ``results_umath.csv`` when a ``ResultsWriter`` is supplied --- which is
    the only way results get written here, because the writer is what guarantees
    a run manifest sits beside them.

    **Each item is persisted as it finishes** when a `checkpoint` is given, the
    same way the GAL leg does (D64). This leg is what answers RQ3 (D22) and runs
    for hours over thousands of network calls; the GAL run measured the failure
    this guards against --- six items lost to endpoint timeouts, one of them at
    item 9 of 312.
    """
    done = _read_umath_checkpoint(checkpoint)
    results: list[UMathResult] = []
    claim_rows: list[BenchmarkClaimRow] = []
    for item in items:
        if item.item_id in done:
            result, rows = done[item.item_id]
        else:
            result, rows = _evaluate_umath_item(
                item, generator, verifier, validator, source_csv=source_csv
            )
            if checkpoint is not None:
                # Appended and flushed before the next call goes out: a line
                # written after the crash it was meant to survive is no line.
                with checkpoint.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "result": result.model_dump(mode="json"),
                                "claims": [r.model_dump(mode="json") for r in rows],
                            }
                        )
                        + "\n"
                    )
                    handle.flush()
        results.append(result)
        claim_rows.extend(rows)
    if writer is not None:
        writer.write_csv("results_umath.csv", results, UMATH_RESULT_COLUMNS)
        # The evidence behind `n_judge_false_positive`, which is the cell RQ3
        # turns on and was until now a bare integer (D67).
        writer.write_csv("claims_umath.csv", claim_rows, BENCHMARK_CLAIM_COLUMNS)
    return results


def unavailable_judgement(
    item: EvaluationItem, solution: Solution, reason: str
) -> ValidationReport:
    """A report standing in for a judge that could not be reached.

    Every step is `None`: the instrument did not decide, which is not the same
    as deciding the step was unsound. `compare_verdicts` reads `None` as
    UNDECIDED, so the item is counted and its reason survives in the row rather
    than the run ending.
    """
    return ValidationReport(
        item_id=item.item_id,
        solution_id=solution.solution_id,
        step_judgements=tuple(
            StepJudgement(step_index=step.step_index, is_sound=None, rationale=reason)
            for step in solution.steps
        ),
        overall_is_sound=None,
        rationale=f"judge unavailable: {reason}",
        # A judge that never ran has no identity to record, and inventing one
        # would let a record claim a model answered. Both fields say so.
        provenance=describe_component(
            None, {}, component="validator", implementation="unavailable", config_hash="0" * 64
        ),
    )


def _evaluate_umath_item(
    item: UMathItem,
    generator: SolutionGenerator,
    verifier: VerificationTool,
    validator: Validator,
    *,
    source_csv: str,
) -> tuple[UMathResult, list[BenchmarkClaimRow]]:
    evaluation_item = _as_evaluation_item(item.item_id, source_csv, stratum=UNCURATED_STRATUM)
    try:
        # How many questions this item asks. A generator that does not know
        # cannot emit one claim per sub-answer, and the answer check then
        # abstains on the whole item for want of a declaration (D34, D48).
        solution = generator.solve(
            item.problem, item_id=item.item_id, n_sub_answers=len(item.references)
        )
    except Exception as exc:
        prompt, completion, latency = failed_generation_spend(exc)
        return (
            UMathResult(
                item_id=item.item_id,
                solution_id="",
                n_steps=0,
                n_steps_with_claims=0,
                item_verdict=DoubleVerdict.UNDECIDED,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=latency,
                generator_prompt_tokens=prompt,
                generator_completion_tokens=completion,
            ),
            [],
        )

    # A judge backed by a real model can fail on one item --- a timeout, a
    # server restart --- and an unguarded call threw away every item already
    # scored. The generator has been guarded since the beginning; the judge was
    # not, because a scripted stub never failed.
    try:
        report = validator.validate(evaluation_item, solution, problem=item.problem)
    except Exception as exc:
        report = unavailable_judgement(evaluation_item, solution, f"{type(exc).__name__}: {exc}")
    judgement_by_step = {j.step_index: j.is_sound for j in report.step_judgements}

    counts = dict.fromkeys(VerificationOutcome, 0)
    verdicts: list[DoubleVerdict] = []
    claim_rows: list[BenchmarkClaimRow] = []

    for step in solution.steps:
        outcomes = verifier.verify_step(step) if step.claims else ()
        for result in outcomes:
            counts[result.outcome] += 1
        judged = judgement_by_step.get(step.step_index)
        verdict = compare_verdicts(judged, worst_outcome(tuple(r.outcome for r in outcomes)))
        verdicts.append(verdict)
        by_claim = {r.claim_id: r for r in outcomes}
        for claim in step.claims:
            answered = by_claim.get(claim.claim_id)
            claim_rows.append(
                BenchmarkClaimRow(
                    benchmark="umath",
                    item_id=item.item_id,
                    step_index=step.step_index,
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
                    judge_sound=judged,
                    double_verdict=verdict.value,
                )
            )

    return UMathResult(
        item_id=item.item_id,
        solution_id=solution.solution_id,
        answer_outcome=_answer_outcome(solution, verifier, item.references),
        n_steps=len(solution.steps),
        n_steps_with_claims=sum(1 for s in solution.steps if s.claims),
        judge_sound=report.overall_is_sound,
        judge_rationale=report.rationale,
        judge_prompt_tokens=report.usage.prompt_tokens,
        judge_completion_tokens=report.usage.completion_tokens,
        judge_latency_ms=report.latency_ms,
        cas_verified=counts[VerificationOutcome.VERIFIED],
        cas_refuted=counts[VerificationOutcome.REFUTED],
        cas_abstained=counts[VerificationOutcome.ABSTAINED],
        cas_error=counts[VerificationOutcome.ERROR],
        step_verdicts=";".join(v.value for v in verdicts),
        n_judge_false_positive=verdicts.count(DoubleVerdict.JUDGE_FALSE_POSITIVE),
        n_judge_false_negative=verdicts.count(DoubleVerdict.JUDGE_FALSE_NEGATIVE),
        n_outside_symbolic_reach=verdicts.count(DoubleVerdict.OUTSIDE_SYMBOLIC_REACH),
        item_verdict=_item_verdict(verdicts),
        generator_model=solution.provenance.model_id,
        verifier_impl=type(verifier).__name__,
        judge_model=report.provenance.model_id,
        latency_ms=solution.latency_ms,
        generator_prompt_tokens=solution.prompt_tokens,
        generator_completion_tokens=solution.completion_tokens,
    ), claim_rows


def _item_verdict(verdicts: Sequence[DoubleVerdict]) -> DoubleVerdict:
    """Roll step verdicts up to the item, worst-case first.

    A single false positive characterises the item: the point of step-level
    verification is that one unchecked bad step invalidates the derivation, even
    when every other step was fine.
    """
    for verdict in (
        DoubleVerdict.JUDGE_FALSE_POSITIVE,
        DoubleVerdict.JUDGE_FALSE_NEGATIVE,
        DoubleVerdict.AGREE_UNSOUND,
    ):
        if verdict in verdicts:
            return verdict
    if not verdicts or all(v is DoubleVerdict.OUTSIDE_SYMBOLIC_REACH for v in verdicts):
        return DoubleVerdict.OUTSIDE_SYMBOLIC_REACH
    if DoubleVerdict.UNDECIDED in verdicts:
        return DoubleVerdict.UNDECIDED
    return DoubleVerdict.AGREE_SOUND


# ---------------------------------------------------------------------------
# Phase 3 --- UGMathBench variant consistency
# ---------------------------------------------------------------------------


class UGMathVariantOutcome(FrozenModel):
    variant: int = Field(ge=1)
    solution_id: str
    outcome: VerificationOutcome | None = None
    n_sub_answers: int = Field(default=0, ge=0)
    error: str | None = None


class UGMathResult(FrozenModel):
    """One UGMathBench item across its three variants --- one item, not three (D9).

    ``effective_accuracy`` is ``True`` only when every variant was verified;
    ``False`` when at least one was refuted and none was left undecided;
    ``None`` when any variant abstained --- there is no way to tell whether the
    system had mastery or not, and forcing that into ``False`` would report the
    verifier's limits as the system's errors.
    """

    item_id: str
    topic: str
    level: str | None = None
    n_variants: int = Field(ge=0)

    variant_outcomes: str = ""  # ";"-joined, one per variant, in variant order
    n_verified: int = Field(default=0, ge=0)
    n_refuted: int = Field(default=0, ge=0)
    n_undecided: int = Field(default=0, ge=0)

    effective_accuracy: bool | None = None
    consistent: bool | None = None  # same outcome on every variant
    generator_model: str | None = None
    verifier_impl: str | None = None
    total_latency_ms: float | None = None
    #: Summed over the variants, and `None` as soon as one variant's is unknown:
    #: a sum over the variants that reported would read as the whole (D7).
    generator_prompt_tokens: int | None = Field(default=None, ge=0)
    generator_completion_tokens: int | None = Field(default=None, ge=0)
    error: str | None = None


UGMATH_RESULT_COLUMNS: tuple[str, ...] = tuple(UGMathResult.model_fields)


def _read_ugmath_checkpoint(
    path: Path | None,
) -> dict[str, tuple[UGMathResult, list[BenchmarkClaimRow]]]:
    """Items already scored by an earlier attempt at the same work (D64, D69).

    Same two rules as the U-MATH and GAL readers, for the same measured reasons:
    a line that will not parse is dropped rather than fatal, and an item carrying
    an `error` is **not** treated as done, so a resume asks the endpoint again
    instead of letting network noise shrink the benchmark permanently.

    **A third rule, and it is D88's**: a line with no `claims` key is not a
    resumable item. It was written before this leg kept its evidence, so
    resuming from it would produce a run whose `claims_ugmath.csv` is missing
    exactly the items that had already been solved --- a silently partial
    evidence file, which is worse than none because it looks complete. The
    checkpoint of the first full run (`84b2195494f4`, 496 items) is such a file,
    so it re-runs rather than resuming, and that is the intent.

    **The line shape is `{"result": ..., "claims": [...]}`**, the same as the
    other two legs, so `scripts/gal_progress_counts.py` reads any of them --- and
    the counter is what the HPC chain asks before requesting four GPUs.
    """
    done: dict[str, tuple[UGMathResult, list[BenchmarkClaimRow]]] = {}
    if path is None or not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            if "claims" not in payload:
                continue
            result = UGMathResult.model_validate(payload["result"])
            rows = [BenchmarkClaimRow.model_validate(r) for r in payload["claims"]]
        except Exception:
            continue
        if result.error:
            continue
        done[result.item_id] = (result, rows)
    return done


def evaluate_ugmath(
    items: Sequence[UGMathItem],
    generator: SolutionGenerator,
    verifier: VerificationTool,
    *,
    writer: ResultsWriter | None = None,
    checkpoint: Path | None = None,
) -> list[UGMathResult]:
    """Phase 3: solve all three variants of each item and check for consistency.

    **Checkpointed per item** when a path is given, the same way the other two
    legs are (D64). This leg needs it more than either: it is the longest of the
    three --- 498 items times three variants, roughly five times the GAL run's
    call count --- and long enough to overrun a seven-hour partition slot, so an
    interruption is expected rather than exceptional. Without a checkpoint the
    job that hits the wall clock discards everything it computed.

    Written per ITEM and not per variant, which matches what is being resumed: an
    item's `effective_accuracy` is a fact about all its variants together (D9),
    so half an item is not a partial result but no result.

    **The claims travel with the result** (D88), as they already did on the other
    two legs: the first complete run of this leg refuted 1,198 variants of 1,488
    and kept none of them, so nothing could tell a real error from a reference
    that was joined wrongly --- and on U-MATH, when the evidence existed, all
    eight refutations turned out to be the second thing.
    """
    done = _read_ugmath_checkpoint(checkpoint)
    results: list[UGMathResult] = []
    claim_rows: list[BenchmarkClaimRow] = []
    for item in items:
        if item.item_id in done:
            result, rows = done[item.item_id]
        else:
            result, rows = _evaluate_ugmath_item(item, generator, verifier)
            if checkpoint is not None:
                # Appended and flushed before the next call goes out: a line
                # written after the crash it was meant to survive is no line.
                with checkpoint.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "result": result.model_dump(mode="json"),
                                "claims": [r.model_dump(mode="json") for r in rows],
                            }
                        )
                        + "\n"
                    )
                    handle.flush()
        results.append(result)
        claim_rows.extend(rows)
    if writer is not None:
        writer.write_csv("results_ugmath.csv", results, UGMATH_RESULT_COLUMNS)
        writer.write_csv("claims_ugmath.csv", claim_rows, BENCHMARK_CLAIM_COLUMNS)
    return results


def failed_generation_spend(exc: BaseException) -> tuple[int | None, int | None, float | None]:
    """Prompt tokens, completion tokens and latency a raising generation had spent.

    Read off the exception (`GenerationError` carries them) and `None` for one
    that carries nothing --- a backend that never answered, whose cost is
    unknown. Duck-typed so the harnesses import no generator (D7).
    """
    return (
        getattr(exc, "prompt_tokens", None),
        getattr(exc, "completion_tokens", None),
        getattr(exc, "latency_ms", None),
    )


def _known_sum(total: int | None, value: int | None) -> int | None:
    """A running total that becomes unknown, not smaller, when a term is (D7)."""
    return None if total is None or value is None else total + value


def _evaluate_ugmath_item(
    item: UGMathItem,
    generator: SolutionGenerator,
    verifier: VerificationTool,
) -> tuple[UGMathResult, list[BenchmarkClaimRow]]:
    outcomes: list[UGMathVariantOutcome] = []
    claim_rows: list[BenchmarkClaimRow] = []
    latency = 0.0
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0
    asked_any = False
    model_id: str | None = None
    first_error: str | None = None

    for variant in item.variants:
        if not variant.answers_are_parallel:
            # One export item really is like this. Recording it as undecided
            # keeps a malformed row from ending a run over several hundred
            # items, and keeps it from disappearing either --- the same
            # treatment the image-carrying U-MATH items get.
            # This variant's own reason, not `first_error`: reusing the item's
            # first message labelled a malformed variant with an earlier
            # variant's generation failure, which reads as a diagnosis and is not
            # one.
            reason = (
                f"{MismatchedAnswerListsError.__name__}: {len(variant.answers)} answers "
                f"against {len(variant.answer_types)} answer types; the sub-answers "
                "cannot be routed, so nothing about this variant is checkable"
            )
            first_error = first_error or reason
            outcomes.append(
                UGMathVariantOutcome(
                    variant=variant.variant,
                    solution_id="",
                    outcome=None,
                    n_sub_answers=variant.n_sub_answers,
                    error=reason,
                )
            )
            continue
        try:
            solution = generator.solve(
                variant.problem,
                item_id=f"{item.item_id}:v{variant.variant}",
                n_sub_answers=len(variant.answers),
            )
        except Exception as exc:
            first_error = first_error or f"{type(exc).__name__}: {exc}"
            # A failed variant was still asked, and its cost joins the item's:
            # leaving it out made the total a partial sum that read as the whole.
            prompt, completion, failed_latency = failed_generation_spend(exc)
            asked_any = True
            latency += failed_latency or 0.0
            prompt_tokens = _known_sum(prompt_tokens, prompt)
            completion_tokens = _known_sum(completion_tokens, completion)
            outcomes.append(
                UGMathVariantOutcome(
                    variant=variant.variant,
                    solution_id="",
                    outcome=None,
                    n_sub_answers=variant.n_sub_answers,
                    error=first_error,
                )
            )
            continue

        model_id = model_id or solution.provenance.model_id
        asked_any = True
        latency += solution.latency_ms or 0.0
        prompt_tokens = _known_sum(prompt_tokens, solution.prompt_tokens)
        completion_tokens = _known_sum(completion_tokens, solution.completion_tokens)
        outcome, rows = _variant_claim_rows(
            solution,
            verifier,
            variant.references,
            item_id=item.item_id,
            variant=variant.variant,
        )
        claim_rows.extend(rows)
        outcomes.append(
            UGMathVariantOutcome(
                variant=variant.variant,
                solution_id=solution.solution_id,
                outcome=outcome,
                n_sub_answers=variant.n_sub_answers,
            )
        )

    decided = [o.outcome for o in outcomes]
    n_verified = sum(1 for o in decided if o is VerificationOutcome.VERIFIED)
    n_refuted = sum(1 for o in decided if o is VerificationOutcome.REFUTED)
    n_undecided = len(decided) - n_verified - n_refuted

    if not decided:
        # Unreachable since `UGMathItem.variants` requires at least one, and kept
        # explicit because the previous form was `n_verified == len(decided) and
        # bool(decided)`, which returns **False** here: an item nobody could ask
        # anything of, reported as one the system failed. Nothing measured is
        # None, never False (D7).
        effective: bool | None = None
        consistent: bool | None = None
    elif n_undecided:
        effective = None
        consistent = None
    else:
        effective = n_verified == len(decided)
        consistent = n_verified == len(decided) or n_refuted == len(decided)

    return UGMathResult(
        item_id=item.item_id,
        topic=item.topic,
        level=item.level,
        n_variants=len(item.variants),
        variant_outcomes=";".join(o.outcome.value if o.outcome else "undecided" for o in outcomes),
        n_verified=n_verified,
        n_refuted=n_refuted,
        n_undecided=n_undecided,
        effective_accuracy=effective,
        consistent=consistent,
        generator_model=model_id,
        verifier_impl=type(verifier).__name__,
        total_latency_ms=latency or None,
        generator_prompt_tokens=prompt_tokens if asked_any else None,
        generator_completion_tokens=completion_tokens if asked_any else None,
        error=first_error,
    ), claim_rows


def _variant_claim_rows(
    solution: Solution,
    verifier: VerificationTool,
    references: Sequence[ReferenceAnswer],
    *,
    item_id: str,
    variant: int,
) -> tuple[VerificationOutcome | None, list[BenchmarkClaimRow]]:
    """One variant's outcome, and the evidence behind it (D88).

    The same two questions `_solution_outcome` asks --- every step's internal
    truth, and the final step against the reference --- with each verdict kept
    on its own row instead of collapsing into a single value. This leg reported
    1,198 refuted variants out of 1,488 and could show **not one of them**,
    which is D65's sentence arriving on the third leg two months later.

    The verifier is invoked exactly as `_solution_outcome` invokes it, and the
    outcome is combined by the same `worst_outcome` (D3), so the number this
    returns is the number that function would have returned. A second traversal
    with slightly different rules would have made the evidence describe a
    verdict nobody reported.
    """
    collected: list[VerificationOutcome] = []
    rows: list[BenchmarkClaimRow] = []

    def row(
        step: SolutionStep,
        claim_id: str,
        result: VerificationResult | None,
        kind: str,
        expression: str,
    ) -> BenchmarkClaimRow:
        return BenchmarkClaimRow(
            benchmark="ugmath",
            item_id=item_id,
            variant=variant,
            step_index=step.step_index,
            claim_id=claim_id,
            kind=kind,
            expression=expression,
            statement=step.statement,
            outcome=result.outcome if result is not None else VerificationOutcome.ERROR,
            abstention_reason=(
                result.abstention_reason.value
                if result is not None and result.abstention_reason is not None
                else ""
            ),
            detail=(
                (result.detail or "")
                if result is not None
                else "the verifier returned no result for this claim"
            ),
            check="step",
        )

    for step in solution.steps:
        if not step.claims:
            continue
        outcomes = verifier.verify_step(step)
        collected.extend(result.outcome for result in outcomes)
        by_claim = {r.claim_id: r for r in outcomes}
        for claim in step.claims:
            rows.append(
                row(
                    step,
                    claim.claim_id,
                    by_claim.get(claim.claim_id),
                    claim.kind.value,
                    claim.expression,
                )
            )

    answer_outcome, answer_rows = _answer_claim_rows(
        solution, verifier, references, item_id=item_id, variant=variant
    )
    if answer_outcome is not None:
        collected.append(answer_outcome)
    rows.extend(answer_rows)

    return worst_outcome(tuple(collected)), rows


def _answer_claim_rows(
    solution: Solution,
    verifier: VerificationTool,
    references: Sequence[ReferenceAnswer],
    *,
    item_id: str,
    variant: int,
) -> tuple[VerificationOutcome | None, list[BenchmarkClaimRow]]:
    """The final step against the item's references, with its rows (D28, D88).

    Split from `_variant_claim_rows` so each function has one traversal, and
    because this is the half that carries the suspicion: on a benchmark whose
    answers arrive as typed lists, a refutation here is as likely to be a join
    that went wrong as a wrong answer, and only the row says which.
    """
    if not references:
        return None, []
    final = next((s for s in reversed(solution.steps) if s.is_final), None)
    if final is None:
        # `_answer_outcome`'s verdict, with a row saying why nothing backs it:
        # a solution that stated no final step was never compared to anything.
        row = (
            [
                BenchmarkClaimRow(
                    benchmark="ugmath",
                    item_id=item_id,
                    variant=variant,
                    step_index=solution.steps[-1].step_index,
                    claim_id="",
                    outcome=VerificationOutcome.ABSTAINED,
                    detail="the solution states no final step, so no answer was compared",
                    check="answer",
                )
            ]
            if solution.steps
            else []
        )
        return VerificationOutcome.ABSTAINED, row

    answers = verifier.verify_answer(final, references)
    rows = [
        BenchmarkClaimRow(
            benchmark="ugmath",
            item_id=item_id,
            variant=variant,
            step_index=final.step_index,
            claim_id=result.claim_id,
            kind=matched.kind.value if matched is not None else "",
            expression=matched.expression if matched is not None else "",
            statement=final.statement,
            outcome=result.outcome,
            abstention_reason=(
                result.abstention_reason.value if result.abstention_reason is not None else ""
            ),
            detail=result.detail or "",
            check="answer",
        )
        for result in answers
        for matched in [next((c for c in final.claims if c.claim_id == result.claim_id), None)]
    ]
    return worst_outcome(tuple(r.outcome for r in answers)), rows


def _solution_outcome(
    solution: Solution,
    verifier: VerificationTool,
    references: Sequence[ReferenceAnswer] = (),
) -> VerificationOutcome | None:
    """Reduce a solution to one outcome for the item.

    Two different questions, and both are asked when the item supplies a
    reference:

    * every step is checked for **internal** truth (`verify_step`), which is
      what makes the derivation's outcome meaningful under D21;
    * the **final** step is checked against the item's reference answers
      (`verify_answer`), which is the "reference counterpart" §2.7.3 names as
      the precondition for CAS checking to say anything about correctness.

    Both matter, and neither substitutes for the other: a solution can assert
    true things all the way down and still answer a different question, and it
    can reach the right answer through a refuted step. They combine under D3,
    so the worst governs.

    With no references --- an item that supplies none --- only the first
    question is asked, and the result must not be reported as benchmark
    accuracy: it measures the internal consistency of the generator's own
    claims.
    """
    collected: list[VerificationOutcome] = []
    for step in solution.steps:
        if step.claims:
            collected.extend(result.outcome for result in verifier.verify_step(step))
    answer = _answer_outcome(solution, verifier, references)
    if answer is not None:
        collected.append(answer)
    return worst_outcome(tuple(collected))


def _answer_outcome(
    solution: Solution,
    verifier: VerificationTool,
    references: Sequence[ReferenceAnswer],
) -> VerificationOutcome | None:
    """The final step checked against the item's reference answers (D28).

    ``None`` when the item supplies no reference --- which is a different
    statement from ABSTAINED, and the difference matters at reporting time:
    ABSTAINED says the CAS could not decide a question it was asked, ``None``
    says it was never asked one.

    Shared by both harnesses on purpose. U-MATH reports it in its own column and
    UGMathBench folds it into the variant outcome, but *how the answer is
    checked* must not differ between them, or the two benchmarks would be
    measuring subtly different things under the same name.
    """
    if not references:
        return None
    final = next((step for step in reversed(solution.steps) if step.is_final), None)
    if final is None:
        # A solution with no final step has not stated an answer, so there is
        # nothing the reference can be compared against. Abstaining says that;
        # refuting would call it a wrong answer.
        return VerificationOutcome.ABSTAINED
    return worst_outcome(
        tuple(result.outcome for result in verifier.verify_answer(final, references))
    )


# ---------------------------------------------------------------------------
# Counting, for the summary written next to the per-item rows
# ---------------------------------------------------------------------------


def summarise_umath(
    results: Sequence[UMathResult], *, excluded_image_items: int = 0
) -> dict[str, object]:
    """Counts only --- no accuracy, because judge and CAS must not be merged.

    The image exclusion travels with the counts (D8): a denominator that quietly
    lost thirty items would not compare with any published U-MATH figure.
    """
    verdicts = [r.item_verdict for r in results]
    return {
        "n_items_scored": len(results),
        "n_items_excluded_image": excluded_image_items,
        "n_items_generation_failed": sum(1 for r in results if r.error),
        "items_by_verdict": {v.value: verdicts.count(v) for v in DoubleVerdict},
        "n_steps_judge_false_positive": sum(r.n_judge_false_positive for r in results),
        "n_steps_judge_false_negative": sum(r.n_judge_false_negative for r in results),
        "n_steps_outside_symbolic_reach": sum(r.n_outside_symbolic_reach for r in results),
        "cas_claim_outcomes": {
            "verified": sum(r.cas_verified for r in results),
            "refuted": sum(r.cas_refuted for r in results),
            "abstained": sum(r.cas_abstained for r in results),
            "error": sum(r.cas_error for r in results),
        },
    }


def summarise_ugmath(
    results: Sequence[UGMathResult],
    *,
    excluded: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Counts only. ``effective_accuracy`` is reported as three separate counts.

    ``excluded`` carries what :func:`load_ugmath` dropped, item id to reason, and
    it is written into the summary rather than left in the loader. A denominator
    that shrank for a reason nobody recorded is a denominator a reader cannot
    check, which is the same rule D8 applies to U-MATH's image items.

    Per item, never per variant (D9): scoring the three separately would treble
    the sample size and report as independent what is one problem in three
    presentations.

    The ratio is deliberately not computed here: its denominator depends on
    whether undecided items are excluded or counted as failures, and that is a
    methodological decision that belongs in the thesis text, not in a helper.
    """
    return {
        "n_items": len(results),
        "n_effective": sum(1 for r in results if r.effective_accuracy is True),
        "n_not_effective": sum(1 for r in results if r.effective_accuracy is False),
        "n_undecided": sum(1 for r in results if r.effective_accuracy is None),
        "n_inconsistent_across_variants": sum(1 for r in results if r.consistent is False),
        "n_items_generation_failed": sum(1 for r in results if r.error),
        "n_items_excluded_unreferenced": len(excluded or {}),
        "items_excluded_unreferenced": dict(excluded or {}),
    }


# ---------------------------------------------------------------------------
# Correctness records --- the stratified report D1 asks for
# ---------------------------------------------------------------------------


def _correct_from(outcome: VerificationOutcome | None) -> bool | None:
    """VERIFIED is right, REFUTED is wrong, everything else is undecided.

    ABSTAINED and ERROR must not become ``False``: that reports the
    instrument's blind spot as the generator's mistake (D2, D7). ``None``
    --- no reference supplied --- is undecided for the same reason, one step
    earlier: the question was never asked.
    """
    if outcome is VerificationOutcome.VERIFIED:
        return True
    if outcome is VerificationOutcome.REFUTED:
        return False
    return None


def _derivation_of(result: UMathResult) -> VerificationOutcome | None:
    """The worst outcome over every claim of the derivation (D3).

    Reconstructed from the counts rather than from the claims, which the result
    row does not keep --- the counts are enough because ``worst_outcome`` depends
    on which outcomes occurred, not how often. ``None`` when no claim was
    checked at all, which is a different statement from "all abstained".
    """
    present = [
        outcome
        for outcome, count in (
            (VerificationOutcome.VERIFIED, result.cas_verified),
            (VerificationOutcome.REFUTED, result.cas_refuted),
            (VerificationOutcome.ABSTAINED, result.cas_abstained),
            (VerificationOutcome.ERROR, result.cas_error),
        )
        if count
    ]
    return worst_outcome(present) if present else None


#: Carried on every judge record. The two instruments answer different
#: questions --- the CAS row is the *final answer* against the benchmark
#: reference (D21), the judge row is the judge's verdict on the *whole
#: solution* --- and the gap between them is RQ3's result (D4) only if the
#: difference travels with the numbers instead of being reconstructed by a
#: reader from the column names.
JUDGE_SCOPE_NOTE = (
    "the judge scores the soundness of the whole solution; the CAS row on the same "
    "item scores the final answer against the benchmark reference (D21). The two are "
    "not the same question and their difference is not a disagreement rate."
)


def umath_correctness_records(
    results: Sequence[UMathResult],
    *,
    strata: Mapping[str, VerifiabilityStratum],
) -> list[CorrectnessRecord]:
    """Two records per item --- one per instrument --- for the stratified report.

    ``strata`` is required and must cover every scored item: the stratum is
    curated, never inferred from the run (D35). :func:`require_stratum` raises
    on a gap rather than dropping the item, which would shrink a denominator
    silently.

    :func:`~linalg_rag.evaluation.aggregation.solution_correctness` is not called
    here even though it encodes the same rule: it wants a claim-id keyed mapping
    that `UMathResult` does not keep, and reconstructing one would be inventing
    identifiers to satisfy a signature. The rule it applies --- answer decides
    ``correct``, worst-over-all-claims fills ``derivation`` --- is the rule
    below.
    """
    require_stratum((r.item_id for r in results), strata)

    records: list[CorrectnessRecord] = []
    for result in results:
        stratum = strata[result.item_id]
        derivation = _derivation_of(result)
        correct = None if result.error else _correct_from(result.answer_outcome)

        if result.error:
            note: str | None = f"generation failed: {result.error}"
        elif result.answer_outcome is None:
            note = "the benchmark supplied no reference answer for this item"
        elif correct is True and derivation is not VerificationOutcome.VERIFIED:
            note = (
                "the final answer verified but the derivation is "
                f"{derivation.value if derivation else 'unchecked'}"
            )
        else:
            note = None

        records.append(
            CorrectnessRecord(
                item_id=result.item_id,
                stratum=stratum,
                instrument=Instrument.CAS,
                correct=correct,
                derivation=derivation,
                note=note,
            )
        )
        records.append(
            CorrectnessRecord(
                item_id=result.item_id,
                stratum=stratum,
                instrument=Instrument.LLM_JUDGE,
                correct=None if result.error else result.judge_sound,
                derivation=None,
                note=(f"generation failed: {result.error}" if result.error else JUDGE_SCOPE_NOTE),
            )
        )
    return records


def ugmath_correctness_records(
    results: Sequence[UGMathResult],
    *,
    strata: Mapping[str, VerifiabilityStratum],
) -> list[CorrectnessRecord]:
    """One CAS record per item, from ``effective_accuracy``.

    No judge record: UGMathBench is run without a validator, and inventing a
    second row would put an empty instrument into a report that exists to
    compare instruments.

    ``effective_accuracy`` is already the tri-state this needs --- ``True`` only
    when every variant verified, ``None`` when any abstained --- so the mapping
    is the identity and the *reason* it is tri-state stays where it is
    documented, on `UGMathResult`.

    Written to its own file and never merged with U-MATH: UGMathBench is
    corroborating evidence with no research question of its own (D22), and D1
    forbids a figure spanning two benchmarks.

    **The stratification arrives keyed per variant and is read per item** (D86).
    Both are right --- a variant is what gets solved, an item is what gets
    reported (D9) --- and `collapse_to_item` is where they meet, with the
    weakest variant governing. Before it existed the lookup found nothing and a
    finished run wrote `report: null` after six hours of GPU.
    """
    by_item = collapse_to_item(strata)
    require_stratum((r.item_id for r in results), by_item)
    return [
        CorrectnessRecord(
            item_id=result.item_id,
            stratum=by_item[result.item_id],
            instrument=Instrument.CAS,
            correct=None if result.error else result.effective_accuracy,
            derivation=None,
            note=(
                f"generation failed: {result.error}"
                if result.error
                else (
                    f"effective accuracy over {result.n_variants} variants; "
                    f"{result.n_undecided} undecided"
                )
            ),
        )
        for result in results
    ]


def iter_csv_rows(path: str | Path) -> Iterator[dict[str, str]]:
    """Plain CSV row iteration, for ad-hoc inspection of a prepared dataset."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


# ---------------------------------------------------------------------------
# Wiring into the experiment runner
# ---------------------------------------------------------------------------


def item_limit(context: RunContext) -> int | None:
    """How many items each leg scores, or `None` for all of them (D62).

    **A field of the config, deliberately not a command-line flag.**
    `ExperimentConfig.config_hash` covers `extras`, so a limit declared here
    enters the hash and the manifest *by construction*: two runs that scored a
    different number of items cannot share an identity. A flag would leave them
    indistinguishable downstream, which is the defect `verify_manifest.py`
    exists to catch.

    It is a smoke-test knob and nothing else. A reduced run must never read as a
    complete one, so the value is written into every summary beside the total
    --- the manifest alone is not enough, because the summary is what a reader
    opens.
    """
    raw = context.config.extras.get("item_limit")
    if raw is None:
        return None
    limit = int(raw)
    if limit < 1:
        raise ValueError(f"extras.item_limit must be at least 1, got {limit}")
    return limit


def scored_subset(
    items: Sequence[_T], context: RunContext
) -> tuple[Sequence[_T], dict[str, object]]:
    """The items this run scores, and the note that says so in the summary.

    Returned together on purpose: applying the cap without recording it is how a
    ten-item smoke run ends up read as a full one.
    """
    limit = item_limit(context)
    kept = items if limit is None else items[:limit]
    return kept, {
        "n_scored": len(kept),
        "n_available": len(items),
        "item_limit": limit,
        "complete": limit is None or limit >= len(items),
    }


def _require(context: RunContext, stage: str) -> object:
    component = context.components.get(stage)
    if component is None:
        raise NotImplementedError(
            f"the {stage!r} stage is not configured or its kind is not registered. "
            "This harness supplies the loop, the double validation and the result "
            "files; the agent, the CAS verifier and the judge are components it "
            "calls. Register one under the {stage!r} stage and name it in the config."
        )
    return component


#: Why a run produced no stratified correctness report. Written into the run's
#: output rather than left as an absence, because an absent file reads as "not
#: applicable" and this is the opposite: the report is applicable and could not
#: be produced honestly.
NO_STRATIFICATION_REASON = (
    "no curated stratification was configured for this benchmark, so no stratified "
    "correctness report exists for this run. Correctness is reported per (stratum, "
    "instrument) and never aggregated (D1), and the partition is fixed when an item is "
    "curated (§2.7.3) --- it is not derivable from what the CAS managed to decide, "
    "because a partition that moved with the instrument's performance would be the "
    "very artefact D1 exists to prevent (D35). Point `extras.{key}` at a signed "
    "stratification file to produce one. This file is written rather than omitted on "
    "purpose --- see the section of docs/DECISIONS.md that lists what looks like a defect here and "
    "is not."
)


def _write_correctness(
    context: RunContext,
    *,
    benchmark: str,
    source: Path,
    strata_key: str,
    item_ids: Sequence[str],
    build: Callable[[Mapping[str, VerifiabilityStratum]], Sequence[CorrectnessRecord]],
) -> None:
    """Write the stratified correctness report, or write down why there is none.

    Both branches produce a file. The refusal branch is the point: a run that
    quietly wrote nothing would be indistinguishable from a run where the report
    did not apply, and the difference is exactly what a reader of the results
    directory needs to know.
    """
    configured = context.config.extras.get(strata_key)
    if not configured:
        context.writer.write_json(
            f"correctness_{benchmark}.json",
            {
                "benchmark": benchmark,
                "source": str(source),
                "report": None,
                "reason": NO_STRATIFICATION_REASON.format(key=strata_key),
                "n_items_unstratified": len(item_ids),
            },
        )
        return

    strata = load_stratification(str(configured))
    try:
        records = build(strata)
    except UnstratifiedItemError as exc:
        # A file that covers only some of the scored items. The refusal is
        # correct --- a partition nobody completed must not be reported --- but it
        # has to be *written*, exactly as the no-file case is. Letting it
        # propagate left the run with `results_umath.csv` and no
        # `correctness_umath.json` at all, which is indistinguishable from a run
        # that crashed for some other reason, and it also killed the legs that
        # had not run yet.
        context.writer.write_json(
            f"correctness_{benchmark}.json",
            {
                "benchmark": benchmark,
                "source": str(source),
                "strata_file": str(configured),
                "report": None,
                "reason": str(exc),
                "n_items_scored": len(item_ids),
                "n_items_stratified": sum(1 for item_id in item_ids if item_id in strata),
            },
        )
        return

    report = aggregate_correctness(records)
    context.writer.write_json(
        f"correctness_{benchmark}.json",
        {
            "benchmark": benchmark,
            "source": str(source),
            "strata_file": str(configured),
            "report": report.as_rows(),
        },
    )
    context.writer.write_csv(
        f"correctness_{benchmark}.csv", records, tuple(CorrectnessRecord.model_fields)
    )


@register_experiment("rq3")
def run_rq3(context: RunContext) -> None:
    """The RQ3 procedure: U-MATH under double validation, and --- when the
    config supplies it --- UGMathBench variant consistency beside it.

    The two are **reported separately and never combined** (D1): U-MATH answers
    RQ3, UGMathBench is corroborating evidence with no question of its own (D22).
    They write `summary_umath.json` and `summary_ugmath.json`, and there is no
    code path that produces a figure spanning both.

    UGMathBench is optional. A run that names no `extras.ugmath_csv` is a valid
    RQ3 run answering the research question; a run that names one that does not
    exist is a mistake and still raises.

    `extras.gal_items` adds the course's own evaluation set, on the same terms:
    optional, and reported in its own files. It is not a third benchmark ---
    U-MATH says whether the finding holds in general, GAL says whether it holds
    where the system is actually grounded --- and the two mean different things
    by "correct" (see `gal_harness`), which is why nothing merges them.

    GAL runs **last** on purpose: `load_gal_items` refuses an uncurated set (D30)
    and ends the run, so a configuration that has not been curated yet still
    produces the benchmark results before it stops.

    **Every leg is optional, and a run that names none is refused** (D62). U-MATH
    used to be mandatory, so reaching the GAL set meant paying for 150 benchmark
    items first --- a real cost with no methodological reason behind it, since D1
    already reports the legs apart and merges nothing. What a leg-less run is,
    though, is a misconfiguration rather than an empty result, so it raises
    before the manifest exists.

    A run without U-MATH is **not an RQ3 result** in the thesis's sense: U-MATH
    is what answers the research question and the other two corroborate it. That
    is recorded in `summary_run.json` rather than left to a reader's memory,
    because a partial run whose partiality is invisible is how a corroborating
    figure ends up cited as the finding.
    """
    extras = context.config.extras
    legs = {
        "umath": bool(extras.get("umath_csv")),
        "ugmath": bool(extras.get("ugmath_csv")),
        "gal": bool(extras.get("gal_items")),
    }
    if not any(legs.values()):
        raise ValueError(
            "this RQ3 config names no evaluation set: extras must carry at least one of "
            "umath_csv, ugmath_csv or gal_items. A run that scores nothing is a "
            "configuration mistake, not an empty result."
        )
    context.writer.write_json(
        "summary_run.json",
        {
            "legs_scored": sorted(name for name, on in legs.items() if on),
            "item_limit": item_limit(context),
            "answers_rq3": legs["umath"],
            "caveat": None
            if legs["umath"]
            else (
                "no U-MATH: this run corroborates, it does not answer RQ3 (D22). "
                "Its figures may not be reported as the research question's result."
            ),
        },
    )

    if legs["umath"]:
        run_umath_experiment(context)
    if legs["ugmath"]:
        run_ugmath_experiment(context)
    if legs["gal"]:
        from linalg_rag.evaluation.gal_harness import run_gal_experiment

        run_gal_experiment(context)


@register_experiment("rq5")
def run_rq5(context: RunContext) -> None:
    """RQ5's condition without retrieval: the GAL leg, one generator, a fixed judge.

    RQ5 asks whether grounding and verification close the gap between models, so
    each model runs twice (D111): here, where it solves from its own knowledge,
    and through `scripts/rq1_downstream.py`, where retrieval sits at a fixed
    position. The second path is a script and not this procedure because the
    retrieval cell's budget, cut-off, ceiling and query file are its flags.

    **Refused when a retriever is configured.** This runner would build the index
    and never consult it, and the run would be filed as the retrieval condition
    while measuring the other one.

    **GAL only.** The course set is where the system is grounded; the benchmarks
    carry no retrieval to vary, and D72 already leaves U-MATH with no reportable
    figure.
    """
    config = context.config
    if config.retriever is not None:
        raise ValueError(
            "this RQ5 config declares a retriever, but the runner measures the condition "
            "WITHOUT retrieval. The retrieval condition runs through "
            "scripts/rq1_downstream.py, which reads the retriever and its cell flags."
        )
    extras = config.extras
    stray = sorted(key for key in ("umath_csv", "ugmath_csv") if extras.get(key))
    if stray or not extras.get("gal_items"):
        raise ValueError(
            f"an RQ5 run scores the GAL set alone: extras must name gal_items and not {stray}."
        )
    if config.llm_backend is None or config.validator_backend is None:
        raise ValueError(
            "an RQ5 run needs a generator backend and the judge's own backend (D111); "
            "without the judge there is no second instrument to report beside the CAS."
        )
    context.writer.write_json(
        "summary_run.json",
        {
            "legs_scored": ["gal"],
            "condition": "no_retrieval",
            "item_limit": item_limit(context),
            "generator_model_id": config.llm_backend.params.get("model_id"),
            "judge_model_id": config.validator_backend.params.get("model_id"),
        },
    )
    from linalg_rag.evaluation.gal_harness import run_gal_experiment

    run_gal_experiment(context)


def run_umath_experiment(context: RunContext) -> None:
    """Phase 2 driver: U-MATH under double validation.

    Reads ``extras.umath_csv`` from the config. This is what answers RQ3:
    whether step-level symbolic verification catches errors LLM validation
    misses.
    """
    csv_path = Path(str(context.config.extras.get("umath_csv", "")))
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"extras.umath_csv does not point at a file: {csv_path!r}. "
            "Run scripts/prepare_datasets.py first."
        )

    items, scope = scored_subset(load_umath(csv_path), context)

    # Beside the run directories rather than inside one, and keyed by the config
    # hash: a resumed run gets a NEW run id, so a checkpoint filed under the
    # first run's directory would never be found by the run that needs it. The
    # hash is what makes reuse legitimate --- a different configuration is
    # different work and gets a different file (D64).
    checkpoint = (
        Path(context.config.paths.output_root)
        / context.config.experiment_id
        / f".checkpoint-umath-{context.config.config_hash()[:16]}.jsonl"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    assert_not_versioned(checkpoint, reason="U-MATH run checkpoint")
    scope = dict(scope) | {"resumed_from_checkpoint": len(_read_umath_checkpoint(checkpoint))}
    excluded = count_image_items(csv_path)

    results = evaluate_umath(
        items,
        generator=_require(context, "agent"),  # type: ignore[arg-type]
        verifier=_require(context, "verifier"),  # type: ignore[arg-type]
        validator=_require(context, "validator"),  # type: ignore[arg-type]
        writer=context.writer,
        checkpoint=checkpoint,
    )
    context.writer.write_json(
        "summary_umath.json",
        summarise_umath(results, excluded_image_items=excluded) | {"scope": scope},
    )
    _write_correctness(
        context,
        benchmark="umath",
        source=csv_path,
        strata_key="umath_strata",
        item_ids=[r.item_id for r in results],
        build=lambda strata: umath_correctness_records(results, strata=strata),
    )


def run_ugmath_experiment(context: RunContext) -> None:
    """Phase 3 driver: UGMathBench variant consistency.

    **Not a research question of its own** (D22). Variant consistency measures
    robustness to rephrasing --- whether the system has algorithmic mastery or is
    pattern-matching a memorised text --- which corroborates the pattern-matching
    fragility §2.2.2 already argues from two independent sources. It is reported
    as generalisation evidence beyond the course corpus, alongside U-MATH.

    Two things it is deliberately *not*. It is not RQ4: RQ4 asks whether the
    long-context accuracy advantage transfers to a compact notation-dense corpus
    once latency and cost are accounted for, which this does not measure at all,
    and registering it there would put a mislabelled result into a run manifest
    --- and manifests are what the thesis cites. And it is not RQ6: the five
    questions are fixed, and a sixth against a November 2026 deadline would
    expand scope for a result the thesis can state without one.

    The cost of that choice is textual, not technical: the machinery runs and is
    reported with no question to anchor it, so the chapter has to place it
    explicitly as corroboration or a reader will ask what it is doing there.

    Called by :func:`run_rq3`, not registered separately --- one procedure per
    research question, and `register_experiment` refuses a duplicate.
    """
    csv_path = Path(str(context.config.extras.get("ugmath_csv", "")))
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"extras.ugmath_csv does not point at a file: {csv_path!r}. "
            "Run scripts/prepare_datasets.py first."
        )

    excluded = ugmath_exclusions(csv_path)
    items, scope = scored_subset(load_ugmath(csv_path), context)

    # Beside the run directories and keyed by the config hash, for the reason
    # the U-MATH leg gives above. Named per leg, so the three checkpoints of one
    # configuration never collide.
    checkpoint = (
        Path(context.config.paths.output_root)
        / context.config.experiment_id
        / f".checkpoint-ugmath-{context.config.config_hash()[:16]}.jsonl"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    assert_not_versioned(checkpoint, reason="UGMathBench run checkpoint")
    scope = dict(scope) | {"resumed_from_checkpoint": len(_read_ugmath_checkpoint(checkpoint))}

    results = evaluate_ugmath(
        items,
        generator=_require(context, "agent"),  # type: ignore[arg-type]
        verifier=_require(context, "verifier"),  # type: ignore[arg-type]
        writer=context.writer,
        checkpoint=checkpoint,
    )
    context.writer.write_json(
        "summary_ugmath.json", summarise_ugmath(results, excluded=excluded) | {"scope": scope}
    )
    _write_correctness(
        context,
        benchmark="ugmath",
        source=csv_path,
        strata_key="ugmath_strata",
        item_ids=[r.item_id for r in results],
        build=lambda strata: ugmath_correctness_records(results, strata=strata),
    )
