"""Curricular alignment metrics --- three that refuse here and one implementation.

Four metrics make up the alignment dimension: groundedness, syllabus conformity,
notational conformity, retrieval attribution. **Their definitions are settled**
--- D25 adopts §2.9.2 of Chapter 2 as written. The first three are measured
over a whole run by automatic instruments (D129, D130), each in its own script,
and validated against ten solutions the author coded blind; the functions below
refuse and name that script, so no per-item score is produced outside it.

The fourth, **retrieval attribution, is implemented** (D37): it is detected
automatically, and what blocked it was not a curricular judgement but the
requirement that its cue inventory be a declared, versioned artefact rather than
a constant in library code. That artefact now exists
(:mod:`linalg_rag.evaluation.attribution`), and it ships declaring itself a
draft, for a reason stated there and worth carrying into any number it
produces.

Three constraints hold across all of them and are worth stating once:

* **Syllabus conformity is measured against the checklist**
  (``eval_sets/syllabus/checklist.yaml``), never against the corpus. A textbook
  covers more than any single course delivery, so corpus coverage is not
  evidence of curricular fit. The checklist that ships is harvested from the
  exercise book's index and signed (2026-09-07) --- by the thesis author, on an
  argument recorded in ``validation.yaml`` together with its limit, so a result
  scored against it still carries D26's caveat.
* **An LLM judge is never sole ground truth.** Where it is the only available
  instrument, its output is audited against a human-annotated sample and the
  agreement rate is reported alongside the result --- which is why
  :class:`AlignmentScore` carries the coder identity and
  :class:`AgreementReport` exists at all.
* **Who codes is recorded with every score.** D24 planned the instructor or
  students; no second coder is available, and the human coding that validates
  the automatic instruments is the author's, blind to the configuration (D129).
  Agreement within one coder is weaker than agreement between coders and is
  never reported under that name.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field

from linalg_rag.evaluation.attribution import (
    AttributionRule,
    detect_attribution,
    fired_kinds,
)
from linalg_rag.types import ComponentProvenance, EvaluationItem, FrozenModel, Instrument, Solution

__all__ = [
    "AgreementReport",
    "AlignmentScore",
    "groundedness",
    "notational_conformity",
    "retrieval_attribution",
    "syllabus_conformity",
]


class AlignmentScore(FrozenModel):
    """One alignment judgement, tagged with who or what produced it.

    ``coder_id`` is not optional metadata: an alignment number whose coder is
    unknown cannot enter an agreement analysis, and without an agreement
    analysis an LLM-produced alignment number cannot be reported at all.
    """

    item_id: str
    solution_id: str
    metric: str
    value: float | None = None  # None = the coder declined to commit
    instrument: Instrument
    coder_id: str
    rubric_version: str | None = None
    rationale: str | None = None
    provenance: ComponentProvenance | None = None


class AgreementReport(FrozenModel):
    """Judge-versus-human agreement on an audited sample.

    Deliberately holds no default statistic: which coefficient is appropriate
    (raw agreement, Cohen's kappa, Krippendorff's alpha) depends on the number of
    coders and the measurement scale, and that is part of the unfinalised
    protocol. The field is a name plus a value so the choice is recorded with the
    number rather than assumed by the reader.
    """

    metric: str
    n_audited: int = Field(ge=0)
    coefficient_name: str
    coefficient_value: float
    coder_ids: tuple[str, ...] = ()
    note: str | None = None


def groundedness(
    item: EvaluationItem,
    solution: Solution,
    *,
    retrieved_chunk_ids: Sequence[str] = (),
) -> AlignmentScore:
    """What fraction of the solution's steps the retrieved context supports.

    **Not computed here.** Since D129 it is measured over a whole run, not per
    item, by `scripts/groundedness_ragas.py`: RAGAS *faithfulness* with
    Nemotron-3-Super, per step, against the passages the generator was given; a
    step is supported when every statement in it is. RAGAS does not separate
    *contradicted* from *unsupported*, so neither does the figure. This function
    refuses so that no per-item score can be produced outside that path.
    """
    raise NotImplementedError(
        "groundedness is measured over a run by scripts/groundedness_ragas.py (D129), "
        "not per item here."
    )


def syllabus_conformity(
    item: EvaluationItem,
    solution: Solution,
    *,
    checklist_path: str | None = None,
    allow_provisional: bool = False,
) -> AlignmentScore:
    """Whether the results the solution invokes belong to the course.

    **Not computed here.** Since D130 it is measured by
    `scripts/syllabus_judge.py`: an LLM judge maps what each solution uses onto
    the entries of the checklist (``eval_sets/syllabus/checklist.yaml``), never
    onto the corpus, because a textbook covers more than one delivery of the
    course. The checklist's caveat (D26) travels with every figure. This function
    refuses, whatever ``allow_provisional`` says, so that no per-item score can be
    produced outside that path.
    """
    raise NotImplementedError(
        "syllabus conformity is measured by scripts/syllabus_judge.py (D130), not per item here."
    )


def notational_conformity(
    item: EvaluationItem,
    solution: Solution,
) -> AlignmentScore:
    """Whether the solution writes mathematics the way the course does.

    **Not computed here.** Since D129 it is decided by
    `scripts/notation_rules.py`: one deterministic rule per convention of
    `eval_sets/notation/rubric.yaml` (D50), answering *undecided* where a rule is
    not enough, and those cases are coded by the author. The rubric is measured
    from the two books, so a figure scored against it is about the books'
    conventions. This function refuses so that no per-item score can be produced
    outside that path.
    """
    raise NotImplementedError(
        "notational conformity is decided by scripts/notation_rules.py (D129), not per item here."
    )


def retrieval_attribution(
    solution: Solution,
    rule: AttributionRule,
    *,
    retrieved_chunk_ids: Sequence[str] = (),
) -> AlignmentScore:
    """Whether the solution makes its grounding visible by referring explicitly
    to the course material.

    **An observable surface property, detected automatically** (D25, §2.9.2) ---
    the only one of the four that is not human-coded. The redefinition is
    deliberate and it is what unblocked this metric: the earlier reading asked
    whether the retrieved chunk was actually *used*, which lexical overlap
    answers unreliably on notation-dense text (a correct restatement of a matrix
    computation shares almost no surface tokens with its source) and which
    entailment could only answer through a judge, reintroducing the audit. What
    is measured now is the surface property the `schorcht2026onesize` study coded
    as a reliable observable effect of RAG prompting. The number is **not**
    numerically comparable with that study's: it codes the criterion by hand and
    reports a saturated rate, so the comparison is qualitative (D37).

    ``Solution.tool_calls`` and ``Solution.retrieved_chunk_ids`` are recorded
    for exactly this purpose.

    **Implemented, under a declared rule** (D37). ``rule`` is the inventory of
    what counts as an explicit reference, loaded from a versioned file by
    :func:`~linalg_rag.evaluation.attribution.load_attribution_rule`. It is a
    required argument with no default: a cue list that lived in library code
    would become a hidden constant inside every number it produced (D16), and an
    undocumented inventory is a definition nobody can read behind a number that
    looks agreed on. The rule's version travels on the score as
    ``rubric_version``.

    ``value`` is 1.0 when at least one cue fires and 0.0 otherwise --- the
    surface property `schorcht2026onesize` coded, per solution. ``rationale``
    names the cues that fired and the number of chunks retrieved, so a rate over
    kinds is recoverable and an attribution made without any retrieval is
    visible rather than counted as grounding.

    ``instrument`` is :attr:`Instrument.EXACT_MATCH`: this is pattern detection,
    not a judgement, and recording it as one would put it in the same column as
    a judged metric.

    The one caveat that must travel with the number: the shipped rules declare
    ``provenance: draft``. See `attribution.py` --- the cues were written for
    this project and have not been reviewed against generated prose, so a
    draft-scored figure is a figure about the draft.
    """
    # Per step, never over the joined prose. `solution_prose` joins with a
    # newline and every pattern uses `\s+`, which matches one --- so a cue could
    # fire across a step boundary on text that fires on neither step alone
    # ("...come visto" / "a lezione..."). That is a false positive, and a false
    # positive credits grounding the solution never made.
    hit = {cue_id for step in solution.steps for cue_id in detect_attribution(step.statement, rule)}
    fired = tuple(cue.cue_id for cue in rule.cues if cue.cue_id in hit)
    kinds = ", ".join(kind.value for kind in fired_kinds(fired, rule)) or "none"
    return AlignmentScore(
        item_id=solution.item_id,
        solution_id=solution.solution_id,
        metric="retrieval_attribution",
        value=1.0 if fired else 0.0,
        instrument=Instrument.EXACT_MATCH,
        coder_id=f"attribution-rule/{rule.version}",
        rubric_version=rule.version,
        rationale=(
            f"cues fired: {', '.join(fired) if fired else 'none'} (kinds: {kinds}); "
            f"{len(retrieved_chunk_ids)} chunks retrieved; rule provenance "
            f"{rule.provenance.value}, language {rule.language}"
        ),
    )
