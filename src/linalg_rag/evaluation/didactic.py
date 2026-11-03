"""The versioned grid didactic quality is coded against (D123, §2.9.3).

Didactic quality is the third dimension the thesis measures, and the only one
whose instrument is inherited whole: Chapter 2 commits the work to the
eleven-indicator, expert-coded framework of ``schorcht2026onesize``, three
families, each indicator coded 1 present / 0 absent. That chapter is frozen, so
the choice of instrument is not reopened here. What D123 decides is how the grid
is applied: to a system that emits solutions made of steps.

**Five indicators are coded per step**, and that is this thesis's extension
rather than the baseline's method. The architecture verifies steps and
regenerates from a step, so an instrument that only saw whole solutions would be
blind to what the loop changes. The solution-level 0/1 the baseline wants is
recovered by the rubric's ``solution_rule`` --- the majority of steps, not "any
step", which would let one justified step in twelve score like twelve.

**Correctness of the mathematics is not coded here.** The CAS decides it where
it reaches and the validator where it does not, per stratum and never merged
(D1, D3). The ``correctness`` indicator keeps the baseline's meaning --- does the
solution present itself as complete and self-consistent --- and a coder never
re-adjudicates the mathematics. A solution that reads as complete and is refuted
is a result, not a coding error.

**The provenance gate, and why this one is weak on purpose.** The baseline paper
is not in this repository, so the eleven definitions were reconstructed from
Chapter 2's description and written out for matrix-dense content, which the study
never covered. :func:`load_didactic_rubric` refuses a draft unless the caller
declares it accepts one, and a figure scored against a draft is a figure about
this reconstruction. The same shape as D26, D37 and D50.

This module reads and validates. It does not score: the grid is human-coded
(§2.9.3, D24), so what a coder produces carries this rubric's ``version``.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from linalg_rag.types import FrozenModel

__all__ = [
    "DidacticIndicator",
    "DidacticProvenance",
    "DidacticRubric",
    "DidacticRubricError",
    "DraftDidacticRubricError",
    "IndicatorFamily",
    "IndicatorScope",
    "SolutionRule",
    "load_didactic_rubric",
]

#: How many indicators the framework has (§2.9.3). Fixed by the frozen chapter:
#: a grid with ten or twelve is no longer the instrument the thesis declared.
INDICATOR_COUNT = 11


class DidacticProvenance(StrEnum):
    """Where the indicator definitions came from. Decides what a score means."""

    #: Read off the baseline study itself. The only provenance under which a
    #: figure here is comparable with the published one without a caveat.
    BASELINE_TRANSCRIBED = "baseline_transcribed"
    #: Reconstructed from Chapter 2's description because the paper is not in
    #: this repository, then written out for matrix-dense content. Usable, and
    #: it makes every score it produces a draft score.
    DRAFT = "draft"


class IndicatorFamily(StrEnum):
    """The three families §2.9.3 names. Reported apart, never summed.

    A solution that computes clearly and teaches nothing is a different object
    from one that frames the topic warmly and cannot be followed, and one
    didactic score would hide which it is.
    """

    CONTENT = "content"
    PROCESS = "process"
    PEDAGOGICAL = "pedagogical"


class IndicatorScope(StrEnum):
    """What a coder looks at to mark one indicator."""

    #: Marked on every step; the solution's value follows from `solution_rule`.
    STEP = "step"
    #: A property of the whole explanation, marked once.
    SOLUTION = "solution"


class SolutionRule(StrEnum):
    """How a per-step indicator becomes the baseline's solution-level 0/1."""

    MAJORITY_OF_STEPS = "majority_of_steps"


class DidacticIndicator(FrozenModel):
    """One indicator of the grid.

    ``coder_guidance`` is required for the reason D50 gives: ``definition``
    states what the element is, ``coder_guidance`` states what does *not* count,
    and two coders reading only the definition disagree about the edge --- which
    would make the audit measure the rubric's vagueness instead of the system.
    """

    id: str
    family: IndicatorFamily
    scope: IndicatorScope
    definition: str
    coder_guidance: str
    #: What the transfer to matrix-dense content required, where it required
    #: anything. Chapter 2 asks for that transfer to be documented, and an
    #: indicator that needed no adaptation says so by carrying nothing.
    linear_algebra_note: str | None = None


class DidacticRubricError(ValueError):
    """The rubric file could not be read as one."""


class DraftDidacticRubricError(DidacticRubricError):
    """A draft rubric was loaded without the caller declaring it accepts one."""


class DidacticRubric(FrozenModel):
    """The versioned eleven-indicator grid."""

    version: str
    provenance: DidacticProvenance
    solution_rule: SolutionRule
    indicators: tuple[DidacticIndicator, ...] = Field(min_length=1)
    reconstructed_from: str | None = None
    reconstructed_on: str | None = None
    baseline_entry: str | None = None
    validated_by: str | None = None
    validated_on: str | None = None

    @property
    def is_draft(self) -> bool:
        return self.provenance is DidacticProvenance.DRAFT

    def scoped(self, scope: IndicatorScope) -> tuple[DidacticIndicator, ...]:
        return tuple(i for i in self.indicators if i.scope is scope)


def load_didactic_rubric(path: str | Path, *, allow_draft: bool = False) -> DidacticRubric:
    """Read the grid, refusing a draft the caller has not declared it accepts.

    Three refusals beyond the schema's:

    * a **duplicate indicator id**, because a coded sheet records marks against
      the id and two entries answering to one make it unreadable afterwards;
    * a grid that is **not eleven indicators**, because Chapter 2 is frozen and
      names that number: a grid of ten is a different instrument reported under
      the declared one's name, and nothing downstream would notice;
    * a **transcribed rubric with no signature**, which would claim the
      baseline's authority for a file nobody checked against the paper.
    """
    location = Path(path)
    if not location.is_file():
        raise DidacticRubricError(f"no didactic rubric at {location}")
    try:
        payload: Any = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DidacticRubricError(f"{location} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise DidacticRubricError(f"{location} should hold a mapping")

    try:
        rubric = DidacticRubric.model_validate(payload)
    except Exception as exc:
        raise DidacticRubricError(f"{location} is not a didactic rubric: {exc}") from exc

    seen: set[str] = set()
    for indicator in rubric.indicators:
        if indicator.id in seen:
            raise DidacticRubricError(
                f"{location}: indicator id {indicator.id!r} appears twice. A coder records "
                "a mark against the id, so two entries sharing one make the sheet "
                "impossible to read back."
            )
        seen.add(indicator.id)

    if len(rubric.indicators) != INDICATOR_COUNT:
        raise DidacticRubricError(
            f"{location} holds {len(rubric.indicators)} indicators; the framework Chapter 2 "
            f"declares has {INDICATOR_COUNT}. A different grid reported under that name would "
            "be compared with a published baseline it does not match."
        )

    if not rubric.is_draft and not (rubric.validated_by and rubric.validated_on):
        raise DidacticRubricError(
            f"{location} declares provenance {rubric.provenance.value!r} but carries no "
            "validated_by and validated_on. That provenance claims someone read the "
            "baseline study and checked these definitions against it."
        )

    if rubric.is_draft and not allow_draft:
        raise DraftDidacticRubricError(
            f"{location} is a DRAFT grid: its definitions were reconstructed from Chapter 2 "
            "because the baseline study is not in this repository, and extended to "
            "matrix-dense content it never covered. Pass allow_draft=True to score against "
            "it, and report every figure as a figure about this reconstruction (D123)."
        )
    return rubric
