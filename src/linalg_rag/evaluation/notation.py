"""The versioned inventory notational conformity is coded against (D25, D50).

Notational conformity asks whether a solution writes mathematics the way the
course does. That needs an inventory of conventions, and the inventory is an
**artefact**, never a constant in library code: it is named in every score it
produces (``AlignmentScore.rubric_version``) for the reason D16 gives about the
verifier's budgets --- a list living in code becomes a hidden constant inside
every number it produced, and a criterion nobody can read sits behind a figure
that looks agreed on.

**The provenance gate, and why this one is weaker than it looks.** D25 says the
inventory comes from the *course notes*. There are none in this repository, so
the shipped rubric was measured from the two GAL books instead, and
``alignment.py`` states the consequence: a rubric derived from the corpus turns
the metric into a measurement of the textbooks. That is exactly what a
``draft``-scored figure is a figure about. :func:`load_notation_rubric` refuses
a draft unless the caller says it accepts one, the same shape D26 gave the
provisional syllabus checklist and D37 the attribution cues.

**What the rubric does not contain is part of it.** ``excluded`` records the
conventions the sources apply two ways --- the determinant above all, written
with vertical bars 428 times and as ``det`` 69 times in one book. D25 requires
those be excluded rather than arbitrated: a convention the material itself does
not keep cannot be a criterion for conformity, and choosing a winner would
invent a rule and then score against it. They are carried in the file rather
than dropped so a later reader sees the exclusion was measured, and does not
re-propose the entry.

This module reads and validates. It does not score: notational conformity is
human-coded (§2.9.2), so what a coder produces is an ``AlignmentScore`` carrying
this rubric's ``version``, not a return value from here.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from linalg_rag.types import FrozenModel

__all__ = [
    "DraftRubricError",
    "ExcludedConvention",
    "NotationConvention",
    "NotationProvenance",
    "NotationRubric",
    "NotationRubricError",
    "load_notation_rubric",
]


class NotationProvenance(StrEnum):
    """Where the conventions came from. Decides what a score means."""

    #: The conventions are the course's. Two routes reach this, and the file
    #: says which one it took: notes the instructor wrote for the course, or ---
    #: as `eval_sets/notation/rubric.yaml` records since 2026-09-07 (D74) --- sources
    #: the instructor herself authored, which makes the measured conventions
    #: hers. The second is an argument and not a document, so the rubric states
    #: it and states what it does not close: a lecture may still differ from the
    #: book. The only provenance under which the figure is about the COURSE.
    INSTRUCTOR = "instructor"
    #: Measured from the corpus because no course notes exist here. Usable, and
    #: it makes every score it produces a draft score --- about the textbooks'
    #: conventions, which over-cover a delivery and under-fix what it requires.
    DRAFT = "draft"


class ConventionFamily(StrEnum):
    """The three families §2.9.2 names. Reported apart, never summed.

    A solution that names every object correctly but orients its vectors the
    other way is a different failure from one that invents a symbol, and a
    single conformity rate would hide which happened.
    """

    OBJECT_SYMBOLS = "object_symbols"
    VECTOR_ORIENTATION = "vector_orientation"
    STANDARD_MATRIX_NAMES = "standard_matrix_names"


class NotationConvention(FrozenModel):
    """One convention a coder can mark a solution against.

    ``coder_guidance`` is required, and it is the field that makes the entry
    codable: ``convention`` states the rule, ``coder_guidance`` states what does
    NOT count as a breach of it. Two coders reading only the rule will disagree
    about the edge, and the double-coded subset (D24) would then measure the
    rubric's vagueness rather than the system's notation.
    """

    id: str
    family: ConventionFamily
    convention: str
    coder_guidance: str
    evidence: dict[str, Any] | None = None


class ExcludedConvention(FrozenModel):
    """A convention the sources do not keep, with the reason it is out."""

    id: str
    reason: str


class NotationRubricError(ValueError):
    """The rubric file could not be read as one."""


class DraftRubricError(NotationRubricError):
    """A draft rubric was loaded without the caller declaring it accepts one."""


class NotationRubric(FrozenModel):
    """A versioned inventory of notational conventions."""

    version: str
    provenance: NotationProvenance
    conventions: tuple[NotationConvention, ...] = Field(min_length=1)
    excluded: tuple[ExcludedConvention, ...] = ()
    measured_from: str | None = None
    measured_on: str | None = None
    validated_by: str | None = None
    validated_on: str | None = None

    @property
    def is_draft(self) -> bool:
        return self.provenance is NotationProvenance.DRAFT


def load_notation_rubric(path: str | Path, *, allow_draft: bool = False) -> NotationRubric:
    """Read a rubric, refusing a draft the caller has not declared it accepts.

    Two refusals beyond the schema's:

    * a **duplicate convention id**, because the id is what a coder's mark and a
      later disagreement are recorded against, and two entries answering to one
      id make a coded sheet unreadable after the fact;
    * an **instructor rubric with no signature**, which would claim the
      instructor's authority for a file nobody signed. A draft needs no
      signature: it does not claim it.
    """
    location = Path(path)
    if not location.is_file():
        raise NotationRubricError(f"no notation rubric at {location}")
    try:
        payload: Any = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise NotationRubricError(f"{location} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise NotationRubricError(f"{location} should hold a mapping")

    try:
        rubric = NotationRubric.model_validate(payload)
    except Exception as exc:
        raise NotationRubricError(f"{location} is not a notation rubric: {exc}") from exc

    seen: set[str] = set()
    for convention in rubric.conventions:
        if convention.id in seen:
            raise NotationRubricError(
                f"{location}: convention id {convention.id!r} appears twice. Coders "
                "record a mark against the id, so two entries sharing one make the "
                "coded sheet impossible to read back."
            )
        seen.add(convention.id)

    if not rubric.is_draft and not (rubric.validated_by and rubric.validated_on):
        raise NotationRubricError(
            f"{location} declares provenance {rubric.provenance.value!r} but carries no "
            "validated_by and validated_on. That provenance claims a person fixed these "
            "conventions; an unsigned file must not make that claim."
        )

    if rubric.is_draft and not allow_draft:
        raise DraftRubricError(
            f"{location} declares provenance 'draft': its conventions were measured from "
            "the corpus because no course notes exist here, so a figure scored against "
            "it is a figure about the textbooks (D25, D50). Pass allow_draft=True to "
            "accept that, and report it with the score."
        )
    return rubric
