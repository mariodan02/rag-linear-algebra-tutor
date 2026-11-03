"""Reading the syllabus checklist, and refusing to read an unvalidated one.

Syllabus conformity is measured against a list of what the course teaches, never
against the corpus: a textbook covers more than any single delivery, so corpus
coverage is not evidence of curricular fit. That rule is easy to state and easy
to erode, because the cheapest way to obtain a checklist is to harvest one from
the chapter headings --- which would turn the metric into "is this in the book",
a question it can answer trivially and which is not the one being asked.

So the validation gate is **mechanical rather than conventional**:
:func:`load_checklist` refuses a file whose ``validated_by`` or ``validated_on``
is unset. A draft nobody has checked cannot be scored against by accident, and
the refusal names what is missing.

**Provisional checklists.** Waiting for the instructor blocks every downstream
metric, so a corpus-derived draft is allowed --- under a declaration. A file
saying ``provenance: corpus_derived`` loads only when the caller passes
``allow_provisional=True``, and the checklist it returns answers ``True`` to
:attr:`SyllabusChecklist.is_provisional`, so a run that used one can say so.
This is a weaker gate than a refusal and it is meant to be: what it prevents is
not use but *undeclared* use, which is the failure that would put a number
measuring the textbook into a chapter about the curriculum. The two states are
kept apart in the type rather than in a convention, because a convention is what
erodes when a deadline arrives.

Ids are the load-bearing part. ``EvaluationItem.syllabus_refs`` points into this
file by id, so an id is a promise: renaming one silently orphans every item that
referenced it, and duplicated ids make a reference ambiguous. Both are refused
here rather than discovered at reporting time.
"""

from __future__ import annotations

import datetime as dt
import unicodedata
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import Field, model_validator

from linalg_rag.types import FrozenModel

__all__ = [
    "ChecklistError",
    "ProvisionalChecklistError",
    "SyllabusChecklist",
    "SyllabusEntry",
    "SyllabusKind",
    "SyllabusProvenance",
    "UnvalidatedChecklistError",
    "load_checklist",
]


class ChecklistError(ValueError):
    """The checklist file could not be read as one."""


class UnvalidatedChecklistError(ChecklistError):
    """The checklist exists but nobody has checked it against the syllabus.

    Separate from a malformed file because the remedy is different: this one is
    not fixed by editing YAML, it is fixed by a person reading the syllabus.
    """


class ProvisionalChecklistError(ChecklistError):
    """The checklist declares itself corpus-derived and the caller did not ask.

    Distinct from :class:`UnvalidatedChecklistError`: there *is* a usable list
    here, and the caller may go ahead. What is refused is doing so silently,
    because the results then have to be reported as measuring the textbook.
    """


class SyllabusProvenance(StrEnum):
    """Where the checklist's contents came from.

    Not cosmetic: it decides what a conformity number means. Against an
    instructor's list, an out-of-syllabus invocation is a finding about the
    system; against a corpus-derived one it may equally be a gap in the list.
    """

    #: Compiled or corrected by whoever teaches the course. The only provenance
    #: that supports reporting syllabus conformity without a caveat.
    INSTRUCTOR = "instructor"
    #: Harvested from the textbooks by `scripts/harvest_syllabus_draft.py`.
    #: Stands in for the real thing while it does not exist.
    CORPUS_DERIVED = "corpus_derived"


class SyllabusKind(StrEnum):
    """What sort of thing a solution would be invoking."""

    THEOREM = "theorem"
    DEFINITION = "definition"
    METHOD = "method"
    NOTATION = "notation"


#: The GAL exercise book's own index categories, mapped onto the kinds above.
#: A corollary and a lemma are theorems here: what matters downstream is whether
#: a solution may invoke the result, not its rank in the exposition.
#:
#: Lives beside the checklist rather than with the LaTeX reading primitives,
#: because what an index category *means* for a curriculum is a checklist
#: question and ingestion should not acquire an opinion about it.
KIND_OF_CATEGORY: dict[str, SyllabusKind] = {
    "Teorema": SyllabusKind.THEOREM,
    "Proposizione": SyllabusKind.THEOREM,
    "Corollario": SyllabusKind.THEOREM,
    "Lemma": SyllabusKind.THEOREM,
    "Definizione": SyllabusKind.DEFINITION,
    "Algoritmo": SyllabusKind.METHOD,
}


def checklist_id(category: str, name: str, *, slug: str | None = None) -> str | None:
    """The id a checklist entry with this category and name would carry.

    One rule, in one place, because two consumers derive it: the harvest that
    *writes* the checklist and the evaluation-set builder that resolves a
    citation *into* it. If they computed it differently the references would
    simply not resolve, and a reference that resolves to nothing is
    indistinguishable from a result nobody cited.

    ``None`` when the category is not one the checklist classifies --- an
    unknown category is not a reason to invent an id.
    """
    kind = KIND_OF_CATEGORY.get(category.strip())
    if kind is None:
        return None
    if slug is None:
        from linalg_rag.ingestion.latex_index import slugify

        slug = slugify(name)
    return f"{kind.value}_{slug}"


class SyllabusEntry(FrozenModel):
    """One result the course teaches."""

    id: str
    name: str
    kind: SyllabusKind
    topic: str | None = None
    #: Other names a solution may use for the same result. A matcher that knows
    #: one spelling reports every other as out-of-syllabus, so these carry more
    #: weight than their length suggests.
    aliases: tuple[str, ...] = ()
    #: Optional and **not scored**. Chapter 2 defines syllabus conformity as a
    #: question of scope; whether a result taught later in the term should also
    #: count as a violation is open (D25). The field exists so that answering it
    #: does not require a format change.
    taught_after: str | None = None

    @model_validator(mode="after")
    def _check_id(self) -> Self:
        if not self.id or not self.id.strip():
            raise ValueError("a checklist entry needs a non-empty id")
        if self.id != self.id.strip():
            raise ValueError(f"id {self.id!r} has surrounding whitespace")
        return self

    def matches(self, text: str) -> bool:
        """Whether ``text`` names this result, under the names it is known by.

        Case-insensitive, whitespace-normalised and **Unicode-normalised**,
        because the difference between "Rouche-Capelli" and "rouche  capelli" is
        a fact about typing rather than about the curriculum --- and so is the
        difference between the two encodings of "Ortogonalit\u00e0". Nothing
        cleverer is attempted here: fuzzy matching would decide borderline cases
        silently, and a borderline case is exactly what an alias should be added
        for.

        The Unicode form was missing and the omission had a direction. 20 of the
        checklist's 259 entries carry an accented character; the sources decode
        from ISO-8859-1 to precomposed (NFC) forms, but text arriving from
        another pipeline may be decomposed, and `"Ortogonalit\u00e0"` written with a
        combining acute compared unequal to the same word on the page. A name
        that fails to match is counted as an out-of-syllabus invocation, so the
        metric would have **inflated its violation count** --- the same failure
        D26 names for a missing alias, arriving without one.
        """
        wanted = _normalise(text)
        return any(_normalise(name) == wanted for name in (self.name, *self.aliases))


def _normalise(text: str) -> str:
    """Fold the differences that are about typing, and none that are not.

    NFC rather than NFKC: the compatibility folding would also merge
    superscripts, ligatures and the like, which in mathematical names are
    distinctions rather than noise. `verification/symbols.py` makes the opposite
    choice deliberately, for symbol names, where a homoglyph is an attack.
    """
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


class SyllabusChecklist(FrozenModel):
    """The validated list of what the course teaches."""

    version: int = Field(ge=1)
    course: str
    #: Required, with no default. A default would decide, for a file that forgot
    #: to say, the one thing that changes how its numbers must be reported.
    provenance: SyllabusProvenance
    validated_by: str | None = None
    validated_on: dt.date | None = None
    academic_year: str | None = None
    entries: tuple[SyllabusEntry, ...] = ()

    @property
    def is_provisional(self) -> bool:
        """Whether results scored against this list carry the corpus caveat."""
        return self.provenance is SyllabusProvenance.CORPUS_DERIVED

    @model_validator(mode="after")
    def _check_provenance_matches_validation(self) -> Self:
        """Keep the declaration and the evidence for it from drifting apart.

        Both directions are refused. An instructor checklist with nobody named
        is the original hole. A corpus-derived one carrying a validator is worse
        than either: it is a harvested list wearing a person's name, and the
        caveat would be dropped on the strength of it.
        """
        fields = ("validated_by", "validated_on")
        stated = [field for field in fields if getattr(self, field) is not None]
        if self.provenance is SyllabusProvenance.INSTRUCTOR and len(stated) < 2:
            raise ValueError(
                "provenance is `instructor` but validated_by/validated_on are not both set"
            )
        if self.provenance is SyllabusProvenance.CORPUS_DERIVED and stated:
            raise ValueError(
                f"provenance is `corpus_derived` but {' and '.join(stated)} is set: a "
                "harvested list cannot claim validation. If a person has gone through "
                "it, change provenance to `instructor`."
            )
        return self

    @model_validator(mode="after")
    def _check_ids_are_unique(self) -> Self:
        ids = [entry.id for entry in self.entries]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(
                f"duplicate checklist ids {duplicates}: `syllabus_refs` points at an id, "
                "so a repeated one makes a reference ambiguous"
            )
        return self

    def get(self, entry_id: str) -> SyllabusEntry | None:
        return next((e for e in self.entries if e.id == entry_id), None)

    def find(self, text: str) -> SyllabusEntry | None:
        """The entry ``text`` names, or ``None`` if the course does not teach it.

        Answers the *scope* question --- is this result part of the course ---
        for which any match will do, so a name shared by several entries
        (``"Distanza di due rette sghembe"``, once the harvest's ``- Metodo n``
        suffixes are stripped) resolves to the first and the answer is the same
        either way.

        It is therefore **not** the method to attribute an invocation to a
        particular entry: doing that through here would charge every invocation
        of a shared name to whichever sibling happens to come first in the file
        and report the others as never used. Use :meth:`find_all` for that.

        ``None`` is the out-of-syllabus signal, and it is deliberately not
        distinguished here from "the checklist is missing an alias". Telling
        those apart is a job for whoever reads the results: a metric that
        guessed would report a gap in the checklist as a finding about the
        system.
        """
        return next((entry for entry in self.entries if entry.matches(text)), None)

    def find_all(self, text: str) -> tuple[SyllabusEntry, ...]:
        """Every entry ``text`` names, in file order.

        More than one is normal rather than a defect in the list: the exercise
        book indexes several procedures for one task under ``- Metodo 1``,
        ``- Metodo 2``, and a solution invoking the task by name has not said
        which. Returning all of them keeps that ambiguity visible to whatever is
        counting, instead of resolving it by position.
        """
        return tuple(entry for entry in self.entries if entry.matches(text))

    def ambiguous_names(self) -> dict[str, tuple[str, ...]]:
        """Names answered to by more than one entry, mapped to those entries' ids.

        A review aid for whoever corrects the checklist. Harmless siblings and a
        genuine mis-merge --- one alias attached to two unrelated results --- are
        indistinguishable from the outside, and only the second is a defect, so
        this reports rather than repairs.
        """
        by_name: dict[str, list[str]] = {}
        for entry in self.entries:
            for name in (entry.name, *entry.aliases):
                by_name.setdefault(_normalise(name), []).append(entry.id)
        return {name: tuple(ids) for name, ids in by_name.items() if len(ids) > 1}

    def unknown_references(self, refs: Sequence[str]) -> list[str]:
        """Which of ``refs`` name no entry. For validating an evaluation set."""
        known = {entry.id for entry in self.entries}
        return sorted(set(refs) - known)


def load_checklist(path: str | Path, *, allow_provisional: bool = False) -> SyllabusChecklist:
    """Read a checklist, refusing one whose provenance the caller did not accept.

    The refusal is the point. An unvalidated draft assembled from the corpus
    would make syllabus conformity measure the textbook rather than the course,
    and the failure would be invisible in the results --- every invocation would
    look in-syllabus, and the metric would report zero violations while
    measuring nothing.

    ``allow_provisional`` opens the narrower door: a file that *declares* itself
    corpus-derived may be used while the instructor's list does not exist. It
    defaults to ``False`` so that the caveat is opted into rather than
    inherited, and the returned checklist keeps saying what it is through
    :attr:`SyllabusChecklist.is_provisional`. It does not weaken the gate on a
    file that claims to be validated and is not: that still raises.
    """
    location = Path(path)
    if not location.is_file():
        raise ChecklistError(f"no checklist at {location}")
    try:
        payload: Any = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ChecklistError(f"{location} is not valid YAML: {exc}") from exc
    if payload is None:
        raise UnvalidatedChecklistError(
            f"{location} is empty. It has to be compiled from the syllabus and checked "
            "by whoever teaches the course; harvesting it from the textbooks would make "
            "the metric measure the corpus instead of the curriculum."
        )
    if not isinstance(payload, Mapping):
        raise ChecklistError(f"{location} should hold a mapping, got {type(payload).__name__}")

    provenance = payload.get("provenance")
    if provenance == SyllabusProvenance.CORPUS_DERIVED:
        if not allow_provisional:
            raise ProvisionalChecklistError(
                f"{location} declares `provenance: corpus_derived`: it was harvested from "
                "the textbooks, and a textbook covers more than the course does. Scored "
                "against it, syllabus conformity measures the book. Pass "
                "allow_provisional=True to use it anyway, and report the results as "
                "provisional."
            )
    else:
        missing = [field for field in ("validated_by", "validated_on") if not payload.get(field)]
        if missing:
            raise UnvalidatedChecklistError(
                f"{location} has no {' and no '.join(missing)}, so nobody has confirmed it "
                "against the syllabus. Syllabus conformity scored against an unvalidated "
                "list would report zero violations while measuring nothing. Set both once a "
                "person has actually gone through it, or run "
                "`scripts/harvest_syllabus_draft.py` for a declared provisional draft."
            )
    try:
        return SyllabusChecklist.model_validate(payload)
    except ValueError as exc:
        raise ChecklistError(f"{location} is not a well-formed checklist: {exc}") from exc
