"""The detection rule for retrieval attribution, as a declared artefact.

Retrieval attribution asks whether a solution **makes its grounding visible** by
referring explicitly to the course material (D25, §2.9.2). It is the only one of
the four alignment metrics detected automatically rather than coded by a person,
and the thing that kept it unimplemented was never the definition: it was that
the metric needs an inventory of what counts as an explicit reference, and a cue
list living in library code becomes a hidden constant inside every number it
produced --- the argument D16 makes about the verifier's thresholds. Here it does
something worse besides: an undocumented cue list is a definition nobody can
read, while the number it produces looks like a definition somebody agreed on.

So the inventory is a file: versioned, declaring where it came from, and named
in every score it produces through ``AlignmentScore.rubric_version``.

**The provenance gate, and why it is the weaker kind.** A rule may declare
itself ``draft``, and a draft loads only when the caller passes
``allow_draft=True``. This is the gate D26 uses for the syllabus checklist and
it is deliberately weaker than a refusal: what it prevents is not use but
*undeclared* use. A number produced under a draft rule is a number about that
rule, and :attr:`AttributionRule.is_draft` keeps saying so after the load.

**What the shipped rule is, stated plainly.** It is a draft, and it will never
become a transcription. This metric was once described as mirroring the
operationalisation of `schorcht2026onesize`; the paper was read on 2026-08-19
and it codes the same criterion **by hand** --- one of eleven indicators, scored
0/1 by trained human raters against a written manual --- so there is no
inventory in it to transcribe, and its own figure saturates besides (D37). The
comparison with that study is qualitative by construction. ``draft`` therefore
means what it says on any other artefact here: written, not yet reviewed and
declared settled. The provenance that ends it is
:attr:`AttributionProvenance.OWN_OPERATIONALISATION`, and reaching it is a
review rather than a transcription.

**What is matched, and what is not.** The prose of the solution's steps. Formal
claims are excluded: a claim is the mathematics, not the sentence around it, and
matching cues inside one would count a symbol name as a citation. Matching is
case-insensitive and anchored at a word boundary on **both** sides, so ``rank``
does not fire on ``ranking`` and a cue that means to cover a plural has to write
it (``textbooks?``). An earlier version anchored only the leading side and did
fire on ``ranking``: the docstring claimed the property the code did not have,
and the direction of the error was the bad one --- a false positive credits a
solution with grounding it never made.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator

from linalg_rag.types import FrozenModel, Solution

__all__ = [
    "AttributionCue",
    "AttributionProvenance",
    "AttributionRule",
    "AttributionRuleError",
    "CueKind",
    "DraftRuleError",
    "detect_attribution",
    "fired_kinds",
    "load_attribution_rule",
    "solution_prose",
]


class AttributionProvenance(StrEnum):
    """Where the cue inventory came from. Decides what a score means."""

    #: Defined for this project and reviewed as settled. There is no
    #: transcribed-from-a-baseline provenance to reach: the study this metric is
    #: read beside codes its criterion by human raters, so no inventory exists
    #: there to mirror, and the comparison is qualitative (D37).
    OWN_OPERATIONALISATION = "own_operationalisation"
    #: Written for this project and not yet reviewed. Usable, and it makes every
    #: score it produces a draft score.
    DRAFT = "draft"


class CueKind(StrEnum):
    """What sort of reference a cue detects.

    Reported per kind rather than collapsed, because "cites a theorem by name"
    and "says *the course notes*" are different behaviours and a single rate
    would hide which one a system actually does.
    """

    #: Points at the material as an object: "the textbook", "the course notes".
    SOURCE_POINTER = "source_pointer"
    #: Names a numbered or titled result: "Theorem 4.2", "Rouche-Capelli".
    NAMED_RESULT = "named_result"
    #: Points at a location: "chapter 3", "section 2.1".
    LOCATION_POINTER = "location_pointer"


class AttributionCue(FrozenModel):
    """One detectable referring expression.

    The pattern is a regular expression rather than a literal so that a cue can
    cover an inflection or a numbering without one entry per form. It is
    compiled once at load time, which is also where a malformed pattern is
    refused --- a rule file that cannot compile must fail when it is read, not
    on the item that happens to reach it.
    """

    cue_id: str
    kind: CueKind
    pattern: str
    note: str | None = None

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"pattern does not compile: {exc}") from exc
        return value


class AttributionRuleError(ValueError):
    """The rule file could not be read as one."""


class DraftRuleError(AttributionRuleError):
    """A draft rule was loaded without the caller declaring it accepts one."""


class AttributionRule(FrozenModel):
    """A versioned inventory of reference cues."""

    version: str
    provenance: AttributionProvenance
    language: str  # BCP-47-ish tag; reported, never guessed from the text
    cues: tuple[AttributionCue, ...] = Field(min_length=1)
    note: str | None = None

    @property
    def is_draft(self) -> bool:
        return self.provenance is AttributionProvenance.DRAFT

    @field_validator("cues")
    @classmethod
    def _ids_are_unique(cls, value: tuple[AttributionCue, ...]) -> tuple[AttributionCue, ...]:
        seen: set[str] = set()
        for cue in value:
            if cue.cue_id in seen:
                raise ValueError(f"duplicate cue id {cue.cue_id!r}")
            seen.add(cue.cue_id)
        return value

    def compiled(self) -> tuple[tuple[AttributionCue, re.Pattern[str]], ...]:
        """Cues with their compiled patterns, word-anchored at **both** ends and
        case-insensitive.

        Anchoring is applied here rather than left to each pattern so that a rule
        file cannot half-apply it: an inventory where some cues match inside
        words and some do not would produce a rate nobody could interpret.

        DESIGN: the trailing ``\\b`` is not symmetry for its own sake. With only a
        leading one, ``rank`` fired on ``ranking`` and ``testo`` on
        ``testolina`` --- **false positives**, and a false positive here reports
        grounding that the solution never made, which is the direction of error
        this metric must not have. The cost is that inflection stops being
        implicit: a cue that should cover a plural has to say so
        (``textbooks?``, ``libr[oi]``), which is the right place for it, since
        the whole point of D37 is that the inventory is declared rather than
        conjured by library code.
        """
        return tuple(
            (cue, re.compile(rf"\b(?:{cue.pattern})\b", re.IGNORECASE)) for cue in self.cues
        )


def load_attribution_rule(path: str | Path, *, allow_draft: bool = False) -> AttributionRule:
    """Read a cue inventory, refusing a draft the caller did not accept.

    ``allow_draft`` defaults to ``False`` so the caveat is opted into rather than
    inherited. It does not weaken anything else: a malformed file, a duplicate
    cue id or a pattern that does not compile still raises.
    """
    location = Path(path)
    if not location.is_file():
        raise AttributionRuleError(f"no attribution rule at {location}")
    try:
        payload: Any = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise AttributionRuleError(f"{location} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise AttributionRuleError(f"{location} should hold a mapping")

    try:
        rule = AttributionRule.model_validate(payload)
    except ValueError as exc:
        raise AttributionRuleError(f"{location} is not a valid attribution rule: {exc}") from exc

    if rule.is_draft and not allow_draft:
        raise DraftRuleError(
            f"{location} declares provenance 'draft': its cues were written for this "
            "project and have not been reviewed and declared settled, so a score "
            "computed against it is a score about this inventory. Pass "
            "allow_draft=True to use it anyway --- the score will keep saying it is a "
            "draft score."
        )
    return rule


def solution_prose(solution: Solution) -> str:
    """The text a cue may be found in: the statements of the steps.

    Formal claims are excluded on purpose. A claim is the mathematics, not the
    sentence around it, and matching cues inside one would count a symbol name
    as a citation.

    This states *which* text is searched. It is not what detection runs over:
    :func:`~linalg_rag.evaluation.alignment.retrieval_attribution` matches each
    statement separately, because the newline joined here is whitespace to every
    pattern and a cue could otherwise span two steps.
    """
    return "\n".join(step.statement for step in solution.steps)


def detect_attribution(text: str, rule: AttributionRule) -> tuple[str, ...]:
    """The ids of every cue that fires, in the rule's own order.

    Returns ids rather than a count or a boolean so the caller can report *which*
    reference the solution made. A rate over kinds is recoverable from this; the
    reverse is not.
    """
    return tuple(cue.cue_id for cue, pattern in rule.compiled() if pattern.search(text))


def fired_kinds(cue_ids: Sequence[str], rule: AttributionRule) -> tuple[CueKind, ...]:
    """The distinct kinds among the cues that fired, in enum order."""
    by_id = {cue.cue_id: cue.kind for cue in rule.cues}
    fired = {by_id[cue_id] for cue_id in cue_ids if cue_id in by_id}
    return tuple(kind for kind in CueKind if kind in fired)
