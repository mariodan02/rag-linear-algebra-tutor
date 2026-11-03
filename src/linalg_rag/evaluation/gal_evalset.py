"""Reading the GAL evaluation set, and refusing to read an uncurated one.

`scripts/build_gal_evalset.py` derives everything the exercise book's markup
states: the grouping, the letter keying a solution to its sub-question, the
labels each solution cites. It does **not** derive the verifiability stratum, and
this module is what stops that gap being filled by accident.

**Why the stratum cannot be derived.** §2.7.3 makes it a property of the item
"fixed when the item is curated", and D1 rests on the partition not shifting
between runs, because correctness is reported per stratum and a certified
measurement must never be averaged into a judged one. A stratum guessed from
surface cues would put an inference inside the very thing that decides how a
number is reported --- and, unlike a wrong claim, it would not look wrong.

So the gate is mechanical, in two parts, and both matter:

* the file needs `validated_by` and `validated_on`, as the syllabus checklist
  does (D26) --- nobody has gone through 312 items yet;
* **each item** needs a stratum. A file-level gate alone would let a curator
  sign off having stratified half of them, and the unstratified half would load
  with whatever default the code chose.

`EvaluationItem` carries metadata only. Problem and solution text stay under
`eval_sets/gal/problems/` and `solutions/`, which `.gitignore` covers, and are
reached through `ContentRef` at run time.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from linalg_rag.evaluation.strata import require_curation
from linalg_rag.types import ContentRef, EvaluationItem, VerifiabilityStratum

__all__ = [
    "GalEvalSetError",
    "UncuratedItemError",
    "UnvalidatedEvalSetError",
    "load_gal_items",
]


class GalEvalSetError(ValueError):
    """The evaluation set file could not be read as one."""


class UnvalidatedEvalSetError(GalEvalSetError):
    """Nobody has curated the file. Not fixed by editing YAML but by a person."""


class UncuratedItemError(GalEvalSetError):
    """An item carries no stratum.

    Separate from the file-level refusal because it survives a curator who
    signed the header and stratified only part of the set --- which is the
    likelier failure once 312 items are in front of someone.
    """


def load_gal_items(path: str | Path) -> tuple[EvaluationItem, ...]:
    """Read the curated evaluation set, or refuse with the reason.

    Each `ContentRef` is built **relative to the content root**, as
    `ContentRef.relative_path` documents --- ``problems/<id>.tex``, not
    ``eval_sets/gal/problems/<id>.tex``. This function used to take a
    ``content_root`` and prepend it, which made every ref carry the root that
    `ContentRef.resolve` prepends again: nothing had ever resolved a GAL ref, so
    the doubled path could not surface until a harness read one.
    """
    location = Path(path)
    if not location.is_file():
        raise GalEvalSetError(f"no evaluation set at {location}")
    try:
        payload: Any = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise GalEvalSetError(f"{location} is not valid YAML: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise GalEvalSetError(f"{location} should hold a mapping")

    # The same two-part gate the benchmark stratifications use, and the same
    # implementation: two refusals that mean the same thing must not be able to
    # drift apart (D35).
    require_curation(payload, location, error=UnvalidatedEvalSetError)

    raw_items: Sequence[Any] = payload.get("items") or ()
    items: list[EvaluationItem] = []
    for entry in raw_items:
        if not isinstance(entry, Mapping):
            raise GalEvalSetError(f"{location}: an item should be a mapping")
        item_id = str(entry.get("item_id", ""))
        stratum = entry.get("stratum")
        if stratum is None:
            raise UncuratedItemError(
                f"{location}: item {item_id!r} has no stratum. Every item needs one "
                "individually --- a header signed over a half-stratified set would "
                "otherwise load, and the rest would take whatever default the code chose."
            )
        try:
            items.append(
                EvaluationItem(
                    item_id=item_id,
                    topic=str(entry.get("topic", "")),
                    # The resolved citations (D31). Dropping them here left the
                    # 287 items that carry them looking like items that cite
                    # nothing, and syllabus conformity would have had no ground
                    # truth to be measured against on the very set built for it.
                    syllabus_refs=tuple(entry.get("syllabus_refs") or ()),
                    stratum=VerifiabilityStratum(stratum),
                    problem_ref=ContentRef(relative_path=f"problems/{item_id}.tex"),
                    reference_solution_ref=(
                        ContentRef(relative_path=f"solutions/{item_id}.tex")
                        if entry.get("n_solutions")
                        else None
                    ),
                )
            )
        except ValueError as exc:
            raise GalEvalSetError(f"{location}: item {item_id!r} is malformed: {exc}") from exc
    return tuple(items)


def validation_date(payload: Mapping[str, Any]) -> dt.date | None:
    """The curation date, when the file carries one. For reporting."""
    value = payload.get("validated_on")
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value)) if value else None
