"""Reading a curated stratification, and refusing to invent one (D35).

An external benchmark arrives with no verifiability stratum. U-MATH ships a
prose ``golden_answer``; UGMathBench ships an ``answer_type`` that describes the
*shape* of the answer. Neither is §2.7.3's partition, which classifies what can
be **certified** about an item and is fixed when the item is curated.

**Why it may not be derived.** Correctness is reported per (stratum,
instrument) and never aggregated (D1), so the partition decides how every number
is read. Two derivations are tempting and both are wrong in the same way:

* from what the CAS managed to decide (``answer_outcome`` verified -> FULLY):
  the partition would then move with the instrument's performance, and a
  verifier that got better would appear to make the corpus more verifiable;
* from the ``ReferenceKind`` the adapter produced (D27): that records what the
  adapter could *read*, which is a fact about the adapter.

So the stratification is an input. When one exists it is read from here; when
one does not, the harness runs and writes down that no stratified report exists
(see ``benchmarks.run_umath_experiment``) rather than producing a plausible one.

The gate is the same two-part gate the GAL evaluation set uses --- a signed file
**and** an entry for every item --- because the failure it guards against is the
same: a curator who signs the header and stratifies half the set.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from linalg_rag.types import VerifiabilityStratum

__all__ = [
    "StratificationError",
    "UnstratifiedItemError",
    "collapse_to_item",
    "load_stratification",
    "require_curation",
    "require_stratum",
]


class StratificationError(ValueError):
    """The stratification file could not be read as one."""


class UnstratifiedItemError(StratificationError):
    """An item the run scored is absent from the stratification.

    Raised at reporting time rather than silently skipping: an item missing from
    the map is an item whose correctness has nowhere to be reported, and
    dropping it would shrink a denominator without saying so.
    """


def require_curation(
    payload: Mapping[str, Any],
    location: Path | str,
    *,
    error: type[ValueError] = StratificationError,
) -> None:
    """Refuse a file nobody has signed.

    Shared by the GAL evaluation set and the benchmark stratifications: both
    carry a decision a person has to make, and a single implementation is what
    keeps the two refusals saying the same thing. ``error`` lets each caller keep
    its own exception type --- the *message* is what must not drift, not the
    class a caller catches.
    """
    missing = [field for field in ("validated_by", "validated_on") if not payload.get(field)]
    if not missing:
        return
    raise error(
        f"{location} has no {' and no '.join(missing)}. The verifiability stratum is a "
        "curation decision (§2.7.3) and correctness is reported per stratum (D1), so an "
        "uncurated file must not be scored against."
    )


def load_stratification(path: str | Path) -> dict[str, VerifiabilityStratum]:
    """Read ``item_id -> stratum`` from a signed YAML file.

    Expected shape::

        validated_by: G. Albano
        validated_on: 2026-09-01
        strata:
          umath_0012: fully_verifiable
          umath_0013: not_verifiable

    Every value must name a member of :class:`VerifiabilityStratum`; an
    unrecognised one raises rather than falling back, because a typo that
    defaulted would put items in a stratum nobody chose.
    """
    location = Path(path)
    if not location.is_file():
        raise StratificationError(f"no stratification file at {location}")
    try:
        payload: Any = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise StratificationError(f"{location} is not valid YAML: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise StratificationError(f"{location} should hold a mapping")

    require_curation(payload, location)

    entries = payload.get("strata")
    if not isinstance(entries, Mapping) or not entries:
        raise StratificationError(
            f"{location} carries no `strata` mapping. A signed file with no entries "
            "stratifies nothing, and loading it would report an empty partition as a "
            "curated one."
        )

    resolved: dict[str, VerifiabilityStratum] = {}
    for item_id, value in entries.items():
        try:
            resolved[str(item_id)] = VerifiabilityStratum(value)
        except ValueError as exc:
            allowed = ", ".join(s.value for s in VerifiabilityStratum)
            raise StratificationError(
                f"{location}: item {item_id!r} names an unknown stratum {value!r}; "
                f"expected one of {allowed}"
            ) from exc
    return resolved


def require_stratum(item_ids: Iterable[str], strata: Mapping[str, VerifiabilityStratum]) -> None:
    """Raise unless every scored item carries a curated stratum.

    Called once before any record is built, so the refusal names the whole gap
    instead of stopping at the first item.
    """
    missing = sorted({item_id for item_id in item_ids if item_id not in strata})
    if not missing:
        return
    shown = ", ".join(missing[:5])
    suffix = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
    raise UnstratifiedItemError(
        f"{len(missing)} scored items have no curated stratum: {shown}{suffix}. Each item "
        "needs one individually --- a header signed over a half-stratified set would "
        "otherwise report a partition nobody completed."
    )


#: How certifiable a stratum is, most first. Used only to collapse a
#: per-variant partition onto the unit that is actually reported.
_CERTIFIABILITY: tuple[VerifiabilityStratum, ...] = (
    VerifiabilityStratum.FULLY,
    VerifiabilityStratum.PARTIALLY,
    VerifiabilityStratum.NOT,
)


def collapse_to_item(
    strata: Mapping[str, VerifiabilityStratum], *, separator: str = ":v"
) -> dict[str, VerifiabilityStratum]:
    """A per-variant partition, read at the unit the report uses: the item.

    **Why this exists** (D86). UGMathBench's stratification is keyed per variant
    --- three per item, and two items genuinely differ between their variants ---
    while `ugmath_correctness_records` writes **one row per item**, because D9
    says the three variants are one item and `effective_accuracy` is a single
    figure over all three. The two are both right and they do not meet: a
    lookup by item id against variant keys finds nothing, and the run refuses
    with D35's message after having done all the work.

    **The rule is D3's, at the level of the partition.** An item's row can be no
    better certified than its least certifiable variant, because
    `effective_accuracy` is `True` only when *every* variant verified. So the
    weakest wins, the same way the worst outcome governs a step with several
    claims. It is a reduction of a curated partition to the reported unit, never
    a derivation of one: no run output is read here, which is what D35 forbids.

    Keys without the separator are returned unchanged, so a file already keyed
    by item passes through and the caller does not have to know which it has.
    """
    collapsed: dict[str, VerifiabilityStratum] = {}
    for key, stratum in strata.items():
        item_id = key.split(separator, 1)[0]
        seen = collapsed.get(item_id)
        if seen is None or _CERTIFIABILITY.index(stratum) > _CERTIFIABILITY.index(seen):
            collapsed[item_id] = stratum
    return collapsed
