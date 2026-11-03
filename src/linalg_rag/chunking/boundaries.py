"""Chunk boundary accounting: which units a span preserves, and which it cuts.

Shared by every chunker so that RQ1 compares strategies on identically computed
numbers. If each strategy did its own accounting, a difference in the metric
could be a difference in the bookkeeping rather than in the strategy --- which
would quietly invalidate the comparison the whole research question rests on.
"""

from __future__ import annotations

from collections.abc import Sequence

from linalg_rag.types import ContainedUnit, ExtractedUnit, SeveranceSide, SeveredUnit

__all__ = ["classify_units"]


def classify_units(
    units: Sequence[ExtractedUnit],
    char_start: int,
    char_end: int,
) -> tuple[tuple[ContainedUnit, ...], tuple[SeveredUnit, ...]]:
    """Split ``units`` into those wholly inside ``[char_start, char_end)`` and those cut.

    Conventions, stated explicitly because the metric depends on them:

    * the chunk span is half-open, ``[char_start, char_end)``;
    * a unit is *contained* when its whole span lies inside the chunk span;
    * a unit is *severed* when the two spans overlap in at least one character
      but the unit is not contained --- touching at an endpoint is not overlap;
    * a zero-length unit can only ever be contained, never severed;
    * ``side`` names the part of the unit that is **missing** from the chunk:
      ``HEAD`` when the chunk starts inside the unit, ``TAIL`` when it ends
      inside it, ``BOTH`` when the unit is larger than the chunk on both sides.

    Both halves record the unit's **role** (D54). Severance always did;
    containment did not until D45 needed it, and the asymmetry hid the commoner case: a chunk
    that swallows a worked solution whole reports it as contained, so an index
    given only chunks could not see the very thing D45 excludes.
    """
    if char_end < char_start:
        raise ValueError("char_end must not precede char_start")

    contained: list[ContainedUnit] = []
    severed: list[SeveredUnit] = []

    for unit in units:
        unit_start, unit_end = unit.char_start, unit.char_end

        if unit_start >= char_start and unit_end <= char_end:
            contained.append(ContainedUnit(unit_id=unit.unit_id, role=unit.role))
            continue

        overlap_start = max(unit_start, char_start)
        overlap_end = min(unit_end, char_end)
        if overlap_end <= overlap_start:
            continue  # disjoint, or touching at an endpoint only

        head_missing = unit_start < char_start
        tail_missing = unit_end > char_end
        if head_missing and tail_missing:
            side = SeveranceSide.BOTH
        elif head_missing:
            side = SeveranceSide.HEAD
        else:
            side = SeveranceSide.TAIL

        severed.append(
            SeveredUnit(
                unit_id=unit.unit_id,
                role=unit.role,
                side=side,
                retained_characters=overlap_end - overlap_start,
                unit_characters=unit_end - unit_start,
            )
        )

    return tuple(contained), tuple(severed)
