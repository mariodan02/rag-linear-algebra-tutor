"""Where a chunker may cut: the stream minus everything D45 excludes.

D45's own words are "excluded from **the corpus that is chunked and indexed**".
That is exclude-first, and it is what this module computes. The first
implementation read it the other way --- chunk the whole stream, then drop any
chunk touching a worked solution --- and the difference was not academic.
Solutions are interleaved with the theory recalls throughout the exercise book,
so at wider windows nearly every chunk straddles a boundary and was discarded,
taking the theorem beside the solution with it:

    chunk_size    chunks dropped    relevant units still reachable
       256            64.5%                    100.0%
       512            70.7%                     90.4%
     1,024            79.5%                     63.5%
     2,048            90.8%                     38.3%

The exclusion therefore grew with the arm, and RQ1 --- whose whole subject is the
comparison between arms --- would have found that large chunks retrieve
catastrophically worse while measuring its own filter. Chunking the complement
regions instead restores reachability to 100% at every size and produces *more*
chunks, because no legitimate text is thrown away.

**Merging is not optional.** Units overlap in this source: `LatexExtractor`
emits prose units filling the gaps between environments, so subtracting excluded
spans one at a time would leave overlapping or negative-length regions. They are
merged first, then inverted.

**Short regions are kept.** On the exercise book 166 of 372 regions are under 256
characters and hold 0.5% of the indexable text --- slivers between adjacent
solutions. Dropping them would need a minimum length, and a threshold that moves
which chunks exist is exactly what D52 refused to put in the index. They cost
nothing and rank nowhere.
"""

from __future__ import annotations

from collections.abc import Sequence

from linalg_rag.types import INDEX_EXCLUDED_ROLES, ExtractedUnit

__all__ = ["indexable_regions", "merge_spans"]


def merge_spans(spans: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Sort and coalesce overlapping or touching half-open spans.

    Touching spans are merged as well as overlapping ones: ``[0, 10)`` and
    ``[10, 20)`` leave no character between them, so reporting two regions would
    invite a chunk boundary at a position the text does not have.
    """
    ordered = sorted((start, end) for start, end in spans if end > start)
    merged: list[list[int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return tuple((start, end) for start, end in merged)


def indexable_regions(
    units: Sequence[ExtractedUnit],
    length: int,
) -> tuple[tuple[int, int], ...]:
    """The spans of ``[0, length)`` holding no unit whose role D45 excludes.

    Half-open and disjoint, in ascending order --- the convention
    `classify_units` uses, so a region can be handed straight to it.

    ``length`` is the document's character-stream length and is required rather
    than derived from the units: the units may not reach the end of the stream,
    and a region list that stopped at the last unit would silently drop the tail.
    """
    if length < 0:
        raise ValueError("length must not be negative")

    excluded = merge_spans(
        [(unit.char_start, unit.char_end) for unit in units if unit.role in INDEX_EXCLUDED_ROLES]
    )
    regions: list[tuple[int, int]] = []
    cursor = 0
    for start, end in excluded:
        if start > cursor:
            regions.append((cursor, min(start, length)))
        cursor = max(cursor, end)
        if cursor >= length:
            break
    if cursor < length:
        regions.append((cursor, length))
    return tuple((start, end) for start, end in regions if end > start)
