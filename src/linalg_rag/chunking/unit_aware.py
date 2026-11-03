"""Structure-aware chunking: RQ1's two treatment arms (D56).

RQ1 asks whether structure-aware strategies beat fixed-size windows on a
mathematical course corpus. Until now only the baseline existed, so the question
had a control and no treatment. This module is the treatment, in two arms that
differ by exactly one rule --- which is what makes the difference between them
attributable to that rule rather than to two segmentation philosophies.

**Arm A, `unit_atomic`.** Cut at unit boundaries. Merge consecutive units while
the total stays under the budget, and fall back to fixed-size windowing *inside*
any single unit longer than the budget, because more than a third of the theory
book reaches a chunker as undifferentiated prose and a strategy that could not
cut prose would emit one chunk the size of a chapter.

**Arm B, `unit_couples`.** Arm A, plus: do not cut between the members of an
adjacent `DIDACTIC_PAIRS` couple, even where that overshoots the soft budget,
up to a hard ceiling.

**Why a couple rule is worth an arm.** `scripts/corpus_stats.py` measured the
ground it stands on: 45.1% of theorems are immediately followed by a proof and
the couple runs a median of 750 characters, so preserving one has a known cost;
definition->example is 11.9%, so the didactic triple is present but not regular
and no boundary rule can recover the couples the text does not place adjacently.
Arm B is therefore a bounded hypothesis, and the measurement that motivates it is
also the measurement that limits what it can achieve.

**Adjacency is text order, not a relation.** D11 refuses to infer `PROOF_OF`
from adjacency; declining to cut between two units claims only that they sit next
to each other. `chunking.couples` is shared with the statistic that measured
them, so the strategy and the number describing it cannot disagree.

**One class, two names.** Two classes would be two sets of boundary bookkeeping
that could drift, which is the thing `chunking.boundaries` exists to prevent.
``preserve_couples`` selects the arm and fixes ``strategy_name``, so the arms
have distinct chunk ids and can share an index without colliding.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from linalg_rag.chunking.boundaries import classify_units
from linalg_rag.chunking.couples import couple_spans
from linalg_rag.config import describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import ChunkingOutput
from linalg_rag.types import Chunk, ComponentProvenance, ExtractedUnit, SourceDocument

__all__ = ["UnitAwareChunker"]


class _Segment(NamedTuple):
    """A stretch of one region that no admissible cut falls inside."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


def _check_couple_settings(
    *, preserve_couples: bool, couple_ceiling: int | None, max_characters: int
) -> None:
    """Refuse a couple configuration that cannot mean what it says.

    Three refusals, each naming what would otherwise be measured instead of the
    rule: a ceiling nobody reads states a bound the arm does not honour; no
    ceiling lets one pathological couple emit a chunk no encoder can read, so
    the arm would measure truncation; and a ceiling below the budget can never
    bind, so the arm would silently be arm A under arm B's name.
    """
    if couple_ceiling is not None and not preserve_couples:
        raise ValueError(
            "couple_ceiling is set but preserve_couples is False, so nothing "
            "would read it. Leaving it in a config would state a bound this arm "
            "does not honour."
        )
    if not preserve_couples:
        return
    if couple_ceiling is None:
        raise ValueError(
            "preserve_couples requires an explicit couple_ceiling: without a "
            "bound, one pathological couple emits a chunk no encoder can read, "
            "and the arm would be measuring truncation."
        )
    if couple_ceiling < max_characters:
        raise ValueError(
            f"couple_ceiling ({couple_ceiling}) must be at least max_characters "
            f"({max_characters}); a ceiling below the budget can never bind"
        )


@register_component("chunker", "unit_aware")
class UnitAwareChunker:
    """Merge whole structural units up to a budget; window only what overflows.

    Implements :class:`linalg_rag.protocols.Chunker`.

    DESIGN: the budget is measured in **characters**, exactly as the baseline
    measures its window, and for the same reason --- the embedding model is an
    RQ1 variable, so a token budget would make the treatment move with the arm's
    tokeniser and the two would no longer be chunked comparably (P9).
    ``size_unit="tokens"`` is accepted and refused so the decision surfaces.

    DESIGN: there is no minimum chunk length. A region shorter than the budget
    yields one short chunk, and 166 of the exercise book's 372 indexable regions
    are under 256 characters. Dropping or absorbing them would need a threshold
    that moves which chunks exist, which D52 refused for the index and which
    would be indefensible here for the same reason: it would differ across arms.

    DESIGN: ``overflow_allowance`` is the fourth arm (D75). Zero --- the default,
    and what arms A and B declare --- is the packer that stops *before*
    overflowing, which fills the budget to about half and therefore competes with
    the baseline on less text than the baseline gets. A positive value lets one
    chunk exceed the budget by that many characters rather than sever the unit
    that nearly fits.

    **The value is measured, not chosen.** An overflow can never exceed the
    budget --- a unit longer than it is windowed before this rule is consulted ---
    so the allowance is a fraction of the budget with a natural ceiling at 1.0.
    On both books, the units this packer currently drops overflow by at most 10%
    of the budget in 22--41% of cases, 25% in 51--70%, and 50% in 85--93%. The
    configured arm takes **25%**: it recovers the majority at every budget in the
    sweep while bounding any chunk at 1.25x, so the arm cannot come out ahead
    merely by being systematically larger --- which is the confound
    ``unit_atomic_matched_fill`` exists to measure separately.

    ``overlap`` applies **only inside the fixed-size fallback**, where this
    strategy is cutting arbitrarily and the baseline's argument for overlap
    applies unchanged. Set it to the baseline's ratio when the arms are compared,
    or the difference between them includes an overlap difference on exactly the
    text where both behave identically. It is never applied between units: two
    adjacent chunks that each end on a boundary need no seam.
    """

    component_name = "chunker"

    def __init__(
        self,
        max_characters: int,
        *,
        preserve_couples: bool = False,
        couple_ceiling: int | None = None,
        overlap: int = 0,
        overflow_allowance: int = 0,
        size_unit: str = "characters",
    ) -> None:
        if size_unit != "characters":
            raise NotImplementedError(
                f"size_unit={size_unit!r} is not implemented. The budget is measured "
                "in CHARACTERS by decision (docs/DECISIONS.md, D102, closing P9): the "
                "token rate spans 0.33 to 0.59 per chunk and spans it equally in this "
                "arm and in the baseline, so the unit cancels where the comparison is "
                "made."
            )
        if max_characters < 1:
            raise ValueError(f"max_characters must be >= 1, got {max_characters}")
        if overlap < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")
        if overflow_allowance < 0:
            raise ValueError(f"overflow_allowance must be >= 0, got {overflow_allowance}")
        if overflow_allowance > max_characters:
            # Not a taste limit. A segment longer than the budget is windowed
            # before this rule is consulted, so an overflow can never exceed the
            # budget; an allowance above it would be a number that cannot bind,
            # and a parameter that cannot bind reads as a policy when it is
            # nothing.
            raise ValueError(
                f"overflow_allowance ({overflow_allowance}) may not exceed max_characters "
                f"({max_characters}): a unit longer than the budget is windowed, so no "
                "overflow can be that large and the allowance would never bind"
            )
        if overlap >= max_characters:
            raise ValueError(
                f"overlap ({overlap}) must be smaller than max_characters "
                f"({max_characters}); otherwise the fallback window never advances"
            )
        _check_couple_settings(
            preserve_couples=preserve_couples,
            couple_ceiling=couple_ceiling,
            max_characters=max_characters,
        )

        self.max_characters = max_characters
        self.preserve_couples = preserve_couples
        self.couple_ceiling = couple_ceiling
        self.overlap = overlap
        self.overflow_allowance = overflow_allowance
        self.size_unit = size_unit
        self.strategy_name = (
            "unit_overflow"
            if overflow_allowance
            else ("unit_couples" if preserve_couples else "unit_atomic")
        )

    def _provenance(self) -> ComponentProvenance:
        params = {
            "max_characters": self.max_characters,
            "preserve_couples": self.preserve_couples,
            "couple_ceiling": self.couple_ceiling,
            "overlap": self.overlap,
            "overflow_allowance": self.overflow_allowance,
            "size_unit": self.size_unit,
            "strategy": self.strategy_name,
        }
        return describe_component(self, params)

    @staticmethod
    def _segments(
        units: Sequence[ExtractedUnit], region_start: int, region_end: int
    ) -> tuple[_Segment, ...]:
        """The region split at every unit boundary that falls strictly inside it.

        Cutting on a boundary severs nothing, which is the whole strategy. Units
        are clipped to the region and to each other so the result is disjoint,
        ordered and covering: `LatexExtractor` emits a PROSE unit for every
        stretch between environments, so the units normally tile, but nested or
        overlapping spans must not produce a segment list that double-counts
        text or leaves a hole.
        """
        cuts = {region_start, region_end}
        for unit in units:
            for position in (unit.char_start, unit.char_end):
                if region_start < position < region_end:
                    cuts.add(position)
        ordered = sorted(cuts)
        return tuple(_Segment(start, end) for start, end in itertools.pairwise(ordered))

    def _protected(
        self,
        units: Sequence[ExtractedUnit],
        windows: Sequence[tuple[int, int]],
    ) -> tuple[tuple[int, int], ...]:
        """Spans no cut may fall strictly inside, when the arm preserves couples.

        **A couple counts only if it lies wholly inside one indexable region.**
        Every one of the exercise book's 141 couples ends in a `worked_solution`,
        which D45 excludes before chunking, so the region boundary falls *inside*
        the couple. Protecting the surviving head would keep it away from a
        consequent that is not in the index at all --- preserving nothing while
        widening this arm's chunks, which would show up as a chunking effect and
        be one of D45's. The rule fires on the theory book, whose 30 couples are
        theorem->proof and definition->example and survive intact.

        Couples wider than ``couple_ceiling`` are dropped rather than honoured:
        the ceiling is the point at which preserving one costs more than severing
        it. Every other couple is kept **as its own span**, and the two things
        this deliberately does not do were both defects:

        - *it does not merge them.* Merging coalesces touching spans, and
          consecutive couples touch --- exercise, solution, exercise, solution
          runs for pages. A chain of six would become one protected span, and the
          position between two couples, which is the best cut available, would be
          marked as splitting one. The chunker would then cut inside a couple
          instead of between two.
        - *it does not apply the ceiling to a union.* An earlier version did, so
          three couples that each fit lost **all** protection because their union
          did not, and arm B's only rule switched itself off exactly where
          couples chain. Nothing was bought by it: `_spans` bounds every emitted
          chunk by ``couple_ceiling`` on its own, so the ceiling is enforced
          once, where the chunk is actually made.

        Overlapping spans are left overlapping. `_splits_a_couple` asks whether a
        position falls strictly inside *any* of them, so a duplicate costs a
        comparison and changes no answer.

        Both defects were **latent** when found: at ceiling 2,000 no chain on
        either book exceeded it, and re-chunking both books before and after moved
        no boundary. They are worth fixing because what keeps the exercise book
        from triggering them is D45 removing its couples, not anything about this
        rule.
        """
        if not self.preserve_couples or self.couple_ceiling is None:
            return ()
        ceiling = self.couple_ceiling
        return tuple(
            (couple.char_start, couple.char_end)
            for couple in couple_spans(units)
            if couple.n_characters <= ceiling
            and any(start <= couple.char_start and couple.char_end <= end for start, end in windows)
        )

    @staticmethod
    def _splits_a_couple(position: int, protected: Sequence[tuple[int, int]]) -> bool:
        return any(start < position < end for start, end in protected)

    def _spans(
        self,
        segments: Sequence[_Segment],
        protected: Sequence[tuple[int, int]],
    ) -> Iterator[tuple[int, int]]:
        """Pack segments into chunk spans, greedily and in document order."""
        index, count = 0, len(segments)
        while index < count:
            head = segments[index]
            if head.length > self.max_characters + self.overflow_allowance:
                # A single segment no cut may fall inside is longer than the
                # budget: prose, in practice. Window it as the baseline would.
                #
                # The allowance applies here too, and not only to packing. The
                # rule this arm adds is "do not sever a unit that nearly fits",
                # and a lone unit at 1.1x the budget is severed by exactly the
                # same policy that drops the next one --- so honouring the
                # allowance in one place and not the other would make the arm
                # two rules instead of one.
                yield from self._windows(head)
                index += 1
                continue

            start, end = head.start, head.end
            probe = index + 1
            while probe < count:
                candidate = segments[probe]
                if candidate.length > self.max_characters + self.overflow_allowance:
                    break  # it starts its own windowed run
                if candidate.end - start > self.max_characters + self.overflow_allowance:
                    over_ceiling = (
                        self.couple_ceiling is None or candidate.end - start > self.couple_ceiling
                    )
                    if over_ceiling or not self._splits_a_couple(end, protected):
                        break
                end = candidate.end
                probe += 1
            yield start, end
            index = probe

    def _windows(self, segment: _Segment) -> Iterator[tuple[int, int]]:
        stride = self.max_characters - self.overlap
        start = segment.start
        while start < segment.end:
            end = min(start + self.max_characters, segment.end)
            yield start, end
            if end >= segment.end:
                break
            start += stride

    def chunk(
        self,
        document: SourceDocument,
        text: str,
        units: Sequence[ExtractedUnit],
        *,
        regions: Sequence[tuple[int, int]] | None = None,
    ) -> ChunkingOutput:
        """Chunk ``text``, cutting on unit boundaries and only within ``regions``.

        ``regions`` carries D45 exactly as it does for the baseline: worked
        solutions are excluded *before* chunking, never dropped afterwards. The
        full stream and the full unit list are still passed and every offset is
        absolute --- `classify_units` indexes into the document, so a
        region-relative cursor would classify against the wrong coordinates
        without raising.

        ``ordinal`` runs once across the document, so ids stay unique and
        monotone in position, which is also the retriever's tie-break order.
        """
        provenance = self._provenance()
        id_prefix = (
            f"{document.document_id}:{self.strategy_name}_{self.max_characters}_{self.overlap}"
        )
        windows = tuple(regions) if regions is not None else ((0, len(text)),)
        protected = self._protected(units, windows)

        chunks: list[Chunk] = []
        ordinal = 0
        for region_start, region_end in windows:
            segments = self._segments(units, region_start, region_end)
            for start, end in self._spans(segments, protected):
                contained, severed = classify_units(units, start, end)
                touched = [u for u in units if u.char_start < end and u.char_end > start]
                chunks.append(
                    Chunk(
                        chunk_id=f"{id_prefix}:{ordinal:05d}",
                        document_id=document.document_id,
                        text=text[start:end],
                        ordinal=ordinal,
                        char_start=start,
                        char_end=end,
                        page_start=min(
                            (u.page_start for u in touched if u.page_start is not None),
                            default=None,
                        ),
                        page_end=max(
                            (u.page_end for u in touched if u.page_end is not None),
                            default=None,
                        ),
                        strategy=self.strategy_name,
                        contained_units=contained,
                        severed_units=severed,
                        provenance=provenance,
                    )
                )
                ordinal += 1

        return ChunkingOutput(chunks=tuple(chunks), provenance=provenance)
