"""Exclude-before-chunking, and the property whose absence hid a false figure.

The defect these were written for: D45 was implemented as *chunk, then drop any
chunk touching a worked solution*, which removed 64% to 91% of chunks depending
on the size. The exclusion therefore grew with the arm, and RQ1's first real run
returned a unit recall of 0.089 against a ceiling of 0.718 --- a number about the
filter, wearing the shape of a number about the retriever.

`test_every_judged_unit_is_reachable_at_every_arm` is the test that would have
caught it, and is the reason this file exists.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from linalg_rag.chunking import FixedSizeChunker, indexable_regions, merge_spans
from linalg_rag.types import (
    ComponentProvenance,
    ExtractedUnit,
    SourceDocument,
    StructuralRole,
)

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "data" / "raw" / "LibroEse2011_ISBNCorretto_VF.tex"
JUDGEMENTS = ROOT / "eval_sets" / "gal" / "relevance.yaml"

PROVENANCE = ComponentProvenance(component="extractor", implementation="t", config_hash="h")


def unit(unit_id: str, start: int, end: int, role: StructuralRole) -> ExtractedUnit:
    return ExtractedUnit(
        unit_id=unit_id,
        document_id="d",
        text="x" * (end - start),
        char_start=start,
        char_end=end,
        role=role,
        role_confidence=1.0,
        inference_method="test",
        provenance=PROVENANCE,
    )


def solution(unit_id: str, start: int, end: int) -> ExtractedUnit:
    return unit(unit_id, start, end, StructuralRole.WORKED_SOLUTION)


def theorem(unit_id: str, start: int, end: int) -> ExtractedUnit:
    return unit(unit_id, start, end, StructuralRole.THEOREM)


class TestMergeSpans:
    def test_overlapping_spans_become_one(self) -> None:
        assert merge_spans([(0, 10), (5, 20)]) == ((0, 20),)

    def test_touching_spans_become_one(self) -> None:
        """`[0,10)` and `[10,20)` leave no character between them, so reporting
        two regions would invite a boundary at a position the text lacks."""
        assert merge_spans([(0, 10), (10, 20)]) == ((0, 20),)

    def test_disjoint_spans_stay_apart_and_are_sorted(self) -> None:
        assert merge_spans([(30, 40), (0, 10)]) == ((0, 10), (30, 40))

    def test_empty_spans_are_dropped(self) -> None:
        assert merge_spans([(5, 5), (0, 10)]) == ((0, 10),)

    def test_a_span_wholly_inside_another_disappears_into_it(self) -> None:
        assert merge_spans([(0, 100), (20, 30)]) == ((0, 100),)


class TestIndexableRegions:
    def test_one_excluded_span_in_the_middle_splits_the_stream(self) -> None:
        regions = indexable_regions([solution("s", 40, 60)], 100)
        assert regions == ((0, 40), (60, 100))

    def test_an_excluded_span_at_the_start(self) -> None:
        assert indexable_regions([solution("s", 0, 30)], 100) == ((30, 100),)

    def test_an_excluded_span_at_the_end(self) -> None:
        assert indexable_regions([solution("s", 70, 100)], 100) == ((0, 70),)

    def test_adjacent_excluded_spans_leave_no_sliver_between_them(self) -> None:
        regions = indexable_regions([solution("a", 10, 20), solution("b", 20, 30)], 50)
        assert regions == ((0, 10), (30, 50))

    def test_overlapping_excluded_spans_are_merged_first(self) -> None:
        """Units overlap in the real source --- prose fills the gaps between
        environments --- so subtracting them one at a time would produce
        overlapping or negative-length regions."""
        regions = indexable_regions([solution("a", 10, 40), solution("b", 30, 60)], 100)
        assert regions == ((0, 10), (60, 100))

    def test_no_excluded_unit_leaves_the_whole_stream(self) -> None:
        assert indexable_regions([theorem("t", 10, 20)], 100) == ((0, 100),)

    def test_a_wholly_excluded_stream_leaves_nothing(self) -> None:
        assert indexable_regions([solution("s", 0, 100)], 100) == ()

    def test_no_units_at_all_leaves_the_whole_stream(self) -> None:
        assert indexable_regions([], 100) == ((0, 100),)

    def test_the_tail_past_the_last_unit_is_kept(self) -> None:
        """`length` is required rather than derived from the units precisely so
        the tail cannot be lost: a region list ending at the last unit would
        silently drop whatever follows it."""
        assert indexable_regions([solution("s", 10, 20)], 100) == ((0, 10), (20, 100))

    def test_an_excluded_span_running_past_the_stream_is_clamped(self) -> None:
        assert indexable_regions([solution("s", 90, 500)], 100) == ((0, 90),)


class TestChunkingWithinRegions:
    def document(self) -> SourceDocument:
        return SourceDocument(document_id="d", relative_path="x.tex", sha256="0" * 64)

    def test_no_chunk_falls_inside_an_excluded_span(self) -> None:
        text = "".join(str(i % 10) for i in range(200))
        units = [solution("s", 80, 120)]
        regions = indexable_regions(units, len(text))
        chunks = (
            FixedSizeChunker(chunk_size=30)
            .chunk(self.document(), text, units, regions=regions)
            .chunks
        )
        for chunk in chunks:
            assert chunk.char_end <= 80 or chunk.char_start >= 120, chunk.chunk_id

    def test_offsets_stay_absolute(self) -> None:
        """The one assertion that catches the whole class of offset bug.

        Slicing the *document* text at a chunk's own offsets must reproduce the
        chunk. An implementation that sliced the text per region and chunked the
        slice would emit region-relative offsets, and nothing would raise ---
        `classify_units` would quietly classify against the wrong coordinates.
        """
        text = "".join(str(i % 10) for i in range(300))
        units = [solution("s", 100, 150)]
        regions = indexable_regions(units, len(text))
        chunks = (
            FixedSizeChunker(chunk_size=40)
            .chunk(self.document(), text, units, regions=regions)
            .chunks
        )
        assert chunks
        for chunk in chunks:
            assert text[chunk.char_start : chunk.char_end] == chunk.text, chunk.chunk_id

    def test_ordinals_run_once_across_the_document_not_per_region(self) -> None:
        """Per-region ordinals would collide in the id and would reorder the
        retriever's `(-score, chunk_id)` tie-break for no gain."""
        text = "x" * 300
        units = [solution("s", 100, 150)]
        regions = indexable_regions(units, len(text))
        chunks = (
            FixedSizeChunker(chunk_size=40)
            .chunk(self.document(), text, units, regions=regions)
            .chunks
        )
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))
        assert len({c.chunk_id for c in chunks}) == len(chunks)

    def test_regions_none_is_exactly_the_old_behaviour(self) -> None:
        text = "x" * 100
        units = [theorem("t", 0, 50)]
        chunker = FixedSizeChunker(chunk_size=30, overlap=5)
        without = chunker.chunk(self.document(), text, units).chunks
        whole = chunker.chunk(self.document(), text, units, regions=[(0, len(text))]).chunks
        assert [(c.char_start, c.char_end) for c in without] == [
            (c.char_start, c.char_end) for c in whole
        ]

    def test_an_empty_region_list_yields_no_chunks(self) -> None:
        """A document that is entirely worked solutions indexes nothing, and
        that is the honest outcome rather than an error."""
        text = "x" * 100
        chunks = (
            FixedSizeChunker(chunk_size=30)
            .chunk(self.document(), text, [solution("s", 0, 100)], regions=[])
            .chunks
        )
        assert chunks == ()

    def test_a_region_shorter_than_the_chunk_yields_one_short_chunk(self) -> None:
        """166 of the book's 372 regions are shorter than 256 characters. They
        are kept: a minimum length would be a threshold that moves which chunks
        exist, which D52 refused for the index."""
        text = "x" * 100
        units = [solution("a", 10, 20), solution("b", 25, 90)]
        regions = indexable_regions(units, len(text))
        chunks = (
            FixedSizeChunker(chunk_size=50)
            .chunk(self.document(), text, units, regions=regions)
            .chunks
        )
        assert [(c.char_start, c.char_end) for c in chunks] == [(0, 10), (20, 25), (90, 100)]


@pytest.mark.skipif(
    not BOOK.is_file() or not JUDGEMENTS.is_file(),
    reason="the exercise book is not in this checkout",
)
class TestTheDefectItself:
    """The property whose absence let a false figure be produced and believed."""

    def corpus(self) -> tuple[SourceDocument, str, list[ExtractedUnit]]:
        from linalg_rag.ingestion.latex import EXERCISE_BOOK_ROLE_MAP, LatexExtractor

        document = SourceDocument(
            document_id="gal_libro_esercizi_2011",
            relative_path="raw/LibroEse2011_ISBNCorretto_VF.tex",
            sha256=hashlib.sha256(BOOK.read_bytes()).hexdigest(),
        )
        extracted = LatexExtractor(encoding="iso-8859-1", role_map=EXERCISE_BOOK_ROLE_MAP).extract(
            document, BOOK
        )
        return document, extracted.text, list(extracted.units)

    @pytest.mark.parametrize("chunk_size", [256, 512, 1024])
    def test_every_judged_unit_is_reachable_at_every_arm(self, chunk_size: int) -> None:
        """Reachability must not move with the arm, or RQ1 measures its filter.

        Under chunk-then-drop this read 100.0% / 90.4% / 63.5% at these three
        sizes and 38.3% at 2,048, so the ceiling on recall fell as the window
        widened and any comparison across arms was confounded.
        """
        from linalg_rag.evaluation.relevance import load_relevance
        from linalg_rag.retrieval.index_policy import indexable_chunks

        document, text, units = self.corpus()
        regions = indexable_regions(units, len(text))
        chunks = (
            FixedSizeChunker(chunk_size=chunk_size, overlap=chunk_size // 5)
            .chunk(document, text, units, regions=regions)
            .chunks
        )
        kept, report = indexable_chunks(chunks)

        assert report.n_excluded == 0, (
            f"{report.n_excluded} chunks still carry an excluded role at "
            f"chunk_size={chunk_size}: the exclusion did not happen before chunking"
        )

        judgements = load_relevance(JUDGEMENTS)
        judged = {u for item in judgements.judged_items() for u in judgements.units_for(item)}
        reachable = {
            unit_id
            for chunk in kept
            for unit_id in (
                {c.unit_id for c in chunk.contained_units}
                | {s.unit_id for s in chunk.severed_units}
            )
        }
        missing = judged - reachable
        assert not missing, (
            f"{len(missing)} of {len(judged)} judged units are unreachable at "
            f"chunk_size={chunk_size}; recall is capped below 1 before any retrieval runs"
        )
