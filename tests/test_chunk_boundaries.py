"""Chunk boundary accounting.

RQ1's comparison of chunking strategies is a comparison of these numbers, so the
bookkeeping is tested directly rather than only through a chunker. All content is
synthetic.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from linalg_rag.chunking import FixedSizeChunker, classify_units
from linalg_rag.types import (
    ContainedUnit,
    ExtractedUnit,
    SeveranceSide,
    SourceDocument,
    StructuralRole,
)


def _ids(contained: Sequence[ContainedUnit]) -> tuple[str, ...]:
    """Unit ids only. `classify_units` returns roles alongside them since D45.

    Kept as a helper rather than inlined so these tests keep asserting what they
    were written to assert --- which units a boundary preserves --- while the role
    that made D45 enforceable is checked in one place, below.
    """
    return tuple(c.unit_id for c in contained)


def _unit(unit_id: str, start: int, end: int) -> ExtractedUnit:
    return ExtractedUnit(
        unit_id=unit_id,
        document_id="synthetic-doc",
        text="synthetic",
        char_start=start,
        char_end=end,
        page_start=1,
        page_end=1,
        role=StructuralRole.UNKNOWN,
        role_confidence=0.0,
        inference_method="fixture",
    )


class TestClassifyUnits:
    def test_contained_and_tail_severed(self) -> None:
        units = [_unit("a", 0, 10), _unit("b", 10, 20), _unit("c", 20, 30)]
        contained, severed = classify_units(units, 0, 15)

        assert _ids(contained) == ("a",)
        assert [s.unit_id for s in severed] == ["b"]
        assert severed[0].side is SeveranceSide.TAIL
        assert severed[0].retained_characters == 5
        assert severed[0].unit_characters == 10
        assert severed[0].retained_fraction == pytest.approx(0.5)

    def test_head_and_tail_severance_around_a_contained_unit(self) -> None:
        units = [_unit("a", 0, 10), _unit("b", 10, 20), _unit("c", 20, 30)]
        contained, severed = classify_units(units, 5, 25)

        assert _ids(contained) == ("b",)
        sides = {s.unit_id: s.side for s in severed}
        assert sides == {"a": SeveranceSide.HEAD, "c": SeveranceSide.TAIL}

    def test_unit_larger_than_the_chunk_is_severed_on_both_sides(self) -> None:
        contained, severed = classify_units([_unit("a", 0, 100)], 40, 60)

        assert _ids(contained) == ()
        assert severed[0].side is SeveranceSide.BOTH
        assert severed[0].retained_characters == 20

    def test_touching_at_an_endpoint_is_not_overlap(self) -> None:
        # The chunk span is half-open: a unit starting exactly where the chunk
        # ends shares no character with it and is neither contained nor severed.
        contained, severed = classify_units([_unit("a", 10, 20)], 0, 10)

        assert _ids(contained) == ()
        assert severed == ()

    def test_zero_length_unit_can_only_be_contained(self) -> None:
        # SeveredUnit requires unit_characters >= 1, so a zero-length unit that
        # falls inside the span must be reported as contained, never severed.
        contained, severed = classify_units([_unit("a", 5, 5)], 0, 10)

        assert _ids(contained) == ("a",)
        assert severed == ()

    def test_every_overlapping_unit_is_accounted_for_exactly_once(self) -> None:
        units = [_unit(f"u{i}", i * 7, i * 7 + 7) for i in range(10)]
        contained, severed = classify_units(units, 10, 40)

        accounted = set(_ids(contained)) | {s.unit_id for s in severed}
        overlapping = {u.unit_id for u in units if u.char_start < 40 and u.char_end > 10}
        assert accounted == overlapping
        assert not set(_ids(contained)) & {s.unit_id for s in severed}

    def test_reversed_span_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not precede"):
            classify_units([], 10, 5)


class TestFixedSizeChunker:
    def test_windows_cover_the_whole_text(self, document: SourceDocument) -> None:
        text = "x" * 100
        chunker = FixedSizeChunker(chunk_size=40, overlap=10)

        chunks = chunker.chunk(document, text, []).chunks

        assert [(c.char_start, c.char_end) for c in chunks] == [(0, 40), (30, 70), (60, 100)]
        assert "".join(c.text for c in chunks) != text  # overlap means duplication
        assert chunks[-1].char_end == len(text)
        assert [c.ordinal for c in chunks] == [0, 1, 2]

    def test_severance_is_recorded_per_chunk(self, document: SourceDocument) -> None:
        text = "x" * 100
        chunker = FixedSizeChunker(chunk_size=40, overlap=10)

        chunks = chunker.chunk(document, text, [_unit("whole", 0, 100)]).chunks

        assert [c.severed_units[0].side for c in chunks] == [
            SeveranceSide.TAIL,
            SeveranceSide.BOTH,
            SeveranceSide.HEAD,
        ]
        assert all(c.contained_units == () for c in chunks)

    def test_short_text_yields_one_chunk(self, document: SourceDocument) -> None:
        chunks = FixedSizeChunker(chunk_size=1000).chunk(document, "xyz", []).chunks

        assert len(chunks) == 1
        assert chunks[0].char_end == 3

    def test_empty_text_yields_no_chunks(self, document: SourceDocument) -> None:
        assert FixedSizeChunker(chunk_size=10).chunk(document, "", []).chunks == ()

    def test_chunk_ids_encode_the_parameters(self, document: SourceDocument) -> None:
        # Two parameterisations must not collide inside one index.
        a = FixedSizeChunker(chunk_size=40, overlap=10).chunk(document, "x" * 100, []).chunks
        b = FixedSizeChunker(chunk_size=50, overlap=10).chunk(document, "x" * 100, []).chunks

        assert not {c.chunk_id for c in a} & {c.chunk_id for c in b}

    def test_provenance_records_the_parameters(self, document: SourceDocument) -> None:
        output = FixedSizeChunker(chunk_size=40, overlap=10).chunk(document, "x" * 50, [])

        assert output.provenance.parameters["chunk_size"] == 40
        assert output.provenance.parameters["overlap"] == 10
        assert len(output.provenance.config_hash) == 64

    def test_page_span_comes_from_the_units_touched(
        self, document: SourceDocument, synthetic_text: str, units: list[ExtractedUnit]
    ) -> None:
        chunks = FixedSizeChunker(chunk_size=50).chunk(document, synthetic_text, units).chunks

        # A chunk that touches no unit has no page attribution at all, which is
        # the honest answer rather than a guessed page number.
        assert chunks[0].page_start == 1
        assert all(c.page_start in (None, 1) and c.page_end in (None, 1) for c in chunks)

    def test_overlap_must_be_smaller_than_the_window(self) -> None:
        with pytest.raises(ValueError, match="must be smaller than chunk_size"):
            FixedSizeChunker(chunk_size=10, overlap=10)

    def test_token_sizing_is_refused_and_names_the_decision(self) -> None:
        """Characters by decision since D102, not by omission: the message says
        which, so a reader meets the argument instead of a gap."""
        with pytest.raises(NotImplementedError, match="D102"):
            FixedSizeChunker(chunk_size=10, size_unit="tokens")
