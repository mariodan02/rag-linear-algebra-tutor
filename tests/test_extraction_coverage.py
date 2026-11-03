"""What the extractor actually covers, and why the gaps must stay whitespace.

`LatexExtractor` said its units give "full coverage" of the character stream.
They do not: measured on the corpus, the exercise book leaves 509 gaps and the
theory book 134, every one of them exactly the two characters of a blank line
between adjacent environments. The blank line becomes a whitespace-only PROSE
unit and is dropped.

The claim was benign and the invariant it should have made is not. **Chunkers
window over the character stream, not over the unit list**, so text in a gap is
indexed like any other text. Content there would be retrievable while belonging
to no unit --- invisible to `contained_units`, to `severed_units`, and therefore
to the relevance judgements, which are keyed on `unit_id`. Unit recall would be
capped and nothing would report a loss: the chunk comes back, it just can never
be counted as relevant.

So the property pinned here is not "no gaps" but "no gap holds content".
"""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import pytest

from linalg_rag.ingestion.latex import NAMED_ROLE_MAPS, LatexExtractor
from linalg_rag.types import ExtractedUnit, SourceDocument

ROOT = Path(__file__).resolve().parent.parent
BOOKS = [
    ("gal_libro_esercizi_2011", "LibroEse2011_ISBNCorretto_VF.tex", "exercise_book"),
    ("gal_teoria_2002", "algebra-lineare-2ndEditionVF.tex", "default"),
]


def gaps(units: list[ExtractedUnit], length: int) -> list[tuple[int, int]]:
    """The spans of ``[0, length)`` no unit covers."""
    found: list[tuple[int, int]] = []
    cursor = 0
    for unit in sorted(units, key=lambda u: (u.char_start, u.char_end)):
        if unit.char_start > cursor:
            found.append((cursor, unit.char_start))
        cursor = max(cursor, unit.char_end)
    if cursor < length:
        found.append((cursor, length))
    return found


def extract(filename: str, role_map: str) -> tuple[str, list[ExtractedUnit]]:
    source = ROOT / "data" / "raw" / filename
    document = SourceDocument(
        document_id="probe",
        relative_path=f"raw/{filename}",
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    output = LatexExtractor(encoding="iso-8859-1", role_map=NAMED_ROLE_MAPS[role_map]).extract(
        document, source
    )
    return output.text, list(output.units)


@pytest.mark.skipif(
    not (ROOT / "data" / "raw" / BOOKS[0][1]).is_file(),
    reason="the GAL books are not in this checkout",
)
class TestOnTheCorpus:
    @pytest.mark.parametrize("document_id,filename,role_map", BOOKS)
    def test_every_gap_is_whitespace(self, document_id: str, filename: str, role_map: str) -> None:
        """The property that matters. A gap holding content would be indexed
        and unattributable, capping unit recall with nothing to report it."""
        text, units = extract(filename, role_map)
        holding = [
            (start, end, text[start:end])
            for start, end in gaps(units, len(text))
            if text[start:end].strip()
        ]
        assert not holding, (
            f"{filename}: {len(holding)} gaps hold content, e.g. {holding[0][2]!r} at "
            f"{holding[0][0]}. That text is chunked and indexed but belongs to no unit, "
            "so it can never be counted as relevant."
        )

    @pytest.mark.parametrize("document_id,filename,role_map", BOOKS)
    def test_the_units_do_not_overlap_and_are_ordered(
        self, document_id: str, filename: str, role_map: str
    ) -> None:
        """Severance accounting assumes it, and nothing asserted it on the real
        sources --- only on fixtures."""
        _, units = extract(filename, role_map)
        ordered = sorted(units, key=lambda u: u.char_start)
        assert [u.unit_id for u in ordered] == [u.unit_id for u in units]
        for left, right in itertools.pairwise(ordered):
            assert right.char_start >= left.char_end, f"{left.unit_id} overlaps {right.unit_id}"

    @pytest.mark.parametrize("document_id,filename,role_map", BOOKS)
    def test_every_unit_text_matches_its_offsets(
        self, document_id: str, filename: str, role_map: str
    ) -> None:
        """The whole coordinate system rests on this, and the preamble shift has
        already produced one wrong analysis: `LatexExtractor` works on the
        document *body*, so an offset read against the raw file is wrong by the
        length of the preamble without anything raising."""
        text, units = extract(filename, role_map)
        for unit in units:
            assert text[unit.char_start : unit.char_end] == unit.text, unit.unit_id


class TestOnConstructedInput:
    """The same properties without the corpus, so a clean clone still checks them."""

    def document(self) -> SourceDocument:
        return SourceDocument(document_id="d", relative_path="x.tex", sha256="0" * 64)

    def extract(self, body: str, tmp_path: Path) -> tuple[str, list[ExtractedUnit]]:
        path = tmp_path / "source.tex"
        path.write_text("\\begin{document}\n" + body + "\n\\end{document}\n", encoding="utf-8")
        output = LatexExtractor(encoding="utf-8").extract(self.document(), path)
        return output.text, list(output.units)

    def test_a_blank_line_between_environments_is_the_gap(self, tmp_path: Path) -> None:
        """The exact shape found on the corpus, reproduced: two adjacent
        environments separated by a blank line leave a two-character hole."""
        text, units = self.extract(
            "\\begin{theorem}\nT\n\\end{theorem}\n\n\\begin{proof}\nP\n\\end{proof}",
            tmp_path,
        )
        holes = gaps(units, len(text))
        assert all(not text[a:b].strip() for a, b in holes), [text[a:b] for a, b in holes]

    def test_prose_between_environments_is_a_unit_and_not_a_gap(self, tmp_path: Path) -> None:
        """The other half: real connective text must be covered, or the claim
        that a prose chunk is distinguishable from an extraction hole fails."""
        text, units = self.extract(
            "\\begin{theorem}\nT\n\\end{theorem}\n\nOsserviamo che il rango non cambia.\n\n"
            "\\begin{proof}\nP\n\\end{proof}",
            tmp_path,
        )
        assert any("Osserviamo" in u.text for u in units), "connective prose became a gap"
        assert all(not text[a:b].strip() for a, b in gaps(units, len(text)))

    def test_the_check_would_have_caught_content_in_a_gap(self) -> None:
        """Falsification: the helper must report a gap that holds text, or the
        assertions above are decoration."""
        text = "AAAA CONTENUTO BBBB"
        units: list[ExtractedUnit] = []
        found = [(a, b) for a, b in gaps(units, len(text)) if text[a:b].strip()]
        assert found == [(0, len(text))]
