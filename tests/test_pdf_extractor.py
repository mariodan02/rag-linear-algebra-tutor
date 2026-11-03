"""The PDF extractor, on a PDF built byte by byte in this file.

No corpus, and no binary fixture either: the PDFs below are assembled here so
that what is being extracted is visible in the test rather than opaque in a
committed file. That matters more than usual for an extractor --- a fixture whose
content nobody can read makes an extraction test unfalsifiable.

The capability is deliberately narrow (D29). It recovers *no* structure, and
several tests below pin that: a PDF-only source genuinely does not hand you
theorem boundaries, and an extractor that guessed them would put its guessing
rate inside every measurement taken through it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from linalg_rag.types import SourceDocument, StructuralRole

pdfplumber = pytest.importorskip("pdfplumber", reason="the `pdf` extra is optional (D29)")

from linalg_rag.ingestion.pdf import PdfExtractor  # noqa: E402


def build_pdf(pages: list[str]) -> bytes:
    """A minimal, valid, single-font PDF containing ``pages``.

    Offsets in the cross-reference table are computed rather than guessed, so
    the file is well-formed and the test is exercising extraction instead of
    pdfminer's damaged-file recovery.
    """
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(pages))]

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = b" ".join(f"{pid} 0 R".encode() for pid in page_ids)
    objects.append(
        b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(pages)).encode() + b" >>"
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for index, text in enumerate(pages):
        content = (
            b"BT /F1 12 Tf 20 150 Td ("
            + text.replace("(", "").replace(")", "").encode()
            + b") Tj ET"
        )
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents "
            + str(page_ids[index] + 1).encode()
            + b" 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return bytes(out)


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.pdf"
    path.write_bytes(build_pdf(["SYNTHETIC PAGE ONE", "SYNTHETIC PAGE TWO"]))
    return path


def document() -> SourceDocument:
    return SourceDocument(
        document_id="synthetic-pdf",
        relative_path="raw/synthetic.pdf",
        sha256="0" * 64,
        page_count=2,
        title="Synthetic Fixture PDF (not a real source)",
    )


class TestExtraction:
    def test_it_reads_the_text(self, two_page_pdf: Path) -> None:
        output = PdfExtractor().extract(document(), two_page_pdf)
        assert "SYNTHETIC PAGE ONE" in output.text
        assert "SYNTHETIC PAGE TWO" in output.text

    def test_one_unit_per_page(self, two_page_pdf: Path) -> None:
        output = PdfExtractor().extract(document(), two_page_pdf)
        assert len(output.units) == 2

    def test_pages_are_read_not_guessed(self, two_page_pdf: Path) -> None:
        """The one thing a PDF does hand you. `LatexExtractor` leaves these unset
        because a LaTeX source has no pages until it is compiled; here they are a
        fact about the file."""
        output = PdfExtractor().extract(document(), two_page_pdf)
        assert [(u.page_start, u.page_end) for u in output.units] == [(1, 1), (2, 2)]

    def test_offsets_index_into_the_emitted_stream(self, two_page_pdf: Path) -> None:
        """Every chunker shares this coordinate system, so an offset that does
        not slice back to its own unit corrupts boundary accounting for all of
        them."""
        output = PdfExtractor().extract(document(), two_page_pdf)
        for unit in output.units:
            assert output.text[unit.char_start : unit.char_end] == unit.text


class TestItRecoversNoStructure:
    """D29: a capability, not an arm. Guessing roles from layout is the §3.3
    comparison, and it is not being run."""

    def test_every_unit_is_unknown_with_zero_confidence(self, two_page_pdf: Path) -> None:
        output = PdfExtractor().extract(document(), two_page_pdf)
        assert all(u.role is StructuralRole.UNKNOWN for u in output.units)
        assert all(u.role_confidence == 0.0 for u in output.units)

    def test_the_report_says_so_rather_than_leaving_it_to_be_noticed(
        self, two_page_pdf: Path
    ) -> None:
        output = PdfExtractor().extract(document(), two_page_pdf)
        assert output.report.unknown_role_fraction == 1.0
        assert any("no structure inference" in w for w in output.report.warnings)


class TestBlankPages:
    def test_a_blank_page_yields_no_unit_but_keeps_the_offsets_aligned(
        self, tmp_path: Path
    ) -> None:
        """Dropping the page from the stream instead would shift every later
        offset, and nothing downstream would report an error --- the chunks
        would simply be wrong."""
        path = tmp_path / "blank.pdf"
        path.write_bytes(build_pdf(["FIRST", " ", "THIRD"]))
        output = PdfExtractor().extract(document(), path)
        assert [u.page_start for u in output.units] == [1, 3]
        for unit in output.units:
            assert output.text[unit.char_start : unit.char_end] == unit.text


class TestRefusals:
    def test_a_non_pdf_is_refused(self, tmp_path: Path) -> None:
        target = tmp_path / "notes.txt"
        target.write_text("synthetic", encoding="utf-8")
        with pytest.raises(ValueError, match="is not one"):
            PdfExtractor().extract(document(), target)


class TestProvenance:
    def test_the_tolerances_travel_with_the_result(self, two_page_pdf: Path) -> None:
        """They change what text comes out, so a run that used them records them
        --- the same rule D16 applies to the verifier's budgets."""
        output = PdfExtractor(x_tolerance=1.5).extract(document(), two_page_pdf)
        assert output.provenance.parameters["x_tolerance"] == 1.5
        assert output.provenance.version == pdfplumber.__version__

    def test_it_is_registered_under_the_extractor_stage(self) -> None:
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import registry_for

        built = registry_for("extractor").build(ComponentConfig(kind="pdf", params={}))
        assert isinstance(built, PdfExtractor)
