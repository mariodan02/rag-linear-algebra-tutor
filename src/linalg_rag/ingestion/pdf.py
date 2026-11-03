"""Reading a source that only exists as a rendered PDF.

**A capability, not an experimental arm** (D29). The two GAL textbooks are
authored LaTeX, so the corpus does not need this and no research question
compares it against anything. It exists so that a source arriving as a PDF ---
a set of lecture slides, a past exam, a book whose source is lost --- is not a
dead end.

That distinction is what keeps §3.3's confound out of this thesis. An extractor
*arm* would put extraction fidelity back among the experimental variables and
confound everything downstream of it; an extractor *capability* measures nothing
and confounds nothing. If a PDF arm is ever introduced the confound returns with
it, and D29 has to be reopened.

**What it does not do.** It recovers no structure. Every unit is ``UNKNOWN`` with
confidence 0.0, for the same reason `PassthroughExtractor` does: guessing that a
line beginning "Teorema" starts a theorem is a structure-inference heuristic, and
its accuracy would silently become part of every measurement taken through it.
Recovering structure from layout is what §3.3 would have had to compare, and
that comparison is not being run.

**Backend: pdfplumber**, and the reason is licensing rather than quality.
PyMuPDF extracts better and is faster; it is AGPL-3.0, and this repository is
MIT-licensed, so importing it would put the combined work under obligations
nobody chose. pdfplumber is MIT and pulls only pdfminer.six.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from linalg_rag.config import describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import ExtractionOutput
from linalg_rag.types import (
    ComponentProvenance,
    ExtractedUnit,
    ExtractionReport,
    SourceDocument,
    StructuralRole,
)

__all__ = ["PdfBackendMissingError", "PdfExtractor"]


class PdfBackendMissingError(RuntimeError):
    """``pdfplumber`` is not installed. Names the extra rather than the package,
    because the extra is what the manifest records."""


def _open_pdf(path: Path) -> Any:
    """Import the backend lazily, so the package imports without the extra.

    `pdf` is an optional extra on purpose: a machine that only aggregates
    results should not need a PDF stack. An import at module scope would make
    that machine fail on `import linalg_rag.ingestion`.
    """
    try:
        import pdfplumber
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the extra
        raise PdfBackendMissingError(
            "reading a PDF needs the `pdf` extra: pip install 'linalg-rag[pdf]'. "
            "It is optional because the GAL corpus is authored LaTeX and does not "
            "use it (D29)."
        ) from exc
    return pdfplumber.open(path)


@register_component("extractor", "pdf")
class PdfExtractor:
    """Reads a PDF into one ``UNKNOWN`` unit per page.

    Implements :class:`linalg_rag.protocols.Extractor`.

    **Per page, not per block.** A page is a fact about the file; a paragraph in
    a two-column layout with running heads is an inference, and this extractor
    makes none. The consequence is honest rather than convenient: units are
    coarse, and a chunker fed by this extractor has less structure to respect
    than one fed by `LatexExtractor`. That is a real property of PDF-only
    sources, which is exactly what §3.3 says about them.

    Unlike the other two extractors, page numbers **are** recoverable here and
    are recorded --- a PDF is already paginated, so ``page_start``/``page_end``
    are read rather than guessed.
    """

    component_name = "extractor"

    def __init__(self, *, x_tolerance: float = 3.0, y_tolerance: float = 3.0) -> None:
        # Both are pdfplumber's own word-grouping tolerances, surfaced rather
        # than hidden: they change what text comes out, so a run that used them
        # records them (D16 on parameters that live inside a reported number).
        self.x_tolerance = x_tolerance
        self.y_tolerance = y_tolerance

    def _provenance(self) -> ComponentProvenance:
        params: dict[str, Any] = {
            "x_tolerance": self.x_tolerance,
            "y_tolerance": self.y_tolerance,
        }
        version: str | None
        try:
            import pdfplumber

            version = pdfplumber.__version__
        except ModuleNotFoundError:  # pragma: no cover - defensive
            version = None
        return describe_component(self, params, version=version)

    def extract(self, document: SourceDocument, source_path: Path) -> ExtractionOutput:
        path = Path(source_path)
        if path.suffix.lower() != ".pdf":
            raise ValueError(
                f"PdfExtractor reads PDFs; {path.name} is not one. Plain text goes to "
                "PassthroughExtractor and LaTeX source to LatexExtractor."
            )

        provenance = self._provenance()
        units: list[ExtractedUnit] = []
        pieces: list[str] = []
        cursor = 0

        with _open_pdf(path) as document_handle:
            for index, page in enumerate(document_handle.pages):
                text = (
                    page.extract_text(x_tolerance=self.x_tolerance, y_tolerance=self.y_tolerance)
                    or ""
                )
                # A blank page is kept in the character stream and produces no
                # unit: dropping it would shift every later offset, and offsets
                # are the coordinate system every chunker shares.
                block = text + "\n"
                start, end = cursor, cursor + len(text)
                pieces.append(block)
                cursor += len(block)
                if not text.strip():
                    continue
                units.append(
                    ExtractedUnit(
                        unit_id=f"{document.document_id}:p{index + 1:05d}",
                        document_id=document.document_id,
                        text=text,
                        char_start=start,
                        char_end=end,
                        page_start=index + 1,
                        page_end=index + 1,
                        role=StructuralRole.UNKNOWN,
                        role_confidence=0.0,
                        inference_method="pdfplumber:page",
                        flags=("no-structure-inference", "page-granularity"),
                        provenance=provenance,
                    )
                )

        stream = "".join(pieces)
        report = ExtractionReport(
            document_id=document.document_id,
            units_extracted=len(units),
            characters_extracted=len(stream),
            units_by_role={StructuralRole.UNKNOWN: len(units)} if units else {},
            unknown_role_fraction=1.0 if units else None,
            warnings=(
                "pdf extractor: one unit per page, no structure inference. Recovering "
                "structure from layout is the §3.3 comparison, which this thesis does "
                "not run (D29); a chunker fed from here has no didactic units to "
                "respect and its boundary accounting says so.",
            ),
            provenance=provenance,
        )

        return ExtractionOutput(
            document_id=document.document_id,
            text=stream,
            units=tuple(units),
            report=report,
            provenance=provenance,
        )
