"""A no-op extractor, so the pipeline is runnable end-to-end on fixtures.

Why it exists: every downstream stage (chunking, retrieval, evaluation) needs an
``ExtractionOutput`` to consume, and a plain text fixture is the cheapest way to
exercise them --- no encoding to declare, no markup to parse, no backend to
install. This extractor assigns **no** structural roles, which keeps it honest:
it does not pretend to recover structure it has not inferred.

It is not a baseline for any research question. No number produced through it
should appear anywhere.
"""

from __future__ import annotations

import re
from pathlib import Path

from linalg_rag.config import describe_component
from linalg_rag.ingestion.reading import read_source_text
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import ExtractionOutput
from linalg_rag.types import (
    ComponentProvenance,
    ExtractedUnit,
    ExtractionReport,
    SourceDocument,
    StructuralRole,
)

__all__ = ["PassthroughExtractor"]

# Blocks are separated by a blank line. This is a *text-file* convention, not a
# claim about PDF layout: real extraction has to deal with columns, running
# heads and display equations, none of which this stub addresses.
_BLOCK_SEPARATOR = re.compile(r"\n\s*\n")


@register_component("extractor", "passthrough")
class PassthroughExtractor:
    """Reads a plain text file and emits one ``UNKNOWN`` unit per block.

    Implements :class:`linalg_rag.protocols.Extractor`.

    DESIGN: every unit is emitted with ``role=UNKNOWN`` and
    ``role_confidence=0.0``. The alternative --- guessing roles from surface cues
    such as a leading "Theorem" --- would be a structure-inference heuristic
    smuggled into a stub, and its accuracy would silently become part of every
    RQ1 measurement taken through it. Confidence 0.0 reads as "no role evidence
    was gathered", which is exactly true here.
    """

    component_name = "extractor"

    def __init__(self, *, encoding: str = "utf-8") -> None:
        self.encoding = encoding

    def _provenance(self) -> ComponentProvenance:
        params = {"encoding": self.encoding}
        return describe_component(self, params)

    def extract(self, document: SourceDocument, source_path: Path) -> ExtractionOutput:
        path = Path(source_path)
        if path.suffix.lower() == ".pdf":
            raise NotImplementedError(
                "PassthroughExtractor reads plain text only. Use PdfExtractor "
                "(`kind: pdf`, needs the `pdf` extra), which reads a PDF as one unit "
                "per page and infers no structure --- a capability rather than an "
                "experimental arm, see D29."
            )

        text = read_source_text(path, self.encoding)
        provenance = self._provenance()

        units: list[ExtractedUnit] = []
        cursor = 0
        for index, block in enumerate(_BLOCK_SEPARATOR.split(text)):
            if not block.strip():
                cursor += len(block)
                continue
            start = text.find(block, cursor)
            if start < 0:  # pragma: no cover - defensive; split preserves content
                start = cursor
            end = start + len(block)
            cursor = end
            units.append(
                ExtractedUnit(
                    unit_id=f"{document.document_id}:u{index:05d}",
                    document_id=document.document_id,
                    text=block,
                    char_start=start,
                    char_end=end,
                    # Page attribution is not recoverable from a text file, and
                    # is therefore left unset rather than defaulted to 1.
                    role=StructuralRole.UNKNOWN,
                    role_confidence=0.0,
                    inference_method="passthrough:none",
                    flags=("no-structure-inference", "no-page-attribution"),
                    provenance=provenance,
                )
            )

        report = ExtractionReport(
            document_id=document.document_id,
            units_extracted=len(units),
            characters_extracted=len(text),
            units_by_role={StructuralRole.UNKNOWN: len(units)} if units else {},
            unknown_role_fraction=1.0 if units else None,
            warnings=(
                "passthrough extractor: no structure inference, no page attribution; "
                "not usable for any reported measurement",
            ),
            provenance=provenance,
        )

        return ExtractionOutput(
            document_id=document.document_id,
            text=text,
            units=tuple(units),
            report=report,
            provenance=provenance,
        )
