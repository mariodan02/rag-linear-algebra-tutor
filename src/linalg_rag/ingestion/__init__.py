"""Corpus ingestion: a source document to a character stream with units over it.

Three extractors, and which one a document gets decides how much structure
survives:

* :class:`~linalg_rag.ingestion.latex.LatexExtractor` --- for the GAL sources,
  which are *authored* LaTeX. Structure is read from the markup rather than
  inferred from layout, so §3.3's extraction-fidelity confound does not apply
  to documents ingested this way.
* :class:`~linalg_rag.ingestion.pdf.PdfExtractor` --- for a source that only
  exists as a rendered PDF. One unit per page, **no** structure inference. A
  capability rather than an experimental arm (D29): the corpus does not need it,
  no research question compares it against anything, and that is exactly what
  keeps extraction fidelity out of this thesis's variables. Needs the optional
  ``pdf`` extra.
* :class:`~linalg_rag.ingestion.passthrough.PassthroughExtractor` --- a plain
  text stub that infers nothing, so the pipeline is runnable on fixtures.

Extraction fidelity remains a real confound for any source that arrives only as
rendered PDF --- which is why the PDF extractor recovers no structure instead of
guessing at it, and says so in its own report. If a PDF arm is ever introduced
as a comparison, the confound returns with it and D29 has to be reopened.

``PdfExtractor`` is imported here so that ``kind: pdf`` resolves in a config;
its backend is imported lazily, so this module still imports without the extra.
"""

from __future__ import annotations

from linalg_rag.ingestion.latex import LatexExtractor
from linalg_rag.ingestion.passthrough import PassthroughExtractor
from linalg_rag.ingestion.pdf import PdfExtractor

__all__ = ["LatexExtractor", "PassthroughExtractor", "PdfExtractor"]
