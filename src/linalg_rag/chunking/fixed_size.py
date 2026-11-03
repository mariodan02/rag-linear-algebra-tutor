"""Fixed-size chunking: the RQ1 baseline.

RQ1 asks whether structure-aware strategies outperform fixed-size chunking on a
mathematical course corpus. That comparison needs a baseline that is simple,
fully specified and free of hidden heuristics --- this one. It is deliberately
structure-blind: it cuts on character offsets and then *reports* what it broke,
which is the number the research question turns on.
"""

from __future__ import annotations

from collections.abc import Sequence

from linalg_rag.chunking.boundaries import classify_units
from linalg_rag.config import describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import ChunkingOutput
from linalg_rag.types import Chunk, ComponentProvenance, ExtractedUnit, SourceDocument

__all__ = ["FixedSizeChunker"]


@register_component("chunker", "fixed_size")
class FixedSizeChunker:
    """Fixed-length windows with a fixed overlap, measured in characters.

    Implements :class:`linalg_rag.protocols.Chunker`.

    DESIGN: the window is measured in **characters**, not tokens. A token-based
    baseline would require choosing a tokeniser, and since the embedding model is
    itself an RQ1 variable, that choice would make the baseline move with the
    treatment --- the two arms would no longer be chunked comparably. Characters
    are tokeniser-independent and reproducible. ``size_unit="tokens"`` is
    accepted by the constructor and refused, so the decision surfaces rather than
    being silently unavailable.

    Note for interpreting results: character windows cut through display
    equations and matrix environments without noticing. That is not a defect of
    the implementation, it is the property being measured.
    """

    component_name = "chunker"
    strategy_name = "fixed_size"

    def __init__(
        self,
        chunk_size: int,
        overlap: int = 0,
        *,
        size_unit: str = "characters",
    ) -> None:
        if size_unit != "characters":
            raise NotImplementedError(
                f"size_unit={size_unit!r} is not implemented. The budget is measured "
                "in CHARACTERS by decision (docs/DECISIONS.md, D102, closing P9), not "
                "for want of a feature: the per-chunk token rate spans 0.33 to 0.59 and "
                "spans it equally in every arm, so the unit cancels in the comparison "
                "between arms, while a token budget would fix the token length and let "
                "the character length vary by the same factor. Re-opening it means "
                "re-running two sweeps and five downstream cells."
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if overlap < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size}); "
                "otherwise the window never advances"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.size_unit = size_unit

    @property
    def stride(self) -> int:
        return self.chunk_size - self.overlap

    def _provenance(self) -> ComponentProvenance:
        params = {
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "size_unit": self.size_unit,
            "strategy": self.strategy_name,
        }
        return describe_component(self, params)

    def chunk(
        self,
        document: SourceDocument,
        text: str,
        units: Sequence[ExtractedUnit],
        *,
        regions: Sequence[tuple[int, int]] | None = None,
    ) -> ChunkingOutput:
        """Window ``text``, optionally only within ``regions``.

        ``regions`` is how D45 is honoured: `chunking.regions.indexable_regions`
        yields the spans holding no worked solution, and windowing inside them
        means no chunk ever contains one. ``None`` windows the whole stream,
        which is what the corpus-statistics path wants --- it describes the
        corpus under a uniform cut, not what gets indexed.

        **The full stream is still passed, and every offset stays absolute.**
        Slicing the text and chunking the slice would be the obvious shortcut and
        is a trap: ``start`` is both the loop cursor and the emitted
        ``char_start``, and it is handed to `classify_units`, whose units index
        into the document stream. A region-relative cursor would not raise ---
        it would silently classify against the wrong coordinates and
        mis-attribute pages.

        ``ordinal`` runs once across the document rather than restarting per
        region, so ids keep their grammar, stay unique, and stay monotone in
        document position --- which is also the retriever's tie-break order.
        """
        provenance = self._provenance()
        chunks: list[Chunk] = []

        # DESIGN: the chunk id embeds the strategy parameters. Two sweeps over
        # chunk_size otherwise produce colliding ids for different text, which
        # would corrupt an index shared between arms of the same experiment.
        id_prefix = f"{document.document_id}:{self.strategy_name}_{self.chunk_size}_{self.overlap}"

        windows = tuple(regions) if regions is not None else ((0, len(text)),)
        ordinal = 0
        for region_start, region_end in windows:
            start = region_start
            length = region_end
            while start < length:
                end = min(start + self.chunk_size, length)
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
                        # Units without page attribution (a LaTeX source has
                        # none) are skipped rather than treated as page 0 or 1.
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
                if end >= length:
                    break
                start += self.stride

        return ChunkingOutput(chunks=tuple(chunks), provenance=provenance)
