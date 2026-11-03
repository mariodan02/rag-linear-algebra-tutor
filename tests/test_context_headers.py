"""The heading a chunk is embedded under, and the three ways it could lie."""

from __future__ import annotations

from typing import Any

from linalg_rag.retrieval.context_headers import (
    embedded_texts,
    heading_of,
    headings_for_chunks,
)
from linalg_rag.types import Chunk, ComponentProvenance, ExtractedUnit, StructuralRole

PROVENANCE = ComponentProvenance(component="chunker", implementation="t", config_hash="h")


def unit(start: int, *flags: str, document_id: str = "gal", text: str = "u") -> ExtractedUnit:
    return ExtractedUnit(
        unit_id=f"{document_id}:u{start}",
        document_id=document_id,
        text=text,
        char_start=start,
        char_end=start + len(text),
        role=StructuralRole.THEOREM,
        role_confidence=1.0,
        inference_method="markup",
        flags=flags,
    )


def chunk(start: int, text: str = "enunciato", *, document_id: str = "gal", **kw: Any) -> Chunk:
    return Chunk(
        chunk_id=f"{document_id}:c{start}",
        document_id=document_id,
        text=text,
        ordinal=0,
        char_start=start,
        char_end=start + len(text),
        strategy="fixed_size",
        provenance=PROVENANCE,
        **kw,
    )


class TestTheHeadingOfAUnit:
    def test_it_reads_the_levels_the_markup_recorded(self) -> None:
        found = heading_of(unit(0, "chapter:Autovalori", "section:Diagonalizzazione"))
        assert found == "Autovalori --- Diagonalizzazione"

    def test_the_outermost_level_comes_first_whatever_order_the_flags_are_in(self) -> None:
        found = heading_of(unit(0, "section:Diagonalizzazione", "chapter:Autovalori"))
        assert found == "Autovalori --- Diagonalizzazione"

    def test_a_deeper_level_is_left_out_by_default(self) -> None:
        """`Esercizi` is a subsection title in both books, so it would be shared
        by every chunk of the chapter and discriminate nothing."""
        found = heading_of(unit(0, "chapter:Autovalori", "subsection:Esercizi"))
        assert found == "Autovalori"

    def test_a_unit_with_no_heading_gets_an_empty_string(self) -> None:
        assert heading_of(unit(0, "latex-env:theorem")) == ""


class TestTheHeadingOfAChunk:
    def test_a_chunk_takes_the_heading_in_force_where_it_begins(self) -> None:
        units = [unit(0, "chapter:Primo"), unit(500, "chapter:Secondo")]
        headings = headings_for_chunks([chunk(600)], units)
        assert headings["gal:c600"] == "Secondo"

    def test_a_chunk_spanning_a_boundary_keeps_the_heading_it_began_under(self) -> None:
        """The declared rule. Both readings are defensible; what is not
        defensible is a table that cannot say which one ran."""
        units = [unit(0, "chapter:Primo"), unit(50, "chapter:Secondo")]
        headings = headings_for_chunks([chunk(10, "x" * 100)], units)
        assert headings["gal:c10"] == "Primo"

    def test_offsets_are_read_per_document(self) -> None:
        """The same character position means different things in the two books,
        and a lookup that ignored the document would file a chunk of one under a
        heading of the other."""
        units = [
            unit(0, "chapter:Esercizi", document_id="esercizi"),
            unit(0, "chapter:Teoria", document_id="teoria"),
        ]
        headings = headings_for_chunks([chunk(10, document_id="teoria")], units)
        assert headings["teoria:c10"] == "Teoria"

    def test_a_chunk_before_every_unit_carries_no_heading(self) -> None:
        """An empty string, never an invented title: front matter sits under no
        chapter, and naming one would put a fact in the index that the source
        does not state."""
        headings = headings_for_chunks([chunk(0)], [unit(100, "chapter:Primo")])
        assert headings["gal:c0"] == ""


class TestTheEmbeddedText:
    def test_the_heading_precedes_the_chunk_text(self) -> None:
        block = chunk(0, "Sia A una matrice.")
        texts = embedded_texts([block], {block.chunk_id: "Autovalori"})
        assert texts[block.chunk_id] == "Autovalori\n\nSia A una matrice."

    def test_without_a_heading_the_text_is_handed_over_unchanged(self) -> None:
        """The option degrades to the plain index, not to an index of blank
        lines: a chunk with no heading must embed exactly what it embeds today."""
        block = chunk(0, "Sia A una matrice.")
        texts = embedded_texts([block], {block.chunk_id: ""})
        assert texts[block.chunk_id] == block.text

    def test_the_chunk_itself_is_never_modified(self) -> None:
        """The whole reason this lives on the index side: `Chunk.text` is the
        slice of the source it names, and RQ1's arms are compared on where they
        cut."""
        block = chunk(0, "Sia A una matrice.")
        embedded_texts([block], {block.chunk_id: "Autovalori"})
        assert block.text == "Sia A una matrice."
