"""The excerpts a search retrieved, as the page shows them (`excerpts.py`)."""

from __future__ import annotations

from pathlib import Path

from linalg_rag.types import Chunk, ComponentProvenance, ExtractedUnit, StructuralRole
from linalg_solver.excerpts import (
    BOOKS,
    book_excerpts,
    display,
    excerpts_for,
    retrieved,
    whole_paragraphs,
)

PROVENANCE = ComponentProvenance(component="chunker", implementation="t", config_hash="h")
THEORY = "gal_teoria_2002"


def _unit(start: int, *flags: str) -> ExtractedUnit:
    return ExtractedUnit(
        unit_id=f"{THEORY}:u{start}",
        document_id=THEORY,
        text="u",
        char_start=start,
        char_end=start + 1,
        role=StructuralRole.THEOREM,
        role_confidence=1.0,
        inference_method="markup",
        flags=flags,
    )


def _chunk(start: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{THEORY}:c{start}",
        document_id=THEORY,
        text=text,
        ordinal=0,
        char_start=start,
        char_end=start + len(text),
        strategy="fixed_size",
        provenance=PROVENANCE,
    )


def test_an_excerpt_carries_its_book_its_heading_and_its_text_for_the_page() -> None:
    chunks = [_chunk(10, "Il rango di $A$ \\`{e} il massimo numero di righe indipendenti.")]
    found = excerpts_for(chunks, [_unit(0, "chapter:Matrici", "section:Rango")])
    excerpt = found[f"{THEORY}:c10"]
    assert excerpt["book"] == BOOKS[THEORY]
    assert excerpt["heading"] == "Matrici --- Rango"
    assert "è il massimo" in excerpt["text_md"] and "$A$" in excerpt["text_md"]


def test_a_search_shows_its_excerpts_in_its_own_order_and_skips_unknown_ids() -> None:
    found = excerpts_for([_chunk(10, "a"), _chunk(20, "b")], [])
    shown = retrieved([f"{THEORY}:c20", "elsewhere:c1", f"{THEORY}:c10"], found)
    assert [e["chunk_id"] for e in shown] == [f"{THEORY}:c20", f"{THEORY}:c10"]


def test_a_chunk_cut_inside_a_formula_shows_its_whole_paragraphs_and_marks_the_cuts() -> None:
    """Begun inside `$...$`, every later `$` would pair the wrong way, with no error."""
    text = "i}$ ne indica il determinante.\n\nSia $A$ una matrice.\n\nSe $B=A^{T}$ allora"
    shown = display(text)
    assert shown == "[…]\n\nSia $A$ una matrice.\n\n[…]"


def test_a_chunk_on_paragraph_boundaries_is_shown_whole() -> None:
    text = "Sia $A$ una matrice.\n\nAllora $B$ esiste."
    assert display(text, starts_clean=True, ends_clean=True) == text


def test_a_chunk_with_no_paragraph_break_is_kept_whole() -> None:
    assert whole_paragraphs("solo $x$ qui", starts_clean=False, ends_clean=False) == (
        "solo $x$ qui",
        False,
        False,
    )


def test_the_apparatus_goes_and_a_heading_becomes_the_printed_name() -> None:
    text = (
        "\\begin{proposition}\n (Rango)\n\\index{Rango!di una matrice@di una matrice"
        "\\`{a}} Il rango\\ di $A$.\n\\end{proposition}\n\\hrulefill\n\\vspace*{1cm}"
    )
    shown = display(text, starts_clean=True, ends_clean=True)
    assert shown.startswith("**Proposizione**") and "(Rango)" in shown
    assert "index" not in shown and "hrulefill" not in shown and "vspace" not in shown
    assert "Il rango di $A$." in shown


def test_a_reference_written_inside_a_formula_leaves_no_lone_dollar() -> None:
    shown = display("e dalla ($\\ref{4*})$ si deduce $x$.", starts_clean=True, ends_clean=True)
    assert shown.count("$") % 2 == 0 and "ref" not in shown


def test_two_formulas_side_by_side_are_not_read_as_display_maths() -> None:
    shown = display("vale $c(v) $$.$", starts_clean=True, ends_clean=True)
    assert "$$" not in shown


def test_a_machine_without_the_books_shows_no_excerpt(tmp_path: Path) -> None:
    found = book_excerpts(tmp_path / "solver.yaml", root=tmp_path, data_dir=tmp_path / "data")
    assert found == {}
