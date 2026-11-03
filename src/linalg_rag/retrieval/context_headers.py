"""The heading a chunk sits under, prepended to the text that gets embedded.

**Why.** RQ1's retrieval half measured the level, and it is low: unit recall
0.067--0.104 at `k=5` and 0.246--0.304 at `k=20`, with a hit rate reported
beside it since D96. One cause is visible in the corpus: a theorem states its
content and names its subject once, in the heading above it. A result about
eigenvalues that never writes the word does not resemble a query that does,
however close the two are mathematically --- and the encoder sees only the chunk.

**What this is not.** It is not a chunking arm. ``Chunk.text`` is exactly the
slice of the source between ``char_start`` and ``char_end``, two tests pin that,
and RQ1's arms are compared on where they cut. What changes here is the string
handed to the *embedder*: the chunk keeps its text, the index holds a vector of
heading plus text. The retrieved material a reader is shown is unchanged, which
is why `Chars@k` keeps counting the chunk text alone.

**The rule, declared rather than discovered.** A chunk takes the heading in
force at its **first character**. A chunk that spans a heading boundary
therefore carries the heading it begins under, not the one it ends under and not
both: the alternative rules are defensible, and the point is that the file says
which one ran. A chunk with no preceding unit carries no heading --- an empty
string, never an invented title.

**Chapter and section, not deeper.** `LatexExtractor` records every enclosing
level, but in these two books a subsection is frequently ``Esercizi`` or
``Soluzioni``, which every chunk of that chapter would then share. A term that
appears everywhere discriminates nothing and costs input tokens, so the default
stops at the section.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from linalg_rag.types import Chunk, ExtractedUnit

__all__ = [
    "DEFAULT_LEVELS",
    "embedded_texts",
    "heading_of",
    "headings_for_chunks",
]

#: The levels that reach the embedder, outermost first.
DEFAULT_LEVELS: tuple[str, ...] = ("chapter", "section")


def heading_of(unit: ExtractedUnit, levels: Sequence[str] = DEFAULT_LEVELS) -> str:
    """The heading path recorded on ``unit``, outermost level first.

    Read from the flags `LatexExtractor` writes (``chapter:Titolo``), which are
    facts about the markup and not an inference. Levels the unit does not carry
    are skipped rather than filled: a section with no chapter above it is a
    document that says so.
    """
    titles = []
    for level in levels:
        prefix = f"{level}:"
        found = next((flag[len(prefix) :] for flag in unit.flags if flag.startswith(prefix)), None)
        if found:
            titles.append(found)
    return " --- ".join(titles)


def headings_for_chunks(
    chunks: Sequence[Chunk],
    units: Sequence[ExtractedUnit],
    levels: Sequence[str] = DEFAULT_LEVELS,
) -> dict[str, str]:
    """``chunk_id -> heading``, by the rule in the module docstring.

    Units are grouped by document because offsets are per document: the same
    character position means different things in the two books, and a lookup
    that ignored the document would file a chunk of one under a heading of the
    other.
    """
    by_document: dict[str, list[tuple[int, str]]] = {}
    for unit in units:
        heading = heading_of(unit, levels)
        by_document.setdefault(unit.document_id, []).append((unit.char_start, heading))
    for starts in by_document.values():
        starts.sort()

    headings: dict[str, str] = {}
    for chunk in chunks:
        candidates = by_document.get(chunk.document_id, [])
        found = ""
        for start, heading in candidates:
            if start > chunk.char_start:
                break
            found = heading
        headings[chunk.chunk_id] = found
    return headings


def embedded_texts(chunks: Sequence[Chunk], headings: Mapping[str, str]) -> dict[str, str]:
    """``chunk_id -> the string to embed``: heading, blank line, chunk text.

    A chunk whose heading is empty is handed its own text unchanged, so the
    option degrades to the plain index rather than to an index of blank lines.
    """
    return {
        chunk.chunk_id: (
            f"{headings[chunk.chunk_id]}\n\n{chunk.text}"
            if headings.get(chunk.chunk_id)
            else chunk.text
        )
        for chunk in chunks
    }
