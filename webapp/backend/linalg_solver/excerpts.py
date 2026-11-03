"""The excerpts a search retrieved, as the page shows them: the text and where it sits.

A search records chunk ids (`trajectory.SearchView`); a student reading the
solution wants the passages themselves, and where to find them in the book. So
the solver resolves every chunk of its index once, when it is built, into:

* the book, by its citation (`data/MANIFEST.md`);
* the heading the chunk sits under --- chapter, then section --- read from the
  markup by the same rule the retriever's headers use
  (`retrieval.context_headers.headings_for_chunks`);
* the text, through `latex_display.to_markdown`, as the book's statements are shown.

**Whole paragraphs only.** A chunk is cut by length, so it can begin inside a
formula: the `$` that opened it is in the previous chunk, every later `$` then
pairs the wrong way, and the page would show text as maths and maths as text with
no error anywhere. A LaTeX paragraph cannot begin inside a formula, so the excerpt
is narrowed to the whole paragraphs it holds, and `[…]` marks a side that was cut:
the model read slightly more there. The editor's apparatus a statement never
carries (Scientific Word's macro lines, `\\index`, spacing) goes, and an
environment's heading becomes its name, as the book prints it.

**Display only.** Nothing here reaches the model: the generator was handed the
chunk text exactly as the retriever returned it. **No page numbers**: the books
are LaTeX sources, and a page exists only in a compiled PDF this app never reads.

**A recorded run too** (`book_excerpts`). A run keeps chunk ids, not text, so the
chunks are rebuilt from `data/raw/` with the app's own chunker and budget --- no
embedder, no index. The id names the chunker, the budget and the overlap
(`fixed_size_2048_410`), so a run of another arm finds none of its ids here and
shows the count alone, as before. Checked against every recorded run of the
app's arm on 2026-10-22: the rebuilt chunks have, item by item, exactly the
length each run recorded as delivered (`context_characters`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from linalg_rag.ingestion.latex_index import balanced_group
from linalg_rag.retrieval.context_headers import headings_for_chunks
from linalg_rag.types import Chunk, ExtractedUnit
from linalg_solver.latex_display import to_markdown
from linalg_solver.theorems import BOOK_CITATION

__all__ = [
    "BOOKS",
    "NAMED",
    "Excerpt",
    "book_excerpts",
    "display",
    "excerpts_for",
    "retrieved",
    "whole_paragraphs",
]

#: The two books by the document id the index gives their chunks.
BOOKS: Mapping[str, str] = {
    "gal_libro_esercizi_2011": BOOK_CITATION,
    "gal_teoria_2002": "G. Albano, C. D'Apice, S. Salerno, Algebra lineare, CUES, 2002",
}

Excerpt = Mapping[str, str]

#: The environments the books number and name, as the printed book names them.
NAMED: Mapping[str, str] = {
    "theorem": "Teorema",
    "proposition": "Proposizione",
    "corollary": "Corollario",
    "lemma": "Lemma",
    "definition": "Definizione",
    "algorithm": "Algoritmo",
    "remark": "Osservazione",
    "example": "Esempio",
    "exercise": "Esercizio",
}
_PARAGRAPH = re.compile(r"\r?\n[ \t]*\r?\n")
_EDITOR = re.compile(
    r"^[ \t]*%TCIMACRO\{[^\n]*\r?\n|^[ \t]*%(?:Begin|End)Expansion[ \t]*\r?\n", re.MULTILINE
)
_LAYOUT = re.compile(
    r"\\(?:hrulefill|hfill|linebreak|clearpage|protect|tableofcontents|printindex|mainmatter"
    r"|frontmatter"
    r"|backmatter|tiny|scriptsize|footnotesize|LARGE|huge|Huge)\b"
    r"|\\[vh]space\*?\{[^}]*\}|\\thispagestyle\{[^}]*\}|\\markboth\{[^}]*\}\{[^}]*\}"
    r"|\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}|\\(?:begin|end)\{(?:quote|titlepage)\}"
)
#: Text-mode symbols, as the characters they print.
_SYMBOLS: Mapping[str, str] = {
    "\\copyright": "©",
    "\\textquotedblright": "\u201d",
    "\\textquotedblleft": "\u201c",
}
#: The theory book writes five references inside a formula, `($\\ref{4*})$`;
#: `to_markdown` drops the parenthesis with the reference and leaves the `$` alone.
_REF_IN_MATHS = re.compile(r"\(\$(\\(?:page)?ref\s*\{[^}]*\})\)\$")
#: `\\ ` is a space the editor forced; `\\\\ ` is a row break, and stays.
_FORCED_SPACE = re.compile(r"(?<!\\)\\ ")
#: A group whose braces nest once at most, as an accent inside a title (`Generalit\\`{a}`).
_GROUP = r"\{((?:[^{}]|\{[^{}]*\})*)\}"
_HEADING = re.compile(r"\\(?:chapter|section|subsection)\*?" + _GROUP)
_BEGIN = re.compile(r"\\begin\{(" + "|".join(NAMED) + r")\}")
_END = re.compile(r"\\end\{(?:" + "|".join(NAMED) + r")\}")
_INDEX = re.compile(r"\\index\{")
_ITALIC = re.compile(r"\\(?:textit|textsl|emph)" + _GROUP)
#: What Scientific Word's `\\TEXTsymbol` prints; anything else, as written.
_TEXT_SYMBOL: Mapping[str, str] = {"\\vert": "|", "\\backslash": "\\"}


def _italic(match: re.Match[str]) -> str:
    """Markdown emphasis, its spaces outside the stars: `* x *` is no emphasis at all."""
    inner = match.group(1)
    if not inner.strip():
        return inner
    lead = " " if inner[:1].isspace() else ""
    trail = " " if inner[-1:].isspace() else ""
    return f"{lead}*{inner.strip()}*{trail}"


def whole_paragraphs(text: str, *, starts_clean: bool, ends_clean: bool) -> tuple[str, bool, bool]:
    """The whole paragraphs of a chunk, and whether its head and its tail were cut.

    A chunk with no paragraph break inside is kept whole: there is nothing to
    narrow it to.
    """
    start, end = 0, len(text)
    if not starts_clean and (first := _PARAGRAPH.search(text)) is not None:
        start = first.end()
    if not ends_clean:
        breaks = [m.start() for m in _PARAGRAPH.finditer(text, start)]
        if breaks:
            end = breaks[-1]
    if start >= end:
        return text, False, False
    return text[start:end], start > 0, end < len(text)


def _without_index(text: str) -> str:
    """Every `\\index{...}`, nested braces and all; one the cut left open goes to the line end."""
    out, position = [], 0
    for match in _INDEX.finditer(text):
        if match.start() < position:
            continue
        out.append(text[position : match.start()])
        try:
            _, position = balanced_group(text, match.end() - 1)
        except ValueError:
            newline = text.find("\n", match.end())
            position = len(text) if newline < 0 else newline
    out.append(text[position:])
    return "".join(out)


def display(text: str, *, starts_clean: bool = False, ends_clean: bool = False) -> str:
    """A chunk as the page shows it: whole paragraphs, the apparatus gone, Markdown."""
    body, cut_head, cut_tail = whole_paragraphs(
        text, starts_clean=starts_clean, ends_clean=ends_clean
    )
    body = _without_index(_EDITOR.sub("", body))
    body = _REF_IN_MATHS.sub(r"(\1)", body)
    body = _FORCED_SPACE.sub(" ", _LAYOUT.sub("", body))
    for command, character in _SYMBOLS.items():
        body = re.sub(re.escape(command) + r"\b(?:\{\})?", character, body)
    body = re.sub(
        r"\\TEXTsymbol\{([^}]*)\}", lambda m: _TEXT_SYMBOL.get(m.group(1), m.group(1)), body
    )
    body = _HEADING.sub(r"\n\n**\1**\n\n", body)
    body = _BEGIN.sub(lambda m: f"\n\n**{NAMED[m.group(1)]}**", body)
    body = _ITALIC.sub(_italic, _END.sub("\n\n", body))
    # `to_markdown` puts display maths on lines of their own, so a `$$` inside a line
    # is one formula closing against the next (`$x$$.$`), which Markdown would
    # read as display maths.
    shown = re.sub(r"(?<=[^\n])\$\$(?=[^\n])", "$ $", to_markdown(body)).strip()
    return ("[…]\n\n" if cut_head else "") + shown + ("\n\n[…]" if cut_tail else "")


def _clean_edges(chunk: Chunk, texts: Mapping[str, str]) -> tuple[bool, bool]:
    """Whether the chunk begins and ends where a paragraph does, read from its book."""
    source = texts.get(chunk.document_id)
    if source is None:
        return False, False
    # A few characters either side say it; the whole prefix is not needed.
    before = source[max(0, chunk.char_start - 64) : chunk.char_start]
    after = source[chunk.char_end : chunk.char_end + 64]
    starts = chunk.char_start == 0 or re.search(r"\n[ \t]*\r?\n[ \t]*$", before) is not None
    ends = chunk.char_end >= len(source) or re.match(r"[ \t]*\r?\n[ \t]*\r?\n", after) is not None
    return starts, ends


def excerpts_for(
    chunks: Sequence[Chunk],
    units: Iterable[ExtractedUnit],
    texts: Mapping[str, str] | None = None,
) -> dict[str, Excerpt]:
    """Every chunk of the index, by id, ready for the page.

    `texts` is each book's extracted text by document id: it says whether a chunk
    begins and ends on a paragraph. Without it every edge is taken as cut.
    """
    headings = headings_for_chunks(chunks, list(units))
    edges = {chunk.chunk_id: _clean_edges(chunk, texts or {}) for chunk in chunks}
    return {
        chunk.chunk_id: {
            "chunk_id": chunk.chunk_id,
            "book": BOOKS.get(chunk.document_id, chunk.document_id),
            "heading": headings.get(chunk.chunk_id, ""),
            "text_md": display(
                chunk.text,
                starts_clean=edges[chunk.chunk_id][0],
                ends_clean=edges[chunk.chunk_id][1],
            ),
        }
        for chunk in chunks
    }


def retrieved(chunk_ids: Iterable[str], excerpts: Mapping[str, Excerpt]) -> list[Excerpt]:
    """The excerpts of one search, in the order it returned them; unknown ids are skipped."""
    return [excerpts[c] for c in chunk_ids if c in excerpts]


def book_excerpts(config_path: Path, *, root: Path, data_dir: Path) -> dict[str, Excerpt]:
    """Every chunk of the app's arm, rebuilt from the books; empty without them."""
    from linalg_rag.config import load_experiment_config
    from linalg_solver.build import _load_script  # build imports this module

    # A machine without the books, or without the runner's scripts, shows no excerpt.
    script = root / "scripts" / "rq1_retrieval.py"
    if not script.is_file() or not (data_dir / "raw").is_dir():
        return {}
    rq1 = _load_script(root, "rq1_retrieval")
    try:
        corpora = rq1.read_books(data_dir)
    except FileNotFoundError:
        return {}
    config = load_experiment_config(config_path)
    chunker = rq1.chunker_for(config, config.extras["retrieval_tool"]["size"])
    chunks = [
        chunk
        for corpus in corpora
        for chunk in chunker.chunk(
            corpus.document, corpus.text, corpus.units, regions=corpus.regions
        ).chunks
    ]
    return excerpts_for(
        chunks,
        (unit for corpus in corpora for unit in corpus.units),
        {corpus.document.document_id: corpus.text for corpus in corpora},
    )
