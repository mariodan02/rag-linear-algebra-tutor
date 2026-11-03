"""The results the course's exercise book states, as the book states them.

A hint that names "Invertibilità di una matrice" helps less than the theorem
itself, and the exercise book recalls every result it uses in its own
`theorem`, `definition`, `algorithm`... environments. Each carries a `\\label`
and an `\\index` entry, and the pair is the author saying "this handle denotes
that named result" --- the bridge `ingestion.latex_index` reads, matched by
containment, and `evaluation.syllabus.checklist_id` turns the name into the id
an exercise's `syllabus_refs` already carry (D31). This module walks the same
environments with the same primitives and keeps what that bridge drops: the
statement.

**Cited, not numbered.** The citation is the book and the chapter the result
sits in. The label (`teor 6`) is the author's handle and nothing guarantees it
matches the printed numbering, so it is never shown as a number.

**Display only.** The text goes through `latex_display.to_markdown`, which is a
reader, not a parser; nothing here reaches the model. The source is read from
`data/raw/`, and a machine without it simply has no statements to show.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from linalg_rag.evaluation.syllabus import checklist_id
from linalg_rag.ingestion.latex_index import (
    RESULT_ENVIRONMENTS,
    balanced_group,
    delatex,
    index_entries,
    read_source,
)
from linalg_rag.types import FrozenModel
from linalg_solver.latex_display import to_markdown

__all__ = ["BOOK_CITATION", "EXERCISE_BOOK", "BookResult", "load_results"]

EXERCISE_BOOK = Path("data/raw/LibroEse2011_ISBNCorretto_VF.tex")

#: From the book's own front matter, as `data/MANIFEST.md` records it.
BOOK_CITATION = "G. Albano, La prova scritta di geometria: tra teoria e pratica, CUES, 2011"

_CHAPTER = re.compile(r"\\chapter\*?\{")
_LABEL = re.compile(r"\\label\{")
_INDEX = re.compile(r"\\index\{")


class BookResult(FrozenModel):
    """One named result, with its statement and where the book states it."""

    id: str
    #: The environment: `theorem`, `definition`, `algorithm`, ...
    environment: str
    #: The name the book's index gives it.
    name: str
    chapter: str
    #: Markdown with `$`/`$$` maths, for KaTeX.
    statement_md: str


def _strip(body: str, pattern: re.Pattern[str]) -> str:
    """Drop every `\\label{...}` or `\\index{...}`, braces balanced."""
    out, position = [], 0
    for match in pattern.finditer(body):
        if match.start() < position:
            continue
        _, end = balanced_group(body, match.end() - 1)
        out.append(body[position : match.start()])
        position = end  # `balanced_group` already returns the offset past the brace
    out.append(body[position:])
    return "".join(out)


def _chapters(text: str) -> list[tuple[int, str]]:
    return [
        (m.start(), " ".join(delatex(balanced_group(text, m.end() - 1)[0]).split()))
        for m in _CHAPTER.finditer(text)
    ]


def _chapter_at(chapters: list[tuple[int, str]], offset: int) -> str:
    title = ""
    for start, name in chapters:
        if start > offset:
            break
        title = name
    return title


def load_results(path: Path = EXERCISE_BOOK) -> dict[str, BookResult]:
    """Every indexed result of the exercise book, by checklist id; empty without the source.

    Where two environments index the same name, the first stated is kept: the
    book recalls a result where it is first needed.
    """
    try:
        text = read_source(path)
    except OSError:
        return {}
    chapters = _chapters(text)
    found: dict[str, BookResult] = {}
    for environment in RESULT_ENVIRONMENTS:
        pattern = re.compile(
            r"\\begin\{"
            + re.escape(environment)
            + r"\}(.*?)\\end\{"
            + re.escape(environment)
            + r"\}",
            re.DOTALL,
        )
        for match in pattern.finditer(text):
            block = match.group(1)
            entries = index_entries(block)
            if not entries or _LABEL.search(block) is None:
                continue
            identifier = checklist_id(entries[0].category, entries[0].name)
            # An index category the checklist does not admit names no syllabus result.
            if identifier is None or identifier in found:
                continue
            found[identifier] = BookResult(
                id=identifier,
                environment=environment,
                name=entries[0].name,
                chapter=_chapter_at(chapters, match.start()),
                statement_md=to_markdown(_strip(_strip(block, _LABEL), _INDEX)),
            )
    return found


def cited(results: Mapping[str, BookResult], refs: tuple[str, ...]) -> list[BookResult]:
    """The results an exercise's solution cites, in its order, where the book states them."""
    return [results[ref] for ref in refs if ref in results]
