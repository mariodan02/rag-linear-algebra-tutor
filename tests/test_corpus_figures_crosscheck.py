"""The corpus figures, recounted independently of the code that produces them.

**Why a second implementation is the point.** `scripts/corpus_stats.py` is the
single source of every corpus number in the thesis. A bug in it does not produce
one wrong figure --- it produces a whole table of figures that agree with each
other, are reproducible, carry a run id, and are wrong together. Re-reading its
own CSV proves nothing about that.

So this counts the same things a second time, straight off the raw sources, with
regexes written to be *different* from the ones under test, and compares. It is
the one place in this repository where duplicated logic is deliberate.

**It found one on the first run.** `chapters` was `\\chapter\\*?\\s*\\{`, so it
counted unnumbered front matter: the exercise book was reported as having 8
chapters when it has 5, the extras being "Ringraziamenti", "Lettera agli
studenti" and `\\chapter*{\\protect\\bigskip}` --- a vertical space with a chapter
command wrapped round it. That figure had already reached
`docs/tables/corpus_documents.tex`, which is versioned and destined for Chapter
3.

**It skips rather than passes when the corpus is absent** --- one of the entries
in the section of `docs/DECISIONS.md` listing what looks like a defect in this
repository and is not. `data/raw/` is versioned (D47), but the
`corpus_stats` run under `results/` is not, so until one is written there is
nothing to compare against.
A skip says so; a pass would be this file committing the error it exists to
catch.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

#: document_id -> the raw source it was extracted from.
SOURCES: dict[str, str] = {
    "gal_libro_esercizi_2011": "data/raw/LibroEse2011_ISBNCorretto_VF.tex",
    "gal_algebra_lineare_2ed": "data/raw/algebra-lineare-2ndEditionVF.tex",
}
SOURCE_ENCODING = "iso-8859-1"


def strip_comments(text: str) -> str:
    """Drop LaTeX comments: a ``%`` not preceded by a backslash starts one.

    Written here rather than imported, on purpose. Importing the implementation
    under test would make this file agree with it by construction.
    """
    return "\n".join(re.split(r"(?<!\\)%", line)[0] for line in text.split("\n"))


def raw_body(relative: str) -> str:
    path = REPO / relative
    if not path.is_file():
        pytest.skip(f"{relative} is not in this checkout (versioned since D47)")
    return strip_comments(path.read_text(encoding=SOURCE_ENCODING).replace("\r\n", "\n"))


def latest_run() -> Path:
    base = REPO / "results" / "corpus_stats"
    runs = [p for p in base.glob("*") if (p / "documents.csv").is_file()] if base.is_dir() else []
    if not runs:
        pytest.skip("no corpus_stats run under results/ (not versioned)")
    return max(runs, key=lambda p: p.stat().st_mtime)


def reported() -> dict[str, dict[str, str]]:
    with (latest_run() / "documents.csv").open(newline="", encoding="utf-8") as handle:
        return {row["document_id"]: row for row in csv.DictReader(handle)}


#: column -> a regex counting the same thing, written independently.
#:
#: Every one of these is deliberately explicit about the starred form, because
#: that is exactly where the first defect was: `\chapter*` is unnumbered front
#: matter and is not a chapter of the book.
COUNTS: dict[str, str] = {
    "labels": r"\\label\{",
    "refs_ref": r"(?<!page)\\ref\{",
    "refs_pageref": r"\\pageref\{",
    "index_entries_raw": r"\\index\{",
    "chapters": r"\\chapter\s*\{",
    "chapters_unnumbered": r"\\chapter\*\s*\{",
    "sections": r"\\section\s*\{",
    "sections_unnumbered": r"\\section\*\s*\{",
}


@pytest.mark.parametrize("document_id", sorted(SOURCES))
@pytest.mark.parametrize("column", sorted(COUNTS))
def test_the_reported_figure_matches_an_independent_count(document_id: str, column: str) -> None:
    rows = reported()
    if document_id not in rows:
        pytest.skip(f"the latest run has no row for {document_id}")
    body = raw_body(SOURCES[document_id])
    mine = len(re.findall(COUNTS[column], body))
    theirs = int(rows[document_id][column])
    assert mine == theirs, (
        f"{document_id}.{column}: corpus_stats.py reports {theirs}, an independent "
        f"count of the raw source gives {mine}. One of the two is wrong, and the "
        "figure is on its way into the thesis."
    )


def test_the_starred_and_numbered_counts_are_kept_apart() -> None:
    """The defect that prompted this file, pinned as a property.

    A single `chapters` column that counted both would pass every test above ---
    the independent count would have the same bug. What makes it catchable is
    that the two are *separate columns*, so a document with unnumbered front
    matter has a non-zero one and the conflation becomes visible.
    """
    rows = reported()
    exercise = rows.get("gal_libro_esercizi_2011")
    if exercise is None:
        pytest.skip("the latest run has no exercise-book row")
    assert int(exercise["chapters_unnumbered"]) > 0, (
        "the exercise book has unnumbered front matter; if this is zero the "
        "starred form has been folded back into the chapter count"
    )
    body = raw_body(SOURCES["gal_libro_esercizi_2011"])
    starred = len(re.findall(r"\\chapter\*", body))
    assert int(exercise["chapters_unnumbered"]) == starred, (
        "the starred count must equal the starred commands in the source"
    )
    assert int(exercise["chapters"]) + starred == len(re.findall(r"\\chapter\*?\s*\{", body)), (
        "numbered plus starred must exhaust the chapter commands"
    )


_ARRAY_BEGIN = re.compile(r"\\begin\{array\}")
_ARRAY_END = re.compile(r"\\end\{array\}")


def _array_events(body: str) -> list[tuple[int, int, int]]:
    return sorted(
        [(m.start(), m.end(), 1) for m in _ARRAY_BEGIN.finditer(body)]
        + [(m.start(), m.end(), -1) for m in _ARRAY_END.finditer(body)]
    )


def _array_environments(body: str) -> tuple[int, int, list[str]]:
    """(top-level count, nested-begin count, top-level bodies)."""
    depth = 0
    top = 0
    nested = 0
    start = 0
    bodies: list[str] = []
    for s, e, kind in _array_events(body):
        if kind == 1:
            if depth == 0:
                top += 1
                start = e
            else:
                nested += 1
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                bodies.append(body[start:s])
    assert depth == 0, "unbalanced \\begin{array}/\\end{array}"
    return top, nested, bodies


def _array_dims(environment: str) -> tuple[int, int]:
    """(rows, cols), counting `&` and `\\\\` only outside nested arrays."""
    text = environment.lstrip()
    if text.startswith("{"):  # the column spec
        depth = 0
        for j, ch in enumerate(text):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    text = text[j + 1 :]
                    break
    separators = [0]
    depth = 0
    j = 0
    while j < len(text):
        match = _ARRAY_BEGIN.match(text, j) or _ARRAY_END.match(text, j)
        if match:
            depth += 1 if match.re is _ARRAY_BEGIN else -1
            j = match.end()
            continue
        if depth == 0:
            if text.startswith("\\\\", j):
                separators.append(0)
                j += 2
                continue
            if text[j] == "&":
                separators[-1] += 1
        j += 1
    return len(separators), max(separators) + 1


class TestTheArrayFiguresOfD34:
    """D34 grounds `max_entries: 1024` in the corpus's `array` environments.

    The figures the entry used to carry --- 1,531 environments, 79 of them
    nested --- reproduced under no reading of the stated method; these are the
    recounted ones, pinned here because no versioned script emits them."""

    def test_the_token_count(self) -> None:
        assert len(_ARRAY_BEGIN.findall(raw_body(SOURCES["gal_libro_esercizi_2011"]))) == 1553
        assert len(_ARRAY_BEGIN.findall(raw_body(SOURCES["gal_algebra_lineare_2ed"]))) == 57

    def test_the_environment_count_with_nesting_counted_once(self) -> None:
        exercise_top, exercise_nested, _ = _array_environments(
            raw_body(SOURCES["gal_libro_esercizi_2011"])
        )
        theory_top, theory_nested, _ = _array_environments(
            raw_body(SOURCES["gal_algebra_lineare_2ed"])
        )
        assert (exercise_top, exercise_nested) == (1242, 311)
        assert (theory_top, theory_nested) == (57, 0)

    def test_the_largest_environment_and_the_tail_beyond_25_entries(self) -> None:
        entries = []
        for relative in SOURCES.values():
            for environment in _array_environments(raw_body(relative))[2]:
                rows, cols = _array_dims(environment)
                entries.append((rows * cols, rows, cols))
        assert max(entries) == (35, 7, 5), "the figure max_entries: 1024 is grounded on"
        assert sum(1 for e in entries if e[0] > 25) == 6


def test_the_extracted_body_is_no_larger_than_the_source() -> None:
    """A sanity bound the character count must satisfy.

    Extraction drops comments and preamble, so the body can only shrink. A
    reported size larger than the source would mean something was counted twice
    --- which is one of the readings the 1,107,887 figure could have had.
    """
    rows = reported()
    for document_id, relative in SOURCES.items():
        if document_id not in rows:
            continue
        source_length = (
            len((REPO / relative).read_text(encoding=SOURCE_ENCODING).replace("\r\n", "\n"))
            if (REPO / relative).is_file()
            else None
        )
        if source_length is None:
            pytest.skip("corpus material not in this checkout")
        assert int(rows[document_id]["characters"]) <= source_length, (
            f"{document_id}: the extracted body is reported as larger than the source"
        )
