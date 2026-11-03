"""The book's own statements, reached through the bridge the eval set already uses.

They read the exercise book in `data/raw/`, and skip on a clone that does not
carry it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from linalg_solver.catalog import load_catalog
from linalg_solver.theorems import EXERCISE_BOOK, load_results

REPO = Path(__file__).resolve().parents[2]
BOOK = REPO / EXERCISE_BOOK
ITEMS = REPO / "eval_sets/gal/items.yaml"


@pytest.fixture(scope="module")
def results() -> dict[str, object]:
    if not BOOK.is_file():
        pytest.skip("the exercise book is not in this checkout")
    return dict(load_results(BOOK))


def test_a_statement_is_the_books_with_its_apparatus_removed(results: dict[str, object]) -> None:
    from linalg_solver.theorems import BookResult

    stated = results["theorem_invertibilita_di_una_matrice"]
    assert isinstance(stated, BookResult)
    assert "Una matrice quadrata $A$" in stated.statement_md  # the first letter survives
    assert "\\label" not in stated.statement_md and "\\index" not in stated.statement_md
    assert stated.chapter == "Matrici e sistemi lineari"


def test_every_result_a_solution_cites_has_its_statement(results: dict[str, object]) -> None:
    """The ids come from `checklist_id`, the builder's own mapping, so they meet."""
    cited = {ref for exercise in load_catalog(ITEMS) for ref in exercise.syllabus_refs}
    if not cited:
        pytest.skip("problem texts are derived (DECISIONS.md, «Cose che sembrano difetti» §6)")
    assert cited <= results.keys()


def test_no_label_is_shown_as_a_number(results: dict[str, object]) -> None:
    from linalg_solver.theorems import BookResult

    for stated in results.values():
        assert isinstance(stated, BookResult)
        assert "teor " not in stated.statement_md


def test_without_the_source_there_is_nothing_to_show(tmp_path: Path) -> None:
    assert load_results(tmp_path / "absent.tex") == {}
