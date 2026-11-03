"""The one-page coding tool: what it shows, and above all what it must not.

The page is built from the sheets and never from the keys, so a coder cannot
learn which configuration wrote a solution. That is the property the whole
coding rests on, and it is one careless line away from being lost --- so the
check is a refusal in the script, and this file plants what it must refuse.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "coding_page.py"
    spec = importlib.util.spec_from_file_location("coding_page", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


page = _load()
DIDACTIC_RUBRIC = page.load_didactic_rubric(page.DEFAULT_DIDACTIC_RUBRIC, allow_draft=True)
NOTATION_RUBRIC = page.load_notation_rubric(page.DEFAULT_NOTATION_RUBRIC)


def _csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def sheets(tmp_path: Path) -> tuple[Path, Path]:
    didactic, alignment = tmp_path / "didattica", tmp_path / "allineamento"
    didactic.mkdir()
    alignment.mkdir()
    _csv(
        didactic / "codifica_didattica.csv",
        page.SHEETS["didattica"][1],
        [
            {"blind_code": "S001", "unit": "passo 1", "indicator": "specificity"},
            {"blind_code": "S001", "unit": "soluzione", "indicator": "reflection"},
            {"blind_code": "S002", "unit": "passo 1", "indicator": "specificity"},
        ],
    )
    _csv(
        alignment / "codifica_notazione.csv",
        page.SHEETS["notazione"][1],
        [{"blind_code": "S001", "unit": "soluzione", "criterion": "kernel_symbol"}],
    )
    _csv(
        alignment / "codifica_fondatezza.csv",
        page.SHEETS["fondatezza"][1],
        [{"blind_code": "S001", "unit": "passo 1", "criterion": "fondatezza"}],
    )
    (didactic / "scheda_didattica.md").write_text(
        "# Foglio\n\n## S001\n\n**Problema**\n\nCalcolare det(A).\n\n"
        "*Indicatori: specificity*\n\n---\n\n## S002\n\nAltro problema.\n",
        encoding="utf-8",
    )
    (alignment / "scheda_allineamento.md").write_text(
        "# Foglio\n\n## S001\n\n**Problema**\n\nCalcolare det(A).\n\n"
        "<details><summary>brano 1</summary>\n\nIl determinante.\n\n</details>\n\n"
        "*Notazione:* kernel_symbol\n",
        encoding="utf-8",
    )
    return didactic, alignment


def _payload(sheets: tuple[Path, Path]) -> dict[str, object]:
    return page.payload(*sheets, DIDACTIC_RUBRIC, NOTATION_RUBRIC)


class TestItStaysBlind:
    def test_the_page_carries_no_arm_no_key_and_no_verdict(self, sheets: tuple[Path, Path]) -> None:
        text = json.dumps(_payload(sheets), ensure_ascii=False)
        for forbidden in page.FORBIDDEN:
            assert forbidden not in text, forbidden

    def test_an_arm_that_reached_the_page_stops_it(self) -> None:
        # What a careless join would look like: the key's run_dir copied in.
        planted = {"solutions": [{"code": "S001", "text": "results/x/rq2_agentic_agent_verifies"}]}
        with pytest.raises(SystemExit, match="cieca"):
            page.check_blind(planted)

    def test_a_verdict_that_reached_the_page_stops_it_too(self) -> None:
        with pytest.raises(SystemExit):
            page.check_blind({"solutions": [{"code": "S001", "text": "il CAS dice REFUTED"}]})


class TestWhatItShows:
    def test_every_box_of_every_sheet_reaches_its_solution(self, sheets: tuple[Path, Path]) -> None:
        data = _payload(sheets)
        by_code = {item["code"]: item for item in data["solutions"]}  # type: ignore[index]
        assert sorted(by_code) == ["S001", "S002"]
        assert len(by_code["S001"]["didattica"]) == 2
        assert len(by_code["S001"]["notazione"]) == 1
        assert len(by_code["S001"]["fondatezza"]) == 1
        # A solution the alignment sheet does not cover is not a broken row: the
        # groundedness half exists only where retrieval returned something.
        assert by_code["S002"]["fondatezza"] == []

    def test_the_passages_survive_and_the_reminder_tail_does_not(
        self, sheets: tuple[Path, Path]
    ) -> None:
        first = _payload(sheets)["solutions"][0]  # type: ignore[index]
        assert "<details>" in first["text"] and "Il determinante." in first["text"]
        assert "*Notazione:*" not in first["text"] and "*Indicatori" not in first["text"]

    def test_each_criterion_carries_its_definition_and_what_does_not_count(
        self, sheets: tuple[Path, Path]
    ) -> None:
        data = _payload(sheets)
        indicator = data["indicators"]["specificity"]  # type: ignore[index]
        assert indicator["definition"] and indicator["guidance"]
        assert data["conventions"]["kernel_symbol"]["guidance"]  # type: ignore[index]

    def test_the_boxes_keep_the_order_the_sheet_wrote_them_in(
        self, sheets: tuple[Path, Path]
    ) -> None:
        # The unit column is "passo 3" and not an index, but the export rebuilds
        # the rows in this order, so a shuffle here would rewrite the file.
        first = _payload(sheets)["solutions"][0]  # type: ignore[index]
        assert [box["unit"] for box in first["didattica"]] == ["passo 1", "soluzione"]

    def test_marks_already_in_the_sheet_come_back_as_work_done(
        self, sheets: tuple[Path, Path]
    ) -> None:
        didactic, _ = sheets
        rows = list(csv.DictReader((didactic / "codifica_didattica.csv").open(encoding="utf-8")))
        rows[0]["value"] = "1"
        _csv(didactic / "codifica_didattica.csv", page.SHEETS["didattica"][1], rows)
        first = _payload(sheets)["solutions"][0]  # type: ignore[index]
        assert first["didattica"][0]["value"] == "1"


class TestTheFileItWrites:
    def test_it_is_one_file_with_the_data_inside_and_no_network(
        self, sheets: tuple[Path, Path]
    ) -> None:
        rendered = page.render(_payload(sheets), sheets[0] / "codifica.html")
        assert "__DATA__" not in rendered
        assert "S001" in rendered
        for remote in ("http://", "https://", "fetch(", "XMLHttpRequest"):
            assert remote not in rendered, remote

    def test_the_export_columns_are_the_sheets_own(self) -> None:
        # The three files are read back by didactic_result.py and
        # alignment_result.py, which name their columns.
        assert page.SHEETS["didattica"][1][:3] == ("blind_code", "unit", "indicator")
        assert page.SHEETS["notazione"][1][:3] == ("blind_code", "unit", "criterion")

    def test_nothing_to_code_is_refused_rather_than_an_empty_page(self, tmp_path: Path) -> None:
        empty = tmp_path / "vuota"
        empty.mkdir()
        with pytest.raises(SystemExit):
            page.payload(empty, empty, DIDACTIC_RUBRIC, NOTATION_RUBRIC)


class TestTheMathematics:
    """KaTeX is linked from beside the page, and only if it is there."""

    def test_the_tags_appear_when_the_folder_is_beside_the_page(self, tmp_path: Path) -> None:
        fonts = tmp_path / "katex"
        fonts.mkdir()
        (fonts / "katex.min.js").write_text("", encoding="utf-8")
        head = page.katex_head(tmp_path / "codifica.html")
        assert "katex/katex.min.css" in head and "auto-render" in head

    def test_without_the_folder_the_page_is_still_a_page(self, tmp_path: Path) -> None:
        # It then shows the formulas as source. Worse to read, still codable ---
        # which is what a file copied somewhere else must remain.
        assert page.katex_head(tmp_path / "codifica.html") == ""

    def test_the_library_is_never_loaded_from_a_network(self, sheets: tuple[Path, Path]) -> None:
        # A request while reading the course material would put in somebody's log
        # when and how much of the thesis's corpus is being read.
        out = sheets[0] / "codifica.html"
        katex = sheets[0] / "katex"
        katex.mkdir()
        (katex / "katex.min.js").write_text("", encoding="utf-8")
        rendered = page.render(_payload(sheets), out)
        assert "katex/katex.min.js" in rendered
        assert "//cdn" not in rendered and "https:" not in rendered
