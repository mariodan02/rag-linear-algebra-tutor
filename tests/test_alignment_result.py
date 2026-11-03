"""The filled alignment sheets, read back into two tables.

Two properties carry the file. A rate is never taken over a coding nobody
finished --- the refusal `didactic_result.py` already has, for the same reason.
And notational conformity is taken over the APPLICABLE cases only: a solution
that had no occasion to write a kernel has not violated the convention, and
putting it in the denominator would make conformity fall as an exercise touches
fewer topics.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


result = _load("alignment_result")
tables = _load("make_tables")

KEY = {
    "S001": {"run_dir": "results/x/control/.checkpoint-a.jsonl"},
    "S002": {"run_dir": "results/x/loop/.checkpoint-a.jsonl"},
}


def _marks(rows: Sequence[tuple[str, str, str, str]]) -> list[object]:
    return [result.Mark(*row) for row in rows]


def _sheet(path: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["blind_code", "unit", "criterion", "value", "note"]
        )
        writer.writeheader()
        writer.writerows([{"note": "", **row} for row in rows])
    return path


class TestItRefusesAnUnfinishedCoding:
    def test_an_empty_box_stops_the_count(self, tmp_path: Path) -> None:
        path = _sheet(
            tmp_path / "codifica_notazione.csv",
            [
                {"blind_code": "S001", "unit": "soluzione", "criterion": "a", "value": "conforme"},
                {"blind_code": "S001", "unit": "soluzione", "criterion": "b", "value": ""},
            ],
        )
        with pytest.raises(SystemExit, match="non è finita"):
            result.read_marks(path, result.NOTATION_VALUES)

    def test_a_value_outside_the_vocabulary_stops_it_too(self, tmp_path: Path) -> None:
        # Not a silent fourth category: "forse" would otherwise count as neither
        # conforming nor applicable and quietly leave the denominator.
        path = _sheet(
            tmp_path / "codifica_notazione.csv",
            [{"blind_code": "S001", "unit": "soluzione", "criterion": "a", "value": "forse"}],
        )
        with pytest.raises(SystemExit):
            result.read_marks(path, result.NOTATION_VALUES)

    def test_a_code_the_key_does_not_know_is_refused(self) -> None:
        marks = _marks([("S999", "soluzione", "a", "conforme")])
        with pytest.raises(SystemExit):
            result.notation_rows(marks, KEY, [("object_symbols", "a")])


class TestNotation:
    def test_the_rate_is_over_the_applicable_cases_and_the_rest_is_counted_apart(self) -> None:
        marks = _marks(
            [
                ("S001", "soluzione", "kernel_symbol", "conforme"),
                ("S001", "soluzione", "rank_symbol", "non_applicabile"),
                ("S002", "soluzione", "kernel_symbol", "non_conforme"),
                ("S002", "soluzione", "rank_symbol", "non_applicabile"),
            ]
        )
        rows = {
            (row["arm"], row["convention"]): row
            for row in result.notation_rows(
                marks, KEY, [("object_symbols", "kernel_symbol"), ("object_symbols", "rank_symbol")]
            )
        }
        assert rows[("control", "kernel_symbol")]["conformity_share"] == 1.0
        assert rows[("loop", "kernel_symbol")]["conformity_share"] == 0.0
        # Applicable nowhere: no rate at all, rather than a zero that reads as a
        # violation of a convention the solution never had to use.
        for arm in ("control", "loop"):
            assert rows[(arm, "rank_symbol")]["conformity_share"] is None
            assert rows[(arm, "rank_symbol")]["not_applicable"] == 1

    def test_a_convention_nobody_coded_still_gets_its_row(self) -> None:
        marks = _marks([("S001", "soluzione", "kernel_symbol", "conforme")])
        rows = result.notation_rows(
            marks, KEY, [("object_symbols", "kernel_symbol"), ("object_symbols", "image_symbol")]
        )
        absent = next(row for row in rows if row["convention"] == "image_symbol")
        assert absent["solutions"] == 0 and absent["conformity_share"] is None


class TestGroundedness:
    def test_the_share_is_over_steps_and_contradictions_are_counted_per_solution(self) -> None:
        marks = _marks(
            [
                ("S001", "passo 1", "fondatezza", "supportato"),
                ("S001", "passo 2", "fondatezza", "contraddetto"),
                ("S001", "passo 3", "fondatezza", "contraddetto"),
                ("S002", "passo 1", "fondatezza", "non_supportato"),
            ]
        )
        rows = {row["arm"]: row for row in result.groundedness_rows(marks, KEY)}
        control = rows["control"]
        assert control["steps"] == 3 and control["supported"] == 1
        assert control["support_share"] == pytest.approx(1 / 3)
        # Two contradicted steps in one solution are one solution, not two: the
        # column answers "in how many solutions did it contradict the book".
        assert control["contradicted"] == 2 and control["solutions_with_a_contradiction"] == 1
        assert rows["loop"]["solutions_with_a_contradiction"] == 0


class TestAgreement:
    def test_only_the_boxes_coded_twice_count(self) -> None:
        first = _marks(
            [
                ("S001", "soluzione", "kernel_symbol", "conforme"),
                ("S002", "soluzione", "kernel_symbol", "conforme"),
            ]
        )
        second = _marks([("S001", "soluzione", "kernel_symbol", "non_conforme")])
        assert result.agreement(first, second) == {
            "kernel_symbol": {"boxes": 1, "agree": 0, "share": 0.0}
        }


class TestTheTables:
    def _run(self, tmp_path: Path) -> Path:
        run = tmp_path / "alignment_result-abc"
        run.mkdir()
        (run / "run_manifest.json").write_text('{"run_id": "alignment_result-abc"}')
        with (run / "notation.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result.NOTATION_COLUMNS))
            writer.writeheader()
            writer.writerow(
                {
                    "arm": "rq2_fixed_pipeline_control",
                    "family": "object_symbols",
                    "convention": "kernel_symbol",
                    "solutions": "30",
                    "applicable": "0",
                    "conforming": "0",
                    "non_conforming": "0",
                    "not_applicable": "30",
                    "conformity_share": "",
                }
            )
        with (run / "groundedness.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result.GROUNDEDNESS_COLUMNS))
            writer.writeheader()
            writer.writerow(
                {
                    "arm": "rq2_fixed_pipeline_control",
                    "solutions": "30",
                    "steps": "200",
                    "supported": "150",
                    "contradicted": "10",
                    "unsupported": "40",
                    "support_share": "0.75",
                    "solutions_with_a_contradiction": "8",
                }
            )
        return tmp_path

    def test_a_convention_that_never_applies_prints_no_rate(self, tmp_path: Path) -> None:
        built = tables.alignment_tables(self._run(tmp_path))
        assert "---" in built["notation.tex"] and "0/0" not in built["notation.tex"]

    def test_both_tables_are_built_and_name_the_configuration(self, tmp_path: Path) -> None:
        built = tables.alignment_tables(self._run(tmp_path))
        assert set(built) == {"notation.tex", "groundedness.tex"}
        assert "Control" in built["groundedness.tex"]
        assert "0.750" in built["groundedness.tex"]

    def test_a_half_that_was_not_coded_yet_builds_only_the_other_table(
        self, tmp_path: Path
    ) -> None:
        root = self._run(tmp_path)
        (root / "alignment_result-abc" / "groundedness.csv").unlink()
        assert set(tables.alignment_tables(root)) == {"notation.tex"}

    def test_no_root_is_no_table_rather_than_a_failure(self) -> None:
        assert tables.alignment_tables(None) == {}
