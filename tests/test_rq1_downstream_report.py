"""The downstream reader's three refusals, and the denominators it exists for.

`scripts/rq1_downstream_report.py` turns RQ1's downstream runs into the table the
prose quotes, so what it silently includes becomes a thesis figure. Each refusal
below corresponds to a way that has gone wrong in this repository already: a
smoke run read as a measurement, an empty report read as a null result, and a
rate read without the sample it rests on.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def load() -> Any:
    path = ROOT / "scripts" / "rq1_downstream_report.py"
    spec = importlib.util.spec_from_file_location("rq1_downstream_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


report = load()


def write(root: Path, arm: str, size: int, rows: list[dict[str, Any]], **extra: Any) -> Path:
    run = root / f"rq1_downstream_{arm}" / f"run-{arm}-{size}"
    run.mkdir(parents=True)
    (run / "correctness_downstream.json").write_text(
        json.dumps({"arm": f"rq1_downstream_{arm}", "size": size, "k": 5, "report": rows} | extra),
        encoding="utf-8",
    )
    return run


def row(**over: Any) -> dict[str, Any]:
    base = {
        "stratum": "fully_verifiable",
        "instrument": "cas",
        "n_items": 200,
        "n_correct": 30,
        "n_incorrect": 10,
        "n_undecided": 160,
    }
    return base | over


class TestWhatItRefuses:
    def test_a_limited_run_is_excluded_and_named(self, tmp_path: Path) -> None:
        """`--limit` exists to exercise the chain end to end. Its figures are not
        measurements, and the script says which run it dropped rather than
        producing a table that is quietly short of an arm."""
        write(tmp_path, "baseline_fixed", 1024, [row()], limited=True)
        cells, skipped = report.read_downstream(tmp_path)
        assert cells == []
        assert any("LIMITED" in line for line in skipped)

    def test_a_run_with_no_report_is_named_rather_than_skipped(self, tmp_path: Path) -> None:
        """An empty report means the set scored nothing. Dropped in silence it
        reads as an arm that tied."""
        write(tmp_path, "unit_atomic", 1024, [], limited=False, reason="scored no items")
        cells, skipped = report.read_downstream(tmp_path)
        assert cells == []
        assert any("scored no items" in line for line in skipped)

    def test_a_scored_run_is_read(self, tmp_path: Path) -> None:
        write(tmp_path, "unit_overflow", 2048, [row()], limited=False)
        cells, _ = report.read_downstream(tmp_path)
        assert [(c.arm, c.size) for c in cells] == [("unit_overflow", 2048)]


class TestTheDenominatorsAreThePoint:
    def test_accuracy_is_over_decided_and_carries_its_sample(self) -> None:
        cell = report.Cell(
            arm="a",
            size=1024,
            stratum="fully_verifiable",
            instrument="cas",
            correct=28,
            decided=42,
            undecided=161,
            items=203,
        )
        assert cell.accuracy is not None
        assert abs(cell.accuracy - 28 / 42) < 1e-12
        assert cell.decided == 42

    def test_a_cell_nothing_decided_reports_no_rate_rather_than_zero(self) -> None:
        """Zero decided is not an accuracy of zero: nobody was asked (D2)."""
        cell = report.Cell(
            arm="a",
            size=1024,
            stratum="not_verifiable",
            instrument="cas",
            correct=0,
            decided=0,
            undecided=9,
            items=9,
        )
        assert cell.accuracy is None
        assert cell.standard_error is None
        assert "---" in report._show(cell)

    def test_the_error_shrinks_with_the_sample_it_is_taken_over(self) -> None:
        """The reason it is printed: the CAS decides ~45 items and the judge
        ~165, so the same spread means different things in the two rows."""
        small = report.Cell("a", 1024, "s", "cas", 30, 45, 0, 200)
        large = report.Cell("a", 1024, "s", "llm_judge", 110, 165, 0, 200)
        assert small.standard_error is not None and large.standard_error is not None
        assert small.standard_error > large.standard_error


class TestACellIsBudgetAndCutOff:
    """Two runs of one arm at one budget and different `k` are two conditions.
    Until 2026-09-11 the reader keyed cells on the budget alone, so the `k=5` and
    `k=20` passes at 2,048 printed as indistinguishable rows."""

    def test_two_cut_offs_at_one_budget_stay_apart(self, tmp_path: Path) -> None:
        for k in (5, 20):
            run = tmp_path / "rq1_downstream_unit_atomic" / f"run-{k}"
            run.mkdir(parents=True)
            (run / "correctness_downstream.json").write_text(
                json.dumps(
                    {
                        "arm": "rq1_downstream_unit_atomic",
                        "size": 2048,
                        "k": k,
                        "limited": False,
                        "report": [row()],
                    }
                ),
                encoding="utf-8",
            )
        cells, _ = report.read_downstream(tmp_path)
        assert sorted(c.k for c in cells) == [5, 20]
        assert {(c.size, c.k) for c in cells} == {(2048, 5), (2048, 20)}

    def test_a_positional_cell_still_builds(self) -> None:
        """`k` is last and defaulted, so older constructions keep working."""
        cell = report.Cell("a", 1024, "s", "cas", 30, 45, 0, 200)
        assert cell.k is None


class TestTheCeilingIsAConditionParameter:
    """D95: the context ceiling is a third condition parameter beside budget and
    `k`. The `k=20` pass at 8,000 characters delivered about the `k=5` volume,
    and a pass with the ceiling raised must neither resume it nor print beside
    it as an identical-looking row."""

    def _downstream(self) -> Any:
        path = ROOT / "scripts" / "rq1_downstream.py"
        spec = importlib.util.spec_from_file_location("rq1_downstream_for_test", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_two_ceilings_have_two_checkpoints(self, tmp_path: Path) -> None:
        """Without the ceiling in the name, the new pass resumes the old one with
        every item already done and reports one condition as the other."""
        downstream = self._downstream()
        common = {"size": 2048, "k": 20}
        low = downstream.checkpoint_path(
            tmp_path, "arm", "h" * 64, context_characters=8000, **common
        )
        high = downstream.checkpoint_path(
            tmp_path, "arm", "h" * 64, context_characters=28000, **common
        )
        assert low != high

    def test_a_file_naming_no_ceiling_reads_as_the_legacy_one(self, tmp_path: Path) -> None:
        """Every pass before the field existed ran under 8,000 characters and says
        so in its manifest notes."""
        write(tmp_path, "unit_atomic", 2048, [row()], limited=False)
        cells, _ = report.read_downstream(tmp_path)
        assert {c.ceiling for c in cells} == {report.LEGACY_CEILING}

    def test_two_ceilings_at_one_budget_and_k_stay_apart(self, tmp_path: Path) -> None:
        for ceiling in (8000, 28000):
            run = tmp_path / "rq1_downstream_unit_atomic" / f"run-{ceiling}"
            run.mkdir(parents=True)
            (run / "correctness_downstream.json").write_text(
                json.dumps(
                    {
                        "arm": "rq1_downstream_unit_atomic",
                        "size": 2048,
                        "k": 20,
                        "context_characters": ceiling,
                        "limited": False,
                        "report": [row()],
                    }
                ),
                encoding="utf-8",
            )
        cells, _ = report.read_downstream(tmp_path)
        assert {(c.size, c.k, c.ceiling) for c in cells} == {(2048, 20, 8000), (2048, 20, 28000)}
