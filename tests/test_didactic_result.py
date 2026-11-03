"""The filled didactic sheet, read back: refusals first, then the majority rule.

A rate over an unfinished coding would read as a result, so the reader refuses an
empty box, a value that is not 0 or 1, and a code the key does not know --- before
it counts anything. The majority rule is D123's: a tie is not a majority.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "didactic_result.py"
    spec = importlib.util.spec_from_file_location("didactic_result", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


result = _load()
RUBRIC = result.load_didactic_rubric(result.DEFAULT_RUBRIC, allow_draft=True)
STEP = [i.id for i in RUBRIC.indicators if i.scope.value == "step"]
SOLUTION = [i.id for i in RUBRIC.indicators if i.scope.value == "solution"]


def _sheet(
    tmp_path: Path, marks: dict[str, dict[str, list[str] | str]], arms: dict[str, str]
) -> Path:
    """`marks[code][indicator]` is a list of per-step values, or one value."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = []
    for code, by_indicator in marks.items():
        for indicator, value in by_indicator.items():
            if isinstance(value, list):
                rows += [
                    {
                        "blind_code": code,
                        "unit": f"passo {n}",
                        "indicator": indicator,
                        "value": v,
                        "note": "",
                    }
                    for n, v in enumerate(value, 1)
                ]
            else:
                rows.append(
                    {
                        "blind_code": code,
                        "unit": "soluzione",
                        "indicator": indicator,
                        "value": value,
                        "note": "",
                    }
                )
    with (tmp_path / "codifica_didattica.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=["blind_code", "unit", "indicator", "value", "note"])
        w.writeheader()
        w.writerows(rows)
    with (tmp_path / "chiave_didattica.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=["blind_code", "run_dir"])
        w.writeheader()
        w.writerows(
            {"blind_code": c, "run_dir": f"results/x/{a}/.checkpoint-h.jsonl"}
            for c, a in arms.items()
        )
    return tmp_path


def _full(step: list[str], solution: str) -> dict[str, list[str] | str]:
    return {**{i: list(step) for i in STEP}, **{i: solution for i in SOLUTION}}


def test_a_strict_majority_of_steps_and_a_tie_that_is_not_one() -> None:
    assert result.majority([1, 1, 0]) == 1
    assert result.majority([1, 0]) == 0
    assert result.majority([]) == 0


def test_rows_per_arm_and_indicator_with_their_denominators(tmp_path: Path) -> None:
    sheet = _sheet(
        tmp_path,
        {
            "S001": _full(["1", "1", "0"], "1"),
            "S002": _full(["1", "0"], "0"),
            "S003": _full(["0", "0", "0"], "1"),
        },
        {"S001": "control", "S002": "control", "S003": "loop"},
    )
    rows = result.score(result.read_marks(sheet), result.read_key(sheet), RUBRIC)
    by = {(r["arm"], r["indicator"]): r for r in rows}
    strategy = by[("control", "strategy")]
    # S001 has a majority (2 of 3), S002 a tie (1 of 2): one solution of two.
    assert (strategy["solutions_present"], strategy["solutions"]) == (1, 2)
    assert (strategy["steps_present"], strategy["steps"]) == (3, 5)
    reflection = by[("loop", "reflection")]
    assert (reflection["solutions_present"], reflection["solutions"], reflection["steps"]) == (
        1,
        1,
        0,
    )
    assert len(rows) == 2 * len(RUBRIC.indicators)


@pytest.mark.parametrize(
    ("value", "message"), [("", "empty boxes"), ("2", "not 0 or 1"), ("si", "not 0 or 1")]
)
def test_an_unfinished_or_malformed_coding_is_refused(
    tmp_path: Path, value: str, message: str
) -> None:
    marks = _full(["1", value], "1")
    sheet = _sheet(tmp_path, {"S001": marks}, {"S001": "control"})
    with pytest.raises(SystemExit, match=message):
        result.read_marks(sheet)


def test_a_code_the_key_does_not_know_is_refused(tmp_path: Path) -> None:
    sheet = _sheet(tmp_path, {"S001": _full(["1"], "1")}, {"S999": "control"})
    with pytest.raises(SystemExit, match="does not know"):
        result.score(result.read_marks(sheet), result.read_key(sheet), RUBRIC)


def test_within_coder_agreement_counts_the_boxes_coded_twice(tmp_path: Path) -> None:
    first = _sheet(tmp_path / "a", {"S001": _full(["1", "0"], "1")}, {"S001": "c"})
    second = _sheet(tmp_path / "b", {"S001": _full(["1", "1"], "1")}, {"S001": "c"})
    found = result.agreement(result.read_marks(first), result.read_marks(second))
    assert found["strategy"] == {"boxes": 2, "agree": 1, "share": 0.5}
    assert found["reflection"] == {"boxes": 1, "agree": 1, "share": 1.0}


def test_the_written_run_names_its_criterion_and_its_grid(tmp_path: Path) -> None:
    sheet = _sheet(tmp_path / "s", {"S001": _full(["1"], "1")}, {"S001": "control"})
    out = tmp_path / "out"
    assert result.main([str(sheet), "--out", str(out)]) == 0
    manifest = json.loads(next(out.glob("*/run_manifest.json")).read_text(encoding="utf-8"))
    assert manifest["config_snapshot"]["criterion"] == "D123"
    assert manifest["config_snapshot"]["rubric_provenance"] == "draft"


def test_the_thesis_table_comes_from_the_written_run(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "make_tables", REPO / "scripts" / "make_tables.py"
    )
    assert spec is not None and spec.loader is not None
    make_tables = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = make_tables
    spec.loader.exec_module(make_tables)
    sheet = _sheet(
        tmp_path / "s",
        {"S001": _full(["1", "1", "0"], "1"), "S002": _full(["0"], "0")},
        {"S001": "rq2_fixed_pipeline_control", "S002": "rq2_agentic_verify_regenerate"},
    )
    out = tmp_path / "out"
    assert result.main([str(sheet), "--out", str(out)]) == 0
    rows, run_id = make_tables.read_didactic(out)
    rendered = make_tables.didactic_table(rows, run_id)
    make_tables.check_preamble(rendered, "didactic.tex")
    strategy = next(line for line in rendered.splitlines() if line.startswith("process & strategy"))
    # Control: one solution of one, two steps of three. Loop: none of one, none of one.
    assert strategy.split(" & ")[3:7] == ["1.00", "0.67", "0.00", "0.00 \\\\"]
