"""`scripts/run_variability.py`: what changes between two runs of one arm."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


variability = _load("run_variability")
rq4 = _load("rq4_report")
mcnemar = _load("paired_tests").mcnemar_exact


def _line(item_id: str, stratum: str, cas: bool | None, judge: bool | None) -> str:
    return json.dumps(
        {
            "result": {"item_id": item_id, "stratum": stratum, "error": None},
            "records": [
                {"instrument": "cas", "correct": cas},
                {"instrument": "llm_judge", "correct": judge},
            ],
        }
    )


def _items(*lines: str) -> Any:
    return rq4.read_checkpoint(lines)


def _row(rows: list[dict[str, Any]], stratum: str, instrument: str) -> dict[str, Any]:
    return next(r for r in rows if r["stratum"] == stratum and r["instrument"] == instrument)


def test_a_verdict_that_flips_is_counted_in_its_direction() -> None:
    first = _items(
        _line("a", "fully_verifiable", True, True), _line("b", "fully_verifiable", False, True)
    )
    second = _items(
        _line("a", "fully_verifiable", False, True), _line("b", "fully_verifiable", True, True)
    )
    row = _row(variability.compare(rq4, mcnemar, first, second), "fully_verifiable", "cas")
    assert (row["both_decided"], row["changed"], row["only_first"], row["only_second"]) == (
        2,
        2,
        1,
        1,
    )


def test_an_item_undecided_in_either_run_is_not_compared() -> None:
    first = _items(_line("a", "fully_verifiable", True, None))
    second = _items(_line("a", "fully_verifiable", None, True))
    rows = variability.compare(rq4, mcnemar, first, second)
    assert _row(rows, "fully_verifiable", "cas")["both_decided"] == 0
    assert _row(rows, "fully_verifiable", "llm_judge")["both_decided"] == 0


def test_strata_are_kept_apart() -> None:
    first = _items(_line("a", "partially_verifiable", True, True))
    second = _items(_line("a", "partially_verifiable", False, True))
    rows = variability.compare(rq4, mcnemar, first, second)
    assert _row(rows, "fully_verifiable", "cas")["both_decided"] == 0
    assert _row(rows, "partially_verifiable", "cas")["changed"] == 1


def test_the_accuracies_are_the_report_readers() -> None:
    first = _items(
        _line("a", "fully_verifiable", True, True), _line("b", "fully_verifiable", False, None)
    )
    row = _row(variability.compare(rq4, mcnemar, first, first), "fully_verifiable", "cas")
    found = rq4.rate(first.values(), "fully_verifiable", "cas")
    assert (row["first_correct"], row["first_decided"]) == (found.correct, found.decided)
    assert row["changed"] == 0 and row["p"] == 1.0


def _solved(item_id: str, *statements: str) -> str:
    return json.dumps(
        {"result": {"item_id": item_id}, "steps": [{"statement": s} for s in statements]}
    )


def test_identical_solutions_are_counted_step_by_step() -> None:
    first = variability.solutions([_solved("a", "x", "y"), _solved("b", "x", "y")])
    second = variability.solutions([_solved("a", "x", "y"), _solved("b", "x", "z")])
    assert variability.identical(first, second) == {
        "solved_in_both": 2,
        "identical": 1,
        "same_first_step": 2,
    }


def test_an_item_with_no_steps_is_not_solved() -> None:
    assert variability.solutions([_solved("a")]) == {}
