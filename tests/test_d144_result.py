"""The four yes/no measures of D144, read as signed."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "d144_result.py"
    spec = importlib.util.spec_from_file_location("d144_result", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


d = _load()
KEY = {"S1": "a", "S2": "b", "S3": "c"}


def _mark(code: str, criterion: str, value: str) -> dict[str, str]:
    return {"blind_code": code, "criterion": criterion, "value": value}


def test_notation_leaves_matrices_out_and_an_undecided_rule_leaves_no_outcome() -> None:
    marks = [
        _mark("S1", d.MATRIX, "non_conforme"),
        _mark("S1", "rank_symbol", "conforme"),
        _mark("S2", "rank_symbol", "non_conforme"),
        _mark("S2", "vector_as_row_tuple", ""),
        _mark("S3", "vector_as_row_tuple", ""),
        _mark("S3", d.MATRIX, "conforme"),
    ]
    values, applicable, conforming = d.notation(KEY, marks)
    assert values == {"a": 1, "b": 0, "c": None}
    assert (applicable, conforming) == (2, 1)


def _inv(code: str, flag: str, note: str = "giudice LLM") -> dict[str, str]:
    return {"blind_code": code, "in_checklist": flag, "note": note}


def test_syllabus_plain_arithmetic_is_yes_and_an_unjudged_solution_has_no_outcome() -> None:
    rows = [
        _inv("S1", "1"),
        _inv("S1", "0"),
        _inv("S2", "", "nessuna invocazione"),
        _inv("S3", "", "indeciso: nessuna risposta valida"),
    ]
    values, invocations, without = d.syllabus(KEY, rows)
    assert values == {"a": 0, "b": 1, "c": None}
    assert (invocations, without) == (2, 1)


def test_didactic_is_a_strict_majority_of_the_judged_steps() -> None:
    majority = d._script("didactic_result").majority
    marks = [
        {"blind_code": "S1", "indicator": "strategy", "value": "1"},
        {"blind_code": "S1", "indicator": "strategy", "value": "0"},
        {"blind_code": "S2", "indicator": "strategy", "value": "1"},
        {"blind_code": "S2", "indicator": "clarity", "value": "0"},
    ]
    assert d.didactic(KEY, marks, majority) == {"a": 0, "b": 1, "c": None}


def test_method_not_comparable_is_no_outcome_and_the_checkpoint_names_the_config() -> None:
    found = {("a", "p", "x"): "same", ("b", "p", "x"): "not_comparable"}
    key = [
        {"item_id": "a", "pair": "p", "arm": "x", "run_dir": "dir1"},
        {"item_id": "b", "pair": "p", "arm": "x", "run_dir": "dir1"},
    ]
    assert d.method(found, key, {"dir1": "conf"}) == {"conf": {"a": 1, "b": None}}


def test_a_comparison_reads_only_items_decided_on_both_sides() -> None:
    left = {"a": 1, "b": 0, "c": None, "d": 1}
    right = {"a": 0, "b": 1, "c": 1}
    row = d.compare(left, right, d._script("paired_tests").mcnemar_exact)
    assert (row["both"], row["only_left"], row["only_right"]) == (2, 1, 1)
    assert d.compare(left, right, None)["p"] == ""
