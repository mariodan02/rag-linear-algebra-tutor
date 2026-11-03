"""The didactic judge of D129: the rubric's own words, and no vote from a malformed reply."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import yaml

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "didactic_judge.py"
    spec = importlib.util.spec_from_file_location("didactic_judge", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


j = _load()
RUBRIC = yaml.safe_load((REPO / "eval_sets/didactic/rubric.yaml").read_text(encoding="utf-8"))


def test_the_grid_is_the_rubric_with_five_step_and_six_solution_indicators() -> None:
    text, per_step, per_sol = j.grid(RUBRIC)
    assert len(per_step) == 5 and len(per_sol) == 6
    for item in RUBRIC["indicators"]:
        assert " ".join(item["definition"].split()) in text


def _reply(n: int) -> dict:
    _, per_step, per_sol = j.grid(RUBRIC)
    return {
        "steps": [{"step": i, **{k: 1 for k in per_step}} for i in range(1, n + 1)],
        "solution": {k: 0 for k in per_sol},
    }


def test_a_complete_reply_is_valid() -> None:
    _, per_step, per_sol = j.grid(RUBRIC)
    assert j.valid(_reply(3), 3, per_step, per_sol)


def test_a_reply_with_a_missing_step_or_a_value_that_is_not_0_or_1_is_refused() -> None:
    _, per_step, per_sol = j.grid(RUBRIC)
    assert not j.valid(_reply(2), 3, per_step, per_sol)
    bad = _reply(3)
    bad["steps"][1]["clarity"] = "yes"
    assert not j.valid(bad, 3, per_step, per_sol)
    bad = _reply(3)
    del bad["solution"]["reflection"]
    assert not j.valid(bad, 3, per_step, per_sol)


def test_the_sheet_is_filled_box_by_box_and_an_unanswered_solution_stays_empty() -> None:
    rows = [
        {"blind_code": "S001", "unit": "passo 2", "indicator": "clarity", "value": "", "note": ""},
        {
            "blind_code": "S001",
            "unit": "soluzione",
            "indicator": "reflection",
            "value": "",
            "note": "",
        },
        {"blind_code": "S002", "unit": "passo 1", "indicator": "clarity", "value": "", "note": ""},
    ]
    filled = j.fill(rows, {"S001": _reply(2), "S002": None})
    assert [r["value"] for r in filled] == ["1", "0", ""]
    assert filled[2]["note"].startswith("indeciso")


def test_steps_are_read_from_the_didactic_sheet() -> None:
    sheet = (
        "# h\n\n## S001\n\n**Problema**\n\nTesto.\n\n**Soluzione**\n\n1. Uno\ndue.\n2. Tre.\n\n"
        "*Per ogni passo:* specificity\n"
    )
    assert j.blocks(sheet) == {"S001": ("Testo.", ["Uno due.", "Tre."])}
