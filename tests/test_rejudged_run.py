"""`scripts/rejudged_run.py`: the comparison its proof rests on (D136)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rejudged_run", REPO / "scripts" / "rejudged_run.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


run = _load()


def test_a_column_added_after_the_run_is_not_a_difference() -> None:
    disk = [{"item_id": "a", "judge_sound": "True"}]
    rebuilt = [{"item_id": "a", "judge_sound": "True", "judge_raw_reply": ""}]
    assert run.same(rebuilt, disk)


def test_a_changed_value_is_one() -> None:
    disk = [{"item_id": "a", "judge_sound": "True"}]
    assert not run.same([{"item_id": "a", "judge_sound": "False"}], disk)


def test_a_missing_row_is_one() -> None:
    disk = [{"item_id": "a"}, {"item_id": "b"}]
    assert not run.same([{"item_id": "a"}], disk)


def test_json_payloads_compare_whole() -> None:
    assert run.same({"report": [1]}, {"report": [1]})
    assert not run.same({"report": [1]}, {"report": [2]})
