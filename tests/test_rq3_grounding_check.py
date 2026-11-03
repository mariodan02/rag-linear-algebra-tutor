"""`scripts/rq3_grounding_check.py`: which numbers a claim carries that its context does not (D139)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent


def _load() -> Any:
    path = REPO / "scripts" / "rq3_grounding_check.py"
    spec = importlib.util.spec_from_file_location("rq3_grounding_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load()


def test_a_digit_inside_a_name_is_not_a_number() -> None:
    assert check.numbers("x2 + lambda_2 = 3") == {"3"}


def test_the_same_number_in_two_spellings_is_one() -> None:
    assert check.numbers("2.0 e 0.50 e 007") == {"2", "0.5", "7"}


def test_a_claim_is_read_without_its_kind_or_its_symbol_names() -> None:
    claim = {
        "kind": "rank",
        "field": "QQ",
        "symbols": [{"name": "k2", "type": "scalar"}],
        "matrix": [["1", "2"], ["2", "4"]],
        "integer": 1,
    }
    assert check.ungrounded(claim, "A = (1 2; 2 4), rango 1") == set()
    assert check.ungrounded(claim, "A ha rango 1") == {"2", "4"}
