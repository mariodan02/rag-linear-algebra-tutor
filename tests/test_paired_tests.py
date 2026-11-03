"""`scripts/paired_tests.py`: the exact McNemar p-value the chapters quote."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "paired_tests", REPO / "scripts" / "paired_tests.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


paired = _load()


def test_no_discordant_pair_is_no_evidence() -> None:
    assert paired.mcnemar_exact(0, 0) == 1.0


def test_an_even_split_is_no_evidence() -> None:
    assert paired.mcnemar_exact(5, 5) == 1.0


def test_ten_to_none_is_the_binomial_tail_doubled() -> None:
    assert paired.mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)


def test_it_is_symmetric() -> None:
    assert paired.mcnemar_exact(13, 32) == paired.mcnemar_exact(32, 13)


def test_it_never_exceeds_one() -> None:
    assert paired.mcnemar_exact(4, 5) <= 1.0
