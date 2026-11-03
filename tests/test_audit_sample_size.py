"""The audit sample-size table. No measurement is invented here, and the tests
say what that means: sized at p=0.5 the answer is an upper bound, so it holds
whatever the agreement turns out to be.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "audit_sample_size.py"
    spec = importlib.util.spec_from_file_location("audit_sample_size", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sizes = _load()


class TestTheArithmetic:
    def test_the_textbook_case_is_reproduced(self) -> None:
        """1.96^2 * 0.25 / 0.05^2 = 384.16, rounded up. If this moves, the
        table moved with it."""
        assert sizes.sample_size(0.05, population=None, confidence=0.95, p=0.5) == 385

    def test_the_finite_population_correction_bites(self) -> None:
        """The audit samples *from* a scored set of known size, so the unbounded
        formula asks for more coding than the question needs."""
        unbounded = sizes.sample_size(0.05, population=None, confidence=0.95, p=0.5)
        corrected = sizes.sample_size(0.05, population=150, confidence=0.95, p=0.5)
        assert corrected < unbounded
        assert corrected <= 150

    def test_it_never_asks_for_more_items_than_exist(self) -> None:
        """An impossible precision converges on a census rather than exceeding
        one: the correction approaches N and the cap holds the rest."""
        for confidence in (0.90, 0.95, 0.99):
            asked = sizes.sample_size(0.001, population=150, confidence=confidence, p=0.5)
            assert 145 <= asked <= 150

    def test_the_default_proportion_is_the_worst_case(self) -> None:
        """p(1-p) is maximal at 0.5, so every other agreement needs fewer items:
        the table is an upper bound and needs no measurement to be honest."""
        worst = sizes.sample_size(0.10, population=312, confidence=0.95, p=0.5)
        for p in (0.1, 0.3, 0.7, 0.9):
            assert sizes.sample_size(0.10, population=312, confidence=0.95, p=p) <= worst
        assert sizes.WORST_CASE_PROPORTION == 0.5

    def test_a_narrower_interval_costs_more(self) -> None:
        wide = sizes.sample_size(0.15, population=312, confidence=0.95, p=0.5)
        narrow = sizes.sample_size(0.05, population=312, confidence=0.95, p=0.5)
        assert narrow > wide


class TestItRefusesWhatItCannotAnswer:
    @pytest.mark.parametrize("half_width", [0.0, 1.0, -0.1, 2.0])
    def test_a_half_width_outside_the_unit_interval_is_refused(self, half_width: float) -> None:
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            sizes.sample_size(half_width, population=None, confidence=0.95, p=0.5)

    def test_an_unrecorded_confidence_is_refused_rather_than_approximated(self) -> None:
        """The quantiles are a table of three values, not a normal CDF: an
        interpolated z would put a number nobody wrote into a sample size."""
        with pytest.raises(ValueError, match="no quantile recorded"):
            sizes.sample_size(0.1, population=None, confidence=0.975, p=0.5)
