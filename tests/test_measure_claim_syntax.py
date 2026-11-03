"""The measurement script's refusals.

Only the refusals are tested here, and deliberately so. What the script *measures*
is checked by running it; what matters in a test is that it declines to produce a
number when it cannot honestly produce one --- both refusals exist because the
first version of the script produced a plausible-looking result set instead.

Loaded by path because `scripts/` is not a package: it holds entry points, and
making it importable would invite pipeline code to depend on one.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "scripts" / "measure_claim_syntax.py"
    spec = importlib.util.spec_from_file_location("measure_claim_syntax", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


measure_claim_syntax = _load()


class TestStaleExportIsRefused:
    """A count taken through a workaround for a known-broken input is not
    reproducible by anyone, so the script refuses rather than working around it."""

    def write_csv(self, directory: Path, answer_column: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "ugmath_linear_algebra_test.csv").write_text(
            f'id,answer_v1,answer_type_v1,answer_v2,answer_v3\ni1,"{answer_column}","[""NV""]",,\n',
            encoding="utf-8",
        )

    def test_the_numpy_repr_export_raises_with_the_fix_named(self, tmp_path: Path) -> None:
        self.write_csv(tmp_path, "['=' '-6']")
        with pytest.raises(measure_claim_syntax.StaleExportError, match="--force"):
            measure_claim_syntax.harvest_ugmath(tmp_path)

    def test_the_json_export_is_read(self, tmp_path: Path) -> None:
        self.write_csv(tmp_path, json.dumps(["-6", "35/2"]).replace('"', '""'))
        spans, stats = measure_claim_syntax.harvest_ugmath(tmp_path)
        assert [s.text for s in spans] == ["-6", "35/2"]
        assert stats["elements"] == 2
        assert stats["multi_element"] == 1


class TestBackendsAreSmokeTested:
    """Importing the parser succeeds without its runtime, so a sweep run without
    antlr or lark records every span as unparsed --- a full result set of zeros
    that reads exactly like a parser which could not read anything."""

    def test_a_backend_that_cannot_parse_is_reported_not_swept(self) -> None:
        available, missing = measure_claim_syntax.working_backends(["not_a_backend"])
        assert available == []
        assert "not_a_backend" in missing

    def test_the_smoke_test_uses_an_expression_that_must_parse(self) -> None:
        """If `x + 1` failed on a working backend the check would reject it, so
        the probe has to be something no LaTeX parser can refuse."""
        available, _ = measure_claim_syntax.working_backends(["antlr", "lark"])
        for backend in available:
            outcome = measure_claim_syntax.parse_outcome("x + 1", backend)
            assert outcome["status"] == "ok"


class TestDetectorLimitsTravelWithTheCounts:
    def test_the_limits_are_stated_and_name_the_blind_spot(self) -> None:
        limits = measure_claim_syntax.DETECTOR_LIMITS
        assert "never LaTeX" in limits
        assert "lower bound" in limits

    def test_an_operator_read_as_symbols_is_flagged(self) -> None:
        signals = measure_claim_syntax.danger_signals(r"\det A", "Mul(Symbol('A'), Symbol('det'))")
        assert "operator_as_symbol" in signals

    def test_a_collapsed_relation_is_flagged(self) -> None:
        assert "relation_collapsed" in measure_claim_syntax.danger_signals(r"AB \neq BA", "False")

    def test_a_lost_matrix_is_flagged(self) -> None:
        assert "matrix_lost" in measure_claim_syntax.danger_signals(
            r"\begin{pmatrix} 1 & 2 \end{pmatrix}", "Symbol('x')"
        )

    def test_a_clean_parse_raises_no_signal(self) -> None:
        assert measure_claim_syntax.danger_signals("x + 1", "Add(Symbol('x'), Integer(1))") == []
