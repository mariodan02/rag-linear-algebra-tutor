"""The joint-table script, and which legs it will and will not read.

The table itself is tested where the module and the LaTeX generator are. What
is worth pinning here is the leg routing --- because the leg that must be
refused, UGMathBench, is the one whose refusal is easiest to lose: it runs
without a validator by design (D22), so nothing errors when you ask for it. You
get zeros.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent

FIELDS = ("item_id", "stratum", "instrument", "correct", "derivation", "note")


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_agreement.py"
    spec = importlib.util.spec_from_file_location("rq3_agreement", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_dir(tmp_path: Path, leg: str) -> Path:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    with (run / f"correctness_{leg}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "item_id": "i1",
                "stratum": "fully_verifiable",
                "instrument": "cas",
                "correct": "True",
                "derivation": "refuted",
                "note": "",
            }
        )
        writer.writerow(
            {
                "item_id": "i1",
                "stratum": "fully_verifiable",
                "instrument": "llm_judge",
                "correct": "True",
                "derivation": "",
                "note": "",
            }
        )
    return run


class TestTheLegIsAParameter:
    def test_umath_is_read_from_its_own_file(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        """U-MATH is the leg that answers RQ3 (D22) and the script was hardwired
        to GAL, so its table could not be printed at all."""
        module = _load()
        assert module.main([str(_run_dir(tmp_path, "umath")), "--leg", "umath"]) == 0
        printed = capsys.readouterr().out
        assert "fully_verifiable" in printed
        assert "refuted derivations the judge called sound: 1 of 1" in printed

    def test_gal_remains_the_default(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        module = _load()
        assert module.main([str(_run_dir(tmp_path, "gal"))]) == 0
        assert "fully_verifiable" in capsys.readouterr().out

    def test_ugmath_is_not_a_choice(self, tmp_path: Path) -> None:
        """Refused by the parser, because the joint table is this script's only
        purpose. The guard that generalises lives in `make_tables`, on the data
        rather than on the leg name."""
        module = _load()
        with pytest.raises(SystemExit):
            module.main([str(tmp_path), "--leg", "ugmath"])

    def test_a_missing_leg_file_says_which_one(self, tmp_path: Path) -> None:
        module = _load()
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(SystemExit, match=r"correctness_umath\.csv"):
            module.main([str(empty), "--leg", "umath"])


class TestTheCheckpointStaysGalOnly:
    def test_asking_for_umath_from_a_checkpoint_is_refused(self) -> None:
        """Not an oversight. The GAL checkpoint carries the correctness records
        themselves; the U-MATH one carries results and claims, and its records
        are built at the end of the run from a curated stratification.
        Rebuilding them in a script would be a second place where a stratum gets
        assigned --- what D35 and D49 exist to prevent."""
        module = _load()
        with pytest.raises(SystemExit):
            module.main(["--checkpoint", "--leg", "umath"])
