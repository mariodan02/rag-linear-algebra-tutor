"""The didactic coding sheet: what the coder sees, and how the sample is drawn.

The property that matters most is a negative one: no verdict reaches the sheet.
The step rows a run writes carry the judge's verdict and rationale beside each
statement (D73), so the test plants a sentinel in exactly those columns and
asserts it never appears.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "didactic_sheet.py"
    spec = importlib.util.spec_from_file_location("didactic_sheet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sheet = _load()
RUBRIC = sheet.load_didactic_rubric(sheet.DEFAULT_RUBRIC, allow_draft=True)
VERDICT = "SENTINEL-VERDICT-MUST-NOT-APPEAR"


class TestTheSample:
    def test_equal_shares_with_the_remainder_where_the_cas_does_not_reach(self) -> None:
        available = {"fully_verifiable": 200, "partially_verifiable": 90, "not_verifiable": 20}
        assert sheet.allocate(available, 30) == {
            "partially_verifiable": 10,
            "not_verifiable": 10,
            "fully_verifiable": 10,
        }
        assert sheet.allocate(available, 31)["partially_verifiable"] == 11

    def test_a_small_stratum_gives_all_it_has_and_the_rest_moves_on(self) -> None:
        taken = sheet.allocate({"fully_verifiable": 50, "not_verifiable": 2}, 10)
        assert taken == {"not_verifiable": 2, "fully_verifiable": 8}

    def test_asking_for_more_than_there_is_is_refused(self) -> None:
        with pytest.raises(ValueError):
            sheet.allocate({"fully_verifiable": 3}, 4)
        with pytest.raises(ValueError):
            sheet.allocate({"fully_verifiable": 3}, 0)

    def test_the_sample_is_reproducible_from_the_seed_and_mixes_the_strata(self) -> None:
        by_stratum = {
            "fully_verifiable": [f"f{i}" for i in range(40)],
            "partially_verifiable": [f"p{i}" for i in range(40)],
        }
        first = sheet.select(by_stratum, 10, seed=7)
        assert first == sheet.select(by_stratum, 10, seed=7)
        assert first != sheet.select(by_stratum, 10, seed=8)
        assert Counter(i[0] for i in first) == {"f": 5, "p": 5}
        # Mixed, not stacked: a stacked sheet would show the coder the boundary.
        assert [i[0] for i in first] != sorted(i[0] for i in first)


class TestWhatTheCoderSees:
    def test_layout_noise_goes_and_the_mathematics_stays(self) -> None:
        tex = (
            "\\begin{problem}\n\\ \\ \\ \n\n\n\\smallskip\n\n"
            "\\noindent Dire se $\\infty ^{2}$ soluzioni,%\n"
            "\\left\\{ x_{1}+x_{2}=0 \\\\ \\right.\n\\end{problem}"
        )
        text = sheet.readable(tex)
        for gone in ("\\begin{problem}", "\\end{problem}", "\\smallskip", "\\noindent", "%"):
            assert gone not in text, gone
        assert "$\\infty ^{2}$" in text
        # A row break followed by a space is mathematics, not layout: whole, not
        # half. An earlier pattern ate one backslash of it and the test missed it.
        assert "x_{1}+x_{2}=0 \\\\ \\right." in text
        assert "\n\n\n" not in text

    def test_the_authoring_tools_duplicate_symbol_leaves_the_latex_a_compiler_reads(self) -> None:
        # Scientific Word writes the symbol twice; the coder must see it once,
        # and it must be the half that renders.
        tex = "In $\n%TCIMACRO{\\U{211d} }\n%BeginExpansion\n\\mathbb{R}\n%EndExpansion\n^{2}$"
        text = sheet.readable(tex)
        assert "TCIMACRO" not in text and "Expansion" not in text
        assert "\\mathbb{R}" in text

    def test_accented_prose_reads_as_prose(self) -> None:
        assert sheet.readable("$f$ \\`{e} iniettiva, perch\\'{e} ...") == (
            "$f$ è iniettiva, perché ..."
        )

    def test_the_block_shows_problem_and_numbered_steps(self) -> None:
        block = sheet.sheet_block("S001", "Calcolare det(A).", ["det(A) = 2.", "Fine."], RUBRIC)
        assert "## S001" in block and "1. det(A) = 2." in block and "2. Fine." in block
        assert "strategy" in block and "alternate_approaches" in block

    def test_one_box_per_step_indicator_per_step_and_one_per_solution_indicator(self) -> None:
        rows = sheet.code_rows("S001", 3, RUBRIC)
        assert len(rows) == 3 * 5 + 6
        assert {r["unit"] for r in rows} == {"passo 1", "passo 2", "passo 3", "soluzione"}
        assert all(r["value"] == "" for r in rows)


def _step_rows(item_id: str, attempts: int, n_steps: int) -> list[dict[str, str]]:
    return [
        {
            "attempt": str(attempt),
            "item_id": item_id,
            "step_index": str(step),
            "statement": f"{item_id} attempt {attempt} step {step}",
            "judge_sound": VERDICT,
            "judge_rationale": VERDICT,
        }
        for attempt in range(attempts)
        for step in range(n_steps)
    ]


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TestReadingARun:
    def test_an_agentic_run_gives_its_last_attempt(self, tmp_path: Path) -> None:
        _write(tmp_path / "steps_rq2.csv", _step_rows("gal-p001-a", 3, 2))
        steps, attempts = sheet.returned_steps(tmp_path)
        assert steps["gal-p001-a"] == ["gal-p001-a attempt 2 step 0", "gal-p001-a attempt 2 step 1"]
        assert attempts["gal-p001-a"] == "2"

    def test_a_single_pass_checkpoint_gives_its_one_solution(self, tmp_path: Path) -> None:
        """The RQ2 control writes no steps CSV: its checkpoint is where the text is."""
        path = tmp_path / ".checkpoint-x.jsonl"
        row = {
            "result": {"item_id": "gal-p001-a"},
            "steps": [
                {"step_index": 1, "statement": "second", "judge_rationale": VERDICT},
                {"step_index": 0, "statement": "first", "judge_rationale": VERDICT},
            ],
        }
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        steps, attempts = sheet.returned_steps(path)
        assert steps == {"gal-p001-a": ["first", "second"]} and attempts == {"gal-p001-a": "0"}

    def test_an_agentic_checkpoint_gives_its_last_attempt(self, tmp_path: Path) -> None:
        path = tmp_path / ".checkpoint-y.jsonl"
        row = {
            "item_id": "gal-p001-a",
            "steps": [
                [{"step_index": 0, "statement": "old"}],
                [{"step_index": 0, "statement": "new"}, {"step_index": 1, "statement": "end"}],
            ],
        }
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        steps, attempts = sheet.returned_steps(path)
        assert steps == {"gal-p001-a": ["new", "end"]} and attempts == {"gal-p001-a": "1"}

    def test_a_checkpoint_needs_an_explicit_seed(self, tmp_path: Path) -> None:
        path = tmp_path / ".checkpoint-z.jsonl"
        path.write_text("", encoding="utf-8")
        with pytest.raises(SystemExit):
            sheet._seed([path], None)

    def test_a_run_without_step_rows_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            sheet.returned_steps(tmp_path)


@pytest.mark.skipif(
    not (REPO / "eval_sets" / "gal" / "problems").is_dir(),
    reason="the exercise texts are derived; build them with scripts/build_gal_evalset.py",
)
class TestTheWholeSheet:
    def _run(self, tmp_path: Path, name: str = "run") -> Path:
        run = tmp_path / name
        run.mkdir()
        items = [f"gal-p00{i}-a" for i in range(1, 4)]
        _write(run / "steps_rq2.csv", [r for i in items for r in _step_rows(i, 2, 3)])
        (run / "run_manifest.json").write_text(json.dumps({"seeds": {"seed": 0}}))
        return run

    def test_no_verdict_reaches_the_sheet_or_the_boxes(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        assert sheet.main([str(self._run(tmp_path)), "--out", str(out), "--n", "2"]) == 0
        for name in ("scheda_didattica.md", "codifica_didattica.csv"):
            assert VERDICT not in (out / name).read_text(encoding="utf-8"), name
        key = list(csv.DictReader((out / "chiave_didattica.csv").open(encoding="utf-8")))
        assert len(key) == 2 and {k["attempt"] for k in key} == {"1"}
        assert {k["rubric_provenance"] for k in key} == {"draft"}

    def test_several_arms_give_the_same_items_mixed_and_unlabelled(self, tmp_path: Path) -> None:
        """§3: the coder must not know which arm wrote a solution."""
        arms = [self._run(tmp_path, name) for name in ("arm-control", "arm-loop")]
        out = tmp_path / "out"
        assert sheet.main([*map(str, arms), "--out", str(out), "--n", "2"]) == 0
        text = (out / "scheda_didattica.md").read_text(encoding="utf-8")
        assert "arm-control" not in text and "arm-loop" not in text
        key = list(csv.DictReader((out / "chiave_didattica.csv").open(encoding="utf-8")))
        assert len(key) == 4
        by_arm: dict[str, set[str]] = {}
        for row in key:
            by_arm.setdefault(row["run_dir"], set()).add(row["item_id"])
        assert len(by_arm) == 2 and len(set(map(frozenset, by_arm.values()))) == 1

    def test_a_versioned_destination_is_refused(self, tmp_path: Path) -> None:
        from linalg_rag.safety import CorpusLeakError

        with pytest.raises(CorpusLeakError):
            sheet.main([str(self._run(tmp_path)), "--out", str(REPO / "docs"), "--n", "1"])
