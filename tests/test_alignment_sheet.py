"""The two alignment coding sheets: which passages a coder sees, and whose.

The property this file exists for is the pairing. Two arms solve the same items,
so a groundedness sheet keyed by item alone would show one arm's retrieved
passages beside the other arm's solution --- and the coder, blind by design,
could not notice. Every context here is keyed by (arm, item), and one test plants
two arms' contexts on one item to hold it.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "alignment_sheet.py"
    spec = importlib.util.spec_from_file_location("alignment_sheet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


align = _load()
RUBRIC = align.load_notation_rubric(align.DEFAULT_RUBRIC)


class TestWhereTheContextComesFrom:
    def test_a_loop_checkpoint_carries_the_ids_itself_over_every_pass(self, tmp_path: Path) -> None:
        # A rewrite keeps what the earlier pass admitted, so the material the
        # solution rests on is the union, and a chunk seen twice is one chunk.
        checkpoint = tmp_path / ".checkpoint-abc.jsonl"
        checkpoint.write_text(
            json.dumps(
                {
                    "item_id": "gal-p001-a",
                    "trajectory": [
                        {"context_chunk_ids": ["book:00001", "book:00002"]},
                        {"context_chunk_ids": ["book:00002", "book:00009"]},
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        assert align.checkpoint_context(checkpoint) == {
            "gal-p001-a": ["book:00001", "book:00002", "book:00009"]
        }

    def test_a_run_that_retrieved_nothing_is_absent_rather_than_empty(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / ".checkpoint-abc.jsonl"
        checkpoint.write_text(json.dumps({"item_id": "gal-p001-a", "trajectory": []}) + "\n")
        assert align.checkpoint_context(checkpoint) == {}

    def test_the_declared_file_names_its_arm_and_a_path_without_one_is_refused(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "retrieval_context.json"
        path.write_text(json.dumps([{"item_id": "gal-p001-a", "chunk_ids": ["book:00003"]}]))
        assert align.declared_context([f"control={path}"]) == {
            "control": {"gal-p001-a": ["book:00003"]}
        }
        with pytest.raises(SystemExit):
            align.declared_context([str(path)])

    def test_the_arm_is_the_directory_the_run_lives_in(self) -> None:
        assert align.arm_of("results/rq1_downstream/control_arm/.checkpoint-x.jsonl") == (
            "control_arm"
        )


class TestWhatTheCoderSees:
    def test_the_block_shows_the_passages_and_never_a_verdict_or_an_arm(self) -> None:
        block = align.block(
            "S001",
            "Calcolare det(A).",
            ["det(A) = 2."],
            RUBRIC,
            ["Il determinante di una matrice 2x2 e' ad - bc."],
        )
        assert "## S001" in block and "1. det(A) = 2." in block
        assert "ad - bc" in block and "brano 1" in block
        for leaked in ("VERIFIED", "REFUTED", "control", "agent", "rq2"):
            assert leaked not in block, leaked

    def test_without_passages_the_block_shows_no_empty_section(self) -> None:
        block = align.block("S001", "Calcolare det(A).", ["det(A) = 2."], RUBRIC)
        assert "brano" not in block and "aveva davanti" not in block

    def test_one_notation_row_per_convention_and_one_groundedness_row_per_step(self) -> None:
        notation = align.notation_rows("S001", RUBRIC)
        assert len(notation) == len(RUBRIC.conventions)
        assert {row["value"] for row in notation} == {""}
        grounded = align.groundedness_rows("S001", 3)
        assert [row["unit"] for row in grounded] == ["passo 1", "passo 2", "passo 3"]


class TestTheSheetItWrites:
    def _key(self, tmp_path: Path) -> Path:
        path = tmp_path / "chiave_didattica.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(align.KEY_COLUMNS))
            writer.writeheader()
            for position, (code, arm) in enumerate([("S001", "left"), ("S002", "right")], 1):
                writer.writerow(
                    {
                        "blind_code": code,
                        "presentation_position": position,
                        "item_id": "gal-p001-a",
                        "stratum": "fully_verifiable",
                        "run_dir": f"results/x/{arm}/.checkpoint-a.jsonl",
                        "n_steps": 1,
                    }
                )
        return path

    def test_two_arms_on_one_item_do_not_share_their_retrieved_passages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        key = align.read_key(self._key(tmp_path))
        context = {
            "left": {"gal-p001-a": ["book:00001"]},
            "right": {"gal-p001-a": ["book:00002"]},
        }
        texts = {"book:00001": "il brano di sinistra", "book:00002": "il brano di destra"}
        blocks = [
            align.block(
                row["blind_code"],
                "Calcolare det(A).",
                ["det(A) = 2."],
                RUBRIC,
                [texts[c] for c in context[align.arm_of(row["run_dir"])][row["item_id"]]],
            )
            for row in key
        ]
        assert "di sinistra" in blocks[0] and "di destra" not in blocks[0]
        assert "di destra" in blocks[1] and "di sinistra" not in blocks[1]

    def test_the_key_is_read_in_the_order_the_coder_meets_the_solutions(
        self, tmp_path: Path
    ) -> None:
        rows = align.read_key(self._key(tmp_path))
        assert [row["blind_code"] for row in rows] == ["S001", "S002"]

    def test_a_key_that_does_not_exist_is_refused_rather_than_read_as_empty(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(SystemExit):
            align.read_key(tmp_path / "nothing.csv")


class TestItDoesNotDestroyACoding:
    def test_a_sheet_with_marks_in_it_is_not_written_over(self, tmp_path: Path) -> None:
        # The groundedness half is generated a second time, when the control
        # arm's ids come off the cluster.
        path = tmp_path / "codifica_notazione.csv"
        rows = [{"blind_code": "S001", "unit": "soluzione", "criterion": "kernel_symbol"}]
        align._write_csv(
            path, [row | {"value": "", "note": ""} for row in rows], align.CODE_COLUMNS
        )
        align._write_csv(
            path, [row | {"value": "", "note": ""} for row in rows], align.CODE_COLUMNS
        )
        align._write_csv(
            path, [row | {"value": "conforme", "note": ""} for row in rows], align.CODE_COLUMNS
        )
        with pytest.raises(SystemExit):
            align._write_csv(
                path, [row | {"value": "", "note": ""} for row in rows], align.CODE_COLUMNS
            )


class TestThePassagesAsTheCoderReadsThem:
    """The book's own apparatus goes; its mathematics does not.

    The one that matters is the second test. The first version of this cleanup
    dropped every `\\begin{...}`, which took `equation*` and `array` with it ---
    and those are what tells a renderer that a formula is a formula, so the
    passages went back to showing their source.
    """

    def test_layout_and_apparatus_go(self) -> None:
        text = align.passage_text(
            "\\hrulefill \\index{Retta!Equazione}\\label{prop 49}\n"
            "\\textbf{RICHIAMI} \\begin{proposition} Due rette. \\end{proposition}"
        )
        for gone in ("\\hrulefill", "\\index", "\\label", "\\textbf", "\\begin{proposition}"):
            assert gone not in text, gone
        assert "RICHIAMI" in text and "Due rette." in text
        # The kind of statement stays: a coder must know whether what they are
        # reading is a definition or an algorithm.
        assert "Proposizione." in text

    def test_the_mathematics_environments_survive_untouched(self) -> None:
        raw = "\\begin{equation*}\\begin{array}{l}x=1\\\\y=2\\end{array}\\end{equation*}"
        assert align.passage_text(raw) == raw

    def test_a_figure_goes_with_all_of_its_groups(self) -> None:
        text = align.passage_text(
            "Prima. \\FRAME{dtbpF}{3.5in}{3.0in}{0pt}{}{}{retta.tif}"
            '{\\special{language "Sci";width 3.5in}} Dopo.'
        )
        assert text == "Prima. [figura] Dopo."

    def test_a_command_the_chunk_cut_in_half_does_not_leak(self) -> None:
        # A chunk boundary can fall inside a command; what follows is not text.
        assert align.passage_text("Testo.\n\\index{Proposizione!Ortogonalit") == "Testo."

    def test_a_cross_reference_becomes_an_ellipsis_rather_than_a_number(self) -> None:
        # There is no compiled book here, so "Prop. 24" would be a number nobody
        # computed --- the failure this repository exists to avoid.
        text = align.passage_text("(Prop. \\ref{prop 24}, pag. \\pageref{prop 24})")
        assert text == "(Prop. …, pag. …)"

    def test_list_items_become_bullets(self) -> None:
        text = align.passage_text("\\begin{enumerate}\\item primo \\item secondo\\end{enumerate}")
        assert "•  primo" in text and "•  secondo" in text


class TestAChunkCutInsideAFormula:
    """A chunk is a slice of the book, and the cut can fall inside `$t$`.

    Counting the dollars of the chunk alone cannot see it: a chunk cut inside a
    formula at both ends carries two unpaired dollars, an even number. The phase is
    read off the whole book at the cut, which is what these tests hold.
    """

    BOOK = "Siano $t$ ed $s$ i parametri, e $x=1$."

    def test_the_phase_is_read_off_the_whole_book(self) -> None:
        inside = align.math_phase(self.BOOK)
        assert inside(self.BOOK.index("t$")) is True  # inside $t$
        assert inside(self.BOOK.index(" ed")) is False  # between formulas
        assert inside(self.BOOK.index("x=1")) is True

    def test_a_cut_at_both_ends_is_reopened_and_closed(self) -> None:
        start, end = self.BOOK.index("t$"), self.BOOK.index("=1$")
        chunk = self.BOOK[start:end]  # "t$ ed $s$ i parametri, e $x"
        inside = align.math_phase(self.BOOK)
        fixed = align.rephase(chunk, inside(start), inside(end))
        assert fixed == "$" + chunk + "$"
        # Balanced now, and in phase: every formula opens where it did in the book.
        assert fixed.count("$") % 2 == 0

    def test_a_chunk_cut_between_formulas_is_left_alone(self) -> None:
        start, end = self.BOOK.index(" ed"), self.BOOK.index(" i parametri")
        chunk = self.BOOK[start:end]
        inside = align.math_phase(self.BOOK)
        assert align.rephase(chunk, inside(start), inside(end)) == chunk

    def test_an_escaped_dollar_is_not_a_delimiter(self) -> None:
        book = "Costa \\$5, e $y$."
        assert align.math_phase(book)(book.index("5")) is False
