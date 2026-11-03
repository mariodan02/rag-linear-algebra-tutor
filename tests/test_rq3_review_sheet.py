"""The instructor's copy of the 44 claim blocks: blank, and readable.

The first property is the one the review exists for. The copy is built from the
author's FILLED sheet, so a script that forgot to blank it would hand the
reviewer the answers to confirm instead of a sheet to code --- and the agreement
figure computed afterwards would measure deference, not agreement.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_review_sheet.py"
    spec = importlib.util.spec_from_file_location("rq3_review_sheet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


review = _load()

FILLED = """## C0001

**Problema**

Data la conica $\\gamma$.

**Il passo**

Scrivere la conica in forma matriciale.

**L'asserzione formalizzata da quel passo**

```
tipo: conic_canonical_form
coefficients: ["2", "1", "2", "0", "-2", "2"]
```

- [ ] l'asserzione e' vera
- [ ] l'asserzione e' falsa
- [x] il passo non afferma questo (la formalizzazione ha perso qualcosa)
- [ ] non so decidere

note: Tautologia, X = X.
"""


class TestTheCopyIsBlank:
    def test_the_authors_mark_and_note_do_not_reach_the_copy(self) -> None:
        blank = review.blank(FILLED)
        assert "[x]" not in blank and "Tautologia" not in blank
        assert blank.count("- [ ]") == 4

    def test_the_rendered_page_carries_none_of_it_either(self) -> None:
        code, text = review.blocks(FILLED)[0]
        text = review.blank(text)
        kind, claim = review.claim_of(text)
        page = review.render(
            [
                (
                    code,
                    review.section(text, "Problema"),
                    review.section(text, "Il passo"),
                    kind,
                    claim,
                    "Libro degli esercizi, capitolo «Coniche», 1º problema svolto, quesito a)",
                    [],
                )
            ],
            "",
        )
        assert "Tautologia" not in page and "[x]" not in page
        assert "C0001" in page and "conic_canonical_form" in page


class TestItIsReadable:
    def test_every_kind_in_the_page_has_its_legend_or_the_page_is_refused(self) -> None:
        # A reviewer who meets `linear_map_matrix` with no explanation guesses
        # what the fields mean, and codes the guess.
        with pytest.raises(SystemExit, match="legenda"):
            review.render([("C0001", "p", "s", "a_kind_nobody_explained", "tipo: x", "", [])], "")

    def test_the_books_old_eqnarray_is_rewritten_for_the_renderer(self) -> None:
        out = review.displayable("\\begin{eqnarray*}a &=& b\\end{eqnarray*}")
        assert "eqnarray" not in out and "\\begin{aligned}" in out

    def test_a_label_inside_a_formula_is_dropped(self) -> None:
        assert "\\label" not in review.displayable("$x \\label{eq 1}$")

    def test_the_page_never_loads_anything_from_a_network(self) -> None:
        page = review.render([("C0001", "p", "s", "rank", "tipo: rank", "", [])], "")
        assert "https:" not in page and "http:" not in page


KEY = [
    {"blind_code": f"C{n:04d}", "item_id": "gal-p001-a", "selection_reason": reason}
    for n, reason in enumerate(["sospetto"] * 26 + ["controllo"] * 10 + ["discordanza"] * 8, 1)
]


class TestTheSubsample:
    """Forty-four blocks are too many to ask of someone who teaches the course."""

    def test_asking_for_all_of_them_needs_no_draw(self) -> None:
        assert review.choose(KEY, None, 1) == [row["blind_code"] for row in KEY]
        assert len(review.choose(KEY, 99, 1)) == len(KEY)

    def test_the_draw_keeps_the_mix_of_reasons(self) -> None:
        # A subset of only the suspicious cases would be a different sheet: the
        # controls are what make it blind.
        reason = {row["blind_code"]: row["selection_reason"] for row in KEY}
        drawn = review.choose(KEY, 15, seed=20260921)
        assert len(drawn) == 15
        assert set(reason[code] for code in drawn) == {"sospetto", "controllo", "discordanza"}

    def test_the_same_seed_draws_the_same_blocks(self) -> None:
        assert review.choose(KEY, 15, 7) == review.choose(KEY, 15, 7)
        assert review.choose(KEY, 15, 7) != review.choose(KEY, 15, 8)

    def test_the_order_does_not_group_by_reason(self) -> None:
        reason = {row["blind_code"]: row["selection_reason"] for row in KEY}
        drawn = [reason[code] for code in review.choose(KEY, 20, 3)]
        assert drawn != sorted(drawn)

    def test_asking_for_nothing_is_refused(self) -> None:
        with pytest.raises(SystemExit):
            review.choose(KEY, 0, 1)


class TestExcludingABlock:
    """A block can be withdrawn after the draw --- and only after it.

    The one this was written for asserted `A = A`, a form the verifier now
    refuses at construction: true whatever the step did, so no answer to it
    measures anything. Withdrawing it before the draw would have been a
    different sheet altogether.
    """

    def test_the_other_blocks_are_the_ones_the_seed_drew(self) -> None:
        drawn = review.choose(KEY, 15, 20260921)
        kept, excluded = review.draw(KEY, 15, 20260921, [drawn[3]])
        assert excluded == {drawn[3]}
        assert kept == [code for code in drawn if code != drawn[3]]

    def test_removing_it_from_the_key_first_would_have_moved_the_others(self) -> None:
        # Why the order is fixed: the quotas are computed on the key, so a key
        # short of one block draws a different fifteen.
        drawn = review.choose(KEY, 15, 20260921)
        shorter = [row for row in KEY if row["blind_code"] != drawn[3]]
        assert review.choose(shorter, 15, 20260921) != [c for c in drawn if c != drawn[3]]

    def test_a_block_the_draw_never_picked_is_refused(self) -> None:
        # Naming a code that is not there means the sheet is not the one the
        # command thinks it is: better a refusal than a silent no-op.
        drawn = review.choose(KEY, 15, 20260921)
        missing = next(row["blind_code"] for row in KEY if row["blind_code"] not in drawn)
        with pytest.raises(SystemExit):
            review.draw(KEY, 15, 20260921, [missing])

    def test_excluding_nothing_changes_nothing(self) -> None:
        kept, excluded = review.draw(KEY, 15, 20260921, [])
        assert kept == review.choose(KEY, 15, 20260921)
        assert excluded == set()


class TestWhereTheExerciseComesFrom:
    def test_the_line_names_chapter_position_and_sub_question(self) -> None:
        positions = {"gal-p073": "Libro degli esercizi, capitolo «Coniche», 10º problema svolto"}
        assert review.provenance("gal-p073-b", positions) == (
            "Libro degli esercizi, capitolo «Coniche», 10º problema svolto, quesito b)"
        )

    def test_an_item_the_book_map_does_not_know_says_nothing_rather_than_guessing(self) -> None:
        assert review.provenance("gal-p999-a", {}) == ""


class TestTheKeyStaysOutOfTheSheet:
    def test_the_cas_verdict_and_the_reason_are_refused(self) -> None:
        # Both sit one column away in the key, and both would tell the reviewer
        # what is expected of her.
        with pytest.raises(SystemExit, match="cieco"):
            review.check_blind("<p>il CAS aveva REFUTED questa asserzione</p>")
        with pytest.raises(SystemExit):
            review.check_blind("<p>blocco scelto come controllo sorteggiato</p>")

    def test_the_key_is_read_for_where_a_block_is_never_for_how_it_went(self) -> None:
        # Which item, which step, which run: where to find the solution. Never the
        # CAS outcome, which would tell the reviewer what is expected of her.
        assert review.KEY_COLUMNS == (
            "blind_code",
            "item_id",
            "selection_reason",
            "step_index",
            "run_dir",
        )
        assert "cas_outcome" not in review.KEY_COLUMNS

    def test_the_steps_file_is_read_for_the_text_never_for_the_judge(self) -> None:
        # The same file carries the validator's verdict on every step.
        assert review.STEP_COLUMNS == ("item_id", "step_index", "statement")


class TestThePreviousSteps:
    """Four blocks of fourteen could not be judged without them: the matrices and
    vectors an assertion uses are written in the steps before the one it comes from."""

    STEPS: ClassVar[dict[str, dict[int, str]]] = {
        "gal-p001-a": {0: "Sia A = [[1,2],[3,4]].", 1: "det(A) = -2."}
    }

    def test_the_steps_before_the_one_examined_are_shown_in_order(self) -> None:
        assert review.previous_steps(self.STEPS, "gal-p001-a", 1, "det(A) = -2.") == [
            "Sia A = [[1,2],[3,4]]."
        ]

    def test_the_first_step_has_nothing_before_it(self) -> None:
        assert review.previous_steps(self.STEPS, "gal-p001-a", 0, "Sia A = [[1,2],[3,4]].") == []

    def test_a_step_that_does_not_match_the_solution_is_refused(self) -> None:
        # Otherwise the context shown could be another solution's.
        with pytest.raises(SystemExit, match="non coincide"):
            review.previous_steps(self.STEPS, "gal-p001-a", 1, "rank(A) = 2.")

    def test_a_missing_step_is_refused(self) -> None:
        with pytest.raises(SystemExit):
            review.previous_steps(self.STEPS, "gal-p001-a", 5, "x")

    def test_they_reach_the_page_numbered_and_the_examined_step_is_named(self) -> None:
        page = review.render(
            [("C0001", "p", "det(A) = -2.", "rank", "tipo: rank", "", ["Sia A = [[1,2],[3,4]]."])],
            "",
        )
        assert "Sia A = $\\begin{pmatrix}1 & 2 \\\\ 3 & 4\\end{pmatrix}$." in page
        assert "passo 2" in page


class TestTheStepsAreLaidOutNotRewritten:
    """Readable layout, the same words: what the reviewer judges is the step."""

    def test_matrices_superscripts_and_chains(self) -> None:
        out = review.step_html("det(A-λI)=0 → -λ^3 + λ^2 = 0; x = 2*y => y = 1")
        assert "λ³" in out and "λ²" in out and "2·y" in out
        assert "P⁻¹" in review.step_html("P^{-1}") and "A⁻¹" in review.step_html("A^(-1)")
        assert out.count("<br>") == 3

    def test_no_word_is_added_or_dropped(self) -> None:
        import re

        text = "Per k=1: risolvere (A - I)v=0 → matrice [[1,1],[0,1]] → soluzioni: v = t(1,0)"

        def words(t: str) -> list[str]:
            return re.findall(r"[A-Za-z]+", t)

        out = re.sub(r"<[^>]+>|&emsp;|\\\\[a-z]+|\\{[a-z]+\\}", " ", review.step_html(text))
        assert [w for w in words(out) if w not in ("begin", "end", "pmatrix")] == words(text)

    def test_the_judges_columns_never_reach_the_steps(self, tmp_path: Path) -> None:
        path = tmp_path / "steps_gal.csv"
        path.write_text(
            "item_id,step_index,is_final,statement,n_claims,judge_is_sound,judge_rationale\n"
            "gal-p001-a,0,False,Sia A.,0,False,SENTINELLA-DEL-GIUDICE\n",
            encoding="utf-8",
        )
        steps = review.read_steps(path)
        assert steps == {"gal-p001-a": {0: "Sia A."}}


class TestTheTwoQuestions:
    """Every block asks the two questions in order, and each ends on one letter (D125)."""

    def test_the_answer_area_leads_to_exactly_the_four_letters(self) -> None:
        page = review.render(
            [("C0001", "p", "det(A) = -2.", "rank", "tipo: rank", "", ["Sia A = [[1,2],[3,4]]."])],
            "",
        )
        block = page[page.index("<article>") : page.index("</article>")]
        assert block.index("Domanda 1") < block.index("Domanda 2")
        for letter in ("a)", "b)", "c)", "d)"):
            assert f"<b>{letter}</b>" in block

    def test_the_worked_examples_reach_the_introduction(self) -> None:
        page = review.render([("C0001", "p", "s", "rank", "tipo: rank", "", [])], "")
        intro = page[: page.index("<article>")]
        assert "Quattro esempi svolti" in intro and "[[1, 2], [2, 4]]" in intro
