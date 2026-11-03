"""The exercise catalogue, the LaTeX shown on screen, and writing a step at a time.

The catalogue is the course's own 312 items, so the tests run against the
shipped evaluation set when its texts have been built and skip when they have
not: they are derived and gitignored, exactly as `DECISIONS.md` («Cose che sembrano difetti», §6) describes.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.types import Solution, VerifiabilityStratum
from linalg_solver.catalog import TOPIC_LABEL, load_catalog, syllabus_names, topics
from linalg_solver.checker import add_step
from linalg_solver.latex_display import plain_text, to_markdown

REPO = Path(__file__).resolve().parents[2]
ITEMS = REPO / "eval_sets/gal/items.yaml"
PROBLEMS = REPO / "eval_sets/gal/problems"


class TestTheLatexOnScreen:
    def test_display_maths_becomes_a_katex_block(self) -> None:
        shown = to_markdown(
            "Data la matrice\n\\begin{equation*}\nA=\\left(\\begin{array}{cc}1 & 2\\\\3 & 4"
            "\\end{array}\\right)\n\\end{equation*}\ndire se e' invertibile."
        )
        assert "$$" in shown and "\\begin{array}{cc}" in shown
        assert "\\begin{equation*}" not in shown

    def test_a_row_break_followed_by_a_space_survives(self) -> None:
        """The book ends matrix rows with `\\\\ ` and a newline; 172 of 312 exercises do.

        The rule that drops TeX's control space (`\\ `) used to take the second
        backslash of the row break, and every such matrix showed on one line.
        """
        shown = to_markdown(
            "\\begin{equation*}\n\\begin{array}{cc}\n1 & 2 \\\\ \n3 & 4\n\\end{array}\n"
            "\\end{equation*}"
        )
        assert "1 & 2 \\\\" in shown

    def test_an_argument_is_not_a_lettered_heading(self) -> None:
        """`{l}` after `\\begin{array}` is a column spec; 225 of 312 exercises lost it."""
        shown = to_markdown(
            "\\begin{equation*}\\left\\{ \\begin{array}{l} x=1 \\\\ y=2 \\end{array}\\right."
            "\\end{equation*} e $\\mathbf{v}$"
        )
        assert "\\begin{array}{l}" in shown and "\\mathbf{v}" in shown
        assert "**" not in shown

    def test_a_lettered_heading_still_is_one(self) -> None:
        assert "**a)**" in to_markdown("{\\Large a)} Calcoliamo il rango.")

    def test_the_problem_wrapper_and_the_spacing_go(self) -> None:
        shown = to_markdown(
            "\\begin{problem}\n\\smallskip\n\\noindent Sia $A$ una matrice.\n\\end{problem}"
        )
        assert shown == "Sia $A$ una matrice."

    def test_lettered_parts_stay_readable(self) -> None:
        shown = to_markdown(
            "\\begin{description}\n\\item[a)] calcolare il rango;\n"
            "\\item[b)] dire se e' invertibile.\n\\end{description}"
        )
        assert "**a)**" in shown and "**b)**" in shown

    def test_a_line_continuation_is_not_shown_as_a_comment(self) -> None:
        assert "%" not in to_markdown(
            "rispetto alla base canonica%\n\\begin{equation*}x\\end{equation*}"
        )

    def test_the_editors_operator_name_is_one_katex_knows(self) -> None:
        """Scientific Word writes `\\func{Im}`; 42 texts showed it in red."""
        shown = to_markdown("una rappresentazione cartesiana di $\\func{Im}f$.")
        assert "\\operatorname{Im}f" in shown and "\\func" not in shown

    def test_an_environment_the_parts_split_is_closed(self) -> None:
        """Part a) of a problem can carry the `\\begin` of an `eqnarray*` and not its `\\end`."""
        shown = to_markdown(
            "Dire se i sistemi hanno soluzioni:\n\\begin{eqnarray*}\n&& x=1 \\\\\n&&"
        )
        assert "\\begin{aligned}" in shown and "\\end{aligned}" in shown
        assert "eqnarray" not in shown

    def test_a_reference_split_by_a_line_continuation_still_goes(self) -> None:
        shown = to_markdown(
            "in (\\ref%\n{|A|}), abbiamo $|A|=-1$; $x\\overset{\\text{Teor. \\ref%\n{t8}}}{=}y$"
        )
        assert "\\ref" not in shown and "Teor." not in shown
        assert "\\overset{\\text{}}{=}" in shown

    def test_a_multicolumn_keeps_what_it_holds(self) -> None:
        shown = to_markdown(
            "\\begin{equation*}\\begin{array}{c} 1 \\\\ \\multicolumn{1}{c}{\\begin{array}{c} 2 "
            "\\end{array}} \\end{array}\\end{equation*}"
        )
        assert "\\multicolumn" not in shown and "{\\begin{array}{c} 2 \\end{array}}" in shown

    def test_two_formulas_touching_are_not_a_display_block(self) -> None:
        assert to_markdown("trasformiamo su $f$$.$ Pertanto") == "trasformiamo su $f.$ Pertanto"

    def test_plain_text_drops_the_maths_for_a_menu_line(self) -> None:
        flat = plain_text("Data la matrice $A$, con \\begin{equation*}B=0\\end{equation*} dire.")
        assert "$" not in flat and "\\" not in flat
        assert flat.startswith("Data la matrice")


@pytest.mark.skipif(
    not PROBLEMS.is_dir(),
    reason="problem texts are derived (DECISIONS.md, «Cose che sembrano difetti» §6)",
)
class TestTheCatalogue:
    def test_it_offers_the_courses_own_exercises_with_their_curated_stratum(self) -> None:
        catalogue = load_catalog(ITEMS, content_root=ITEMS.parent)
        assert len(catalogue) == 312
        assert all(isinstance(e.stratum, VerifiabilityStratum) for e in catalogue)
        assert {e.topic for e in catalogue} <= set(TOPIC_LABEL)

    def test_every_topic_is_named_in_italian_and_counted(self) -> None:
        listed = topics(load_catalog(ITEMS, content_root=ITEMS.parent))
        assert sum(n for _, _, n in listed) == 312
        assert all(label != slug for slug, label, _ in listed)

    def test_a_menu_line_is_one_short_line_of_prose(self) -> None:
        first = load_catalog(ITEMS, content_root=ITEMS.parent)[0]
        line = first.summary()
        assert len(line) <= 90 and "\n" not in line and "\\begin" not in line

    def test_the_text_shown_is_the_books_own(self) -> None:
        first = load_catalog(ITEMS, content_root=ITEMS.parent)[0]
        assert first.text == (PROBLEMS / f"{first.item_id}.tex").read_text(encoding="utf-8")


@pytest.mark.skipif(
    not PROBLEMS.is_dir(),
    reason="problem texts are derived (DECISIONS.md, «Cose che sembrano difetti» §6)",
)
class TestTheHints:
    """A hint is the book's, never a model's: the results it cites, and its solution."""

    def _catalogue(self) -> list[Any]:
        return load_catalog(ITEMS, content_root=ITEMS.parent)

    def test_the_results_named_are_the_syllabus_entries_the_book_cites(self) -> None:
        names = syllabus_names(REPO / "eval_sets/syllabus/checklist.yaml")
        assert names, "the checklist is signed and should load"
        with_refs = [e for e in self._catalogue() if e.syllabus_refs]
        assert len(with_refs) == 287  # D31: the items whose refs resolve
        hints = with_refs[0].hints(names)
        assert hints and all(h.endswith((")",)) for h in hints)
        assert all(names[ref][0] in " | ".join(hints) for ref in with_refs[0].syllabus_refs)

    def test_an_unknown_id_is_shown_as_itself_rather_than_dropped(self) -> None:
        exercise = self._catalogue()[0]
        assert exercise.hints({}) == [r.replace("_", " ") for r in exercise.syllabus_refs]

    def test_the_solution_offered_is_the_books_own(self) -> None:
        catalogue = self._catalogue()
        with_solution = [e for e in catalogue if e.solution]
        assert len(with_solution) == 307
        first = with_solution[0]
        stored = (ITEMS.parent / "solutions" / f"{first.item_id}.tex").read_text(encoding="utf-8")
        assert first.solution == stored

    def test_the_solution_is_readable_without_the_books_page_numbers(self) -> None:
        shown = to_markdown(next(e for e in self._catalogue() if e.solution).solution or "")
        assert "\\begin{proof}" not in shown
        assert "\\ref{" not in shown and "\\pageref{" not in shown


def test_a_missing_text_is_skipped_rather_than_raised(tmp_path: Path) -> None:
    """A clone that has not built the texts still opens the app."""
    assert load_catalog(ITEMS, content_root=tmp_path) == []


# ---------------------------------------------------------------------------
# One step at a time
# ---------------------------------------------------------------------------


class _Formaliser:
    """Phase B on demand: the caller says which claim each statement gets."""

    def __init__(self, claims: dict[str, Any]) -> None:
        self.claims = claims
        self.asked: list[tuple[int, ...]] = []

    def formalise_steps(
        self, solution: Solution, step_indices: Sequence[int], *, n_sub_answers: int | None = None
    ) -> Solution:
        self.asked.append(tuple(step_indices))
        steps = []
        for step in solution.steps:
            claim = self.claims.get(step.statement) if step.step_index in step_indices else None
            steps.append(
                step.model_copy(update={"claims": (claim,) if claim is not None else ()})
                if step.step_index in step_indices
                else step
            )
        return solution.model_copy(
            update={"steps": tuple(steps), "provenance": solution.provenance}
        )


class _Verifier:
    """Counts what it was asked, so a re-verification cannot pass unnoticed."""

    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.asked: list[int] = []

    def verify_step(self, step: Any) -> tuple[Any, ...]:
        self.asked.append(step.step_index)
        return tuple(self.outcome(claim.claim_id, step.step_index) for claim in step.claims)


class _Judge:
    def __init__(self) -> None:
        self.seen: list[int] = []

    def judge(self, item_id: str, solution: Solution, *, problem: Any = None, evidence: Any = None):  # type: ignore[no-untyped-def]
        from linalg_rag.protocols import StepJudgement, ValidationReport
        from linalg_rag.types import ComponentProvenance

        self.seen.append(len(solution.steps))
        return ValidationReport(
            item_id=item_id,
            solution_id=solution.solution_id,
            step_judgements=tuple(
                StepJudgement(step_index=s.step_index, is_sound=True) for s in solution.steps
            ),
            overall_is_sound=True,
            provenance=ComponentProvenance(
                component="validator", implementation="t", config_hash="0" * 64
            ),
        )


def _claim(claim_id: str) -> Any:
    from linalg_rag.types import ClaimKind, ClaimSyntax, FormalClaim

    return FormalClaim(
        claim_id=claim_id, kind=ClaimKind.RANK, expression="{}", syntax=ClaimSyntax.CLAIM_JSON
    )


def _result(claim_id: str, step_index: int) -> Any:
    from linalg_rag.types import ComponentProvenance, VerificationOutcome, VerificationResult

    return VerificationResult(
        claim_id=claim_id,
        outcome=VerificationOutcome.VERIFIED,
        step_index=step_index,
        provenance=ComponentProvenance(
            component="verifier", implementation="t", config_hash="0" * 64
        ),
    )


class TestOneStepAtATime:
    def _parts(self) -> tuple[_Formaliser, _Verifier, _Judge]:
        return (
            _Formaliser({"det(A) = -2": _claim("c0"), "rango 2": _claim("c1")}),
            _Verifier(_result),
            _Judge(),
        )

    def test_each_step_is_formalised_and_checked_when_it_is_written(self) -> None:
        formaliser, verifier, judge = self._parts()
        first = add_step(
            "problema",
            "det(A) = -2",
            previous=None,
            formaliser=formaliser,
            verifier=verifier,
            judge=judge,
        )
        assert [s.number for s in first.steps] == [1]
        assert formaliser.asked == [(0,)] and verifier.asked == [0]

    def test_an_earlier_step_is_never_checked_again(self) -> None:
        formaliser, verifier, judge = self._parts()
        first = add_step(
            "p", "det(A) = -2", previous=None, formaliser=formaliser, verifier=verifier, judge=judge
        )
        second = add_step(
            "p", "rango 2", previous=first, formaliser=formaliser, verifier=verifier, judge=judge
        )
        assert formaliser.asked == [(0,), (1,)]
        assert verifier.asked == [0, 1]  # each step once, in order
        assert second.verdicts[0] == first.verdicts[0]
        assert [s.number for s in second.steps] == [1, 2]

    def test_the_judge_reads_the_whole_solution_every_time(self) -> None:
        formaliser, verifier, judge = self._parts()
        first = add_step(
            "p", "det(A) = -2", previous=None, formaliser=formaliser, verifier=verifier, judge=judge
        )
        add_step(
            "p", "rango 2", previous=first, formaliser=formaliser, verifier=verifier, judge=judge
        )
        assert judge.seen == [1, 2]

    def test_only_the_last_step_is_the_final_one(self) -> None:
        formaliser, verifier, judge = self._parts()
        first = add_step(
            "p", "det(A) = -2", previous=None, formaliser=formaliser, verifier=verifier, judge=judge
        )
        second = add_step(
            "p", "rango 2", previous=first, formaliser=formaliser, verifier=verifier, judge=judge
        )
        assert [s.is_final for s in second.steps] == [False, True]

    def test_an_empty_step_is_refused(self) -> None:
        formaliser, verifier, judge = self._parts()
        with pytest.raises(ValueError, match="not a step"):
            add_step(
                "p", "   ", previous=None, formaliser=formaliser, verifier=verifier, judge=judge
            )
