"""The GAL evaluation set: the pairing rule, and the refusals around it.

All LaTeX here is written by hand, so each structure the real book exhibits is
reproduced in isolation, with the answer known, rather than read.

The refusals carry the weight. An evaluation set that loaded without strata would
score every item into whichever bucket the code defaulted to, and D1 rests on
that partition being fixed at curation rather than by a fallback.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import pytest
import yaml

from linalg_rag.evaluation.gal_evalset import (
    GalEvalSetError,
    UncuratedItemError,
    UnvalidatedEvalSetError,
    load_gal_items,
)
from linalg_rag.types import ComponentProvenance, ExtractedUnit, StructuralRole


def _load() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "scripts" / "build_gal_evalset.py"
    spec = importlib.util.spec_from_file_location("build_gal_evalset", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build = _load()

PROVENANCE = ComponentProvenance(
    component="test", implementation="tests.test_gal_evalset", config_hash="0" * 64
)


def unit(role: StructuralRole, start: int, text: str) -> ExtractedUnit:
    return ExtractedUnit(
        unit_id=f"u{start}",
        document_id="synthetic",
        text=text,
        char_start=start,
        char_end=start + max(len(text), 1),
        role=role,
        role_confidence=1.0,
        inference_method="test",
        provenance=PROVENANCE,
    )


class TestTheLetterMarker:
    def test_the_common_spelling_is_read(self) -> None:
        assert build.letter_of(unit(StructuralRole.WORKED_SOLUTION, 0, r"{\Large b)} ...")) == "b"

    def test_the_one_off_spelling_is_read_too(self) -> None:
        """Exactly one solution in the book uses `\\textbf{a)}` instead. Reading
        only the common form would have dropped it, and a lost item is not
        visible in a count nobody compares."""
        assert build.letter_of(unit(StructuralRole.WORKED_SOLUTION, 0, r"\textbf{a)} ...")) == "a"

    def test_a_method_suffix_does_not_change_the_letter(self) -> None:
        """`b) - Metodo 1` and `b) - Metodo 2` answer the same sub-question."""
        assert (
            build.letter_of(unit(StructuralRole.WORKED_SOLUTION, 0, r"{\Large b) - Metodo 2}"))
            == "b"
        )

    def test_no_marker_gives_none_rather_than_a_guess(self) -> None:
        assert build.letter_of(unit(StructuralRole.WORKED_SOLUTION, 0, "no marker here")) is None


PROBLEM = (
    r"Data la matrice A"
    "\n"
    r"\begin{description}"
    "\n"
    r"\item[a)] dire se A è invertibile"
    "\n"
    r"\item[b)] calcolarne il rango"
    "\n"
    r"\end{description}"
)


class TestSubQuestions:
    """A sub-question is a span *inside* `problem`, not a sibling environment.

    This is the correction D30 records. Reading it the other way --- `exercise`
    environments lettered by position --- gave every item a question its
    solution did not answer, and nothing downstream could tell: the letters and
    the citations come off the solutions and stayed right.
    """

    def test_the_setup_is_what_precedes_the_first_question(self) -> None:
        setup, questions = build.sub_questions(PROBLEM)
        assert setup.startswith("Data la matrice A")
        assert "invertibile" not in setup
        assert len(questions) == 2

    def test_the_letter_is_the_author_s_marker_not_the_position(self) -> None:
        """The whole pairing rests on this. A position would agree with the
        marker right up until it did not, and the disagreement is the case that
        matters."""
        _, questions = build.sub_questions(
            r"setup \item[b)] seconda \item[c)] terza",
        )
        assert [letter for letter, _ in questions] == ["b", "c"]

    def test_two_consecutive_lists_are_one_sequence(self) -> None:
        """Problem 91 states a)--c), closes the list, and opens another for
        d)--g). A per-list reading restarts the lettering and mispairs four
        sub-questions."""
        _, questions = build.sub_questions(
            r"setup \begin{description}\item[a)] uno\end{description}"
            r"\begin{description}\item[b)] due\end{description}"
        )
        assert [letter for letter, _ in questions] == ["a", "b"]

    def test_a_problem_stating_no_list_yields_no_questions(self) -> None:
        """2 of 100. Its whole text is setup, which is the truth about it."""
        setup, questions = build.sub_questions("un problema senza elenco")
        assert questions == []
        assert setup == "un problema senza elenco"


class TestPairing:
    def group(self) -> list[ExtractedUnit]:
        """One problem stating two sub-questions, three solutions --- b) twice."""
        return [
            unit(StructuralRole.PROBLEM_STATEMENT, 0, PROBLEM),
            unit(StructuralRole.WORKED_SOLUTION, 300, r"{\Large a)} risposta"),
            unit(StructuralRole.WORKED_SOLUTION, 400, r"{\Large b) - Metodo 1} risposta"),
            unit(StructuralRole.WORKED_SOLUTION, 500, r"{\Large b) - Metodo 2} risposta"),
        ]

    def test_sub_questions_are_lettered_by_the_marker(self) -> None:
        pairings, _ = build.pair(self.group())
        assert [p.letter for p in pairings] == ["a", "b"]

    def test_the_question_carried_is_the_one_the_solution_answers(self) -> None:
        """The defect this replaces, stated as an assertion: item b) has to
        carry the text of sub-question b), not of whatever sat second in some
        other list."""
        pairings, _ = build.pair(self.group())
        item_b = next(p for p in pairings if p.letter == "b")
        assert item_b.question is not None
        assert "rango" in item_b.question
        assert "invertibile" not in item_b.question

    def test_an_exercise_environment_is_not_a_sub_question(self) -> None:
        """The regression. `exercise` is the book's supplementary, unsolved
        material --- 0 of 476 is followed by a worked solution --- so it must
        contribute no item and steal no letter."""
        units = [
            *self.group(),
            unit(StructuralRole.EXERCISE, 550, "esercizio supplementare, mai risolto"),
        ]
        pairings, _ = build.pair(units)
        assert [p.letter for p in pairings] == ["a", "b"]
        assert all(p.question is None or "supplementare" not in p.question for p in pairings)

    def test_several_solutions_key_to_one_sub_question(self) -> None:
        """Two methods for b) are two solutions to the same question, not two
        questions."""
        pairings, _ = build.pair(self.group())
        assert [len(p.solutions) for p in pairings] == [1, 2]

    def test_grouping_is_positional_because_a_group_runs_to_the_next_problem(self) -> None:
        units = [
            *self.group(),
            unit(StructuralRole.PROBLEM_STATEMENT, 600, r"secondo \item[a)] sua domanda"),
            unit(StructuralRole.WORKED_SOLUTION, 800, r"{\Large a)} sua risposta"),
        ]
        pairings, _ = build.pair(units)
        assert [(p.problem_index, p.letter) for p in pairings] == [(0, "a"), (0, "b"), (1, "a")]

    def test_a_letter_past_the_stated_questions_is_reported_not_dropped(self) -> None:
        """No solution in the book does this any more --- the count went 6, 2, 0
        as the three spellings of the letter were learned --- so the input here is
        planted. The mechanism stays: discarding such a solution would shrink the
        evaluation set for a reason nobody could see in the output, and this is
        what keeps the reporting path exercised now that the live case is gone."""
        units = [
            *self.group(),
            unit(StructuralRole.WORKED_SOLUTION, 550, r"{\Large c)} risposta orfana"),
        ]
        pairings, unpaired = build.pair(units)
        assert len(unpaired) == 1
        assert unpaired[0]["letter"] == "c"
        orphan = next(p for p in pairings if p.letter == "c")
        assert orphan.question is None
        assert len(orphan.solutions) == 1

    def test_a_sub_question_with_no_solution_is_still_an_item(self) -> None:
        """The book leaves many sub-questions unsolved. They are still questions,
        and dropping them would silently redefine what the set covers."""
        pairings, _ = build.pair(self.group()[:1])  # the problem, no solutions
        assert [p.letter for p in pairings] == ["a", "b"]
        assert all(not p.solutions for p in pairings)

    def test_item_ids_are_stable_and_say_where_they_came_from(self) -> None:
        pairings, _ = build.pair(self.group())
        assert [p.item_id for p in pairings] == ["gal-p001-a", "gal-p001-b"]


class TestInvokedLabels:
    def test_the_labels_a_solution_cites_are_collected(self) -> None:
        """The author wrote these by hand --- `(Teor. \\ref{teor 6})` --- so they
        are read, not extracted. That is what makes them ground truth for which
        result a solution invokes."""
        solution = unit(
            StructuralRole.WORKED_SOLUTION,
            0,
            r"dev'essere $|A|\neq 0$ (Teor. \ref{teor 6}) e per la \ref{algo 9}",
        )
        assert build.invoked_labels(solution) == ("teor 6", "algo 9")

    def test_a_repeated_citation_is_recorded_once(self) -> None:
        solution = unit(StructuralRole.WORKED_SOLUTION, 0, r"\ref{teor 6} ... \pageref{teor 6}")
        assert build.invoked_labels(solution) == ("teor 6",)


class TestTheLoaderRefuses:
    def write(self, path: Path, payload: object) -> Path:
        target = path / "items.yaml"
        target.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
        return target

    CURATED: ClassVar[dict[str, object]] = {
        "version": 1,
        "validated_by": "course instructor",
        "validated_on": "2026-03-01",
        "items": [
            {
                "item_id": "gal-p001-a",
                "topic": "matrici",
                "stratum": "fully_verifiable",
                "n_solutions": 1,
            }
        ],
    }

    def test_an_uncurated_file_is_refused(self, tmp_path: Path) -> None:
        payload = {**self.CURATED, "validated_by": None}
        with pytest.raises(UnvalidatedEvalSetError, match="curation decision"):
            load_gal_items(self.write(tmp_path, payload))

    def test_an_item_without_a_stratum_is_refused_even_in_a_signed_file(
        self, tmp_path: Path
    ) -> None:
        """The likelier failure once 312 items are in front of someone: the
        header gets signed and half the set gets stratified."""
        payload = {
            **self.CURATED,
            "items": [{**self.CURATED["items"][0], "stratum": None}],  # type: ignore[index,dict-item]
        }
        with pytest.raises(UncuratedItemError, match="individually"):
            load_gal_items(self.write(tmp_path, payload))

    def test_a_curated_file_loads(self, tmp_path: Path) -> None:
        items = load_gal_items(self.write(tmp_path, self.CURATED))
        assert len(items) == 1
        assert items[0].item_id == "gal-p001-a"

    def test_the_text_is_referenced_not_carried(self, tmp_path: Path) -> None:
        """`EvaluationItem` is metadata only; problem and solution text stay
        under a gitignored root and are reached through `ContentRef`."""
        (item,) = load_gal_items(self.write(tmp_path, self.CURATED))
        assert item.problem_ref.relative_path.endswith("problems/gal-p001-a.tex")
        assert item.reference_solution_ref is not None

    def test_an_item_with_no_solution_carries_no_solution_reference(self, tmp_path: Path) -> None:
        """A dangling pointer would fail at read time, far from the cause."""
        payload = {
            **self.CURATED,
            "items": [{**self.CURATED["items"][0], "n_solutions": 0}],  # type: ignore[index,dict-item]
        }
        (item,) = load_gal_items(self.write(tmp_path, payload))
        assert item.reference_solution_ref is None

    def test_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(GalEvalSetError, match="no evaluation set"):
            load_gal_items(tmp_path / "absent.yaml")


class TestTheShippedDraft:
    DRAFT = Path(__file__).resolve().parent.parent / "eval_sets" / "gal" / "items.yaml"

    @pytest.mark.skipif(not DRAFT.is_file(), reason="the draft is built from the corpus")
    def test_it_loads_now_that_the_curation_is_signed(self) -> None:
        """Signed on 2026-09-04, so the set loads and RQ3's third leg can run.

        This test used to assert the opposite --- that the shipped file is
        refused --- which was true of every day up to that one and was never the
        property worth pinning. What is permanent is the *gate*, and the gate is
        pinned by `test_an_unsigned_copy_is_still_refused` below against a copy
        with the signature removed. Asserting the shipped state instead would
        have had to be deleted the day somebody did the work, which is exactly
        when a guard should start earning its keep.
        """
        items = load_gal_items(self.DRAFT)
        assert len(items) == 312
        assert all(item.stratum is not None for item in items)

    @pytest.mark.skipif(not DRAFT.is_file(), reason="the draft is built from the corpus")
    def test_an_unsigned_copy_is_still_refused(self, tmp_path: Path) -> None:
        """The gate itself, asked of the real file with its signature taken off."""
        payload = yaml.safe_load(self.DRAFT.read_text(encoding="utf-8"))
        payload["validated_by"] = None
        payload["validated_on"] = None
        unsigned = tmp_path / "items.yaml"
        unsigned.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
        with pytest.raises(UnvalidatedEvalSetError):
            load_gal_items(unsigned)

    # That this file carries no corpus text is asserted in
    # `tests/test_gal_versioned_files.py`, over every versioned file under
    # eval_sets/gal/ and over every string in them. The check that lived here
    # iterated each item's top-level fields and tested `isinstance(value, str)`,
    # so it skipped lists and nested mappings: it asserted no string reaches 60
    # characters while the file's longest is 118, inside a `syllabus_refs` list.
    # It passed by not looking.

    @pytest.mark.skipif(not DRAFT.is_file(), reason="the draft is built from the corpus")
    def test_the_strata_are_exactly_what_the_curation_file_says(self) -> None:
        """The strata are an input (D49), so the check is that nothing else set them.

        This replaced an assertion that every stratum is null, which held only
        while no curation file existed and would have had to be deleted the day
        one did --- turning the guard off exactly when it started to have
        something to guard. What must remain true is narrower and permanent: a
        stratum in the generated file came from `strata.yaml` and from nowhere
        else, and an item the curation does not mention is still null.
        """
        payload = yaml.safe_load(self.DRAFT.read_text(encoding="utf-8"))
        curation = self.DRAFT.parent / build.STRATA_FILENAME
        proposed = (
            (yaml.safe_load(curation.read_text(encoding="utf-8")) or {}).get("strata") or {}
            if curation.is_file()
            else {}
        )
        for item in payload["items"]:
            expected = proposed.get(item["item_id"])
            assert item["stratum"] == expected, item["item_id"]

    @pytest.mark.skipif(not DRAFT.is_file(), reason="the draft is built from the corpus")
    def test_it_is_still_refused_while_the_curation_is_unsigned(self) -> None:
        """Strata without a signature must not open the gate.

        The failure this guards is the plausible one: a full set of strata
        arrives, every item has a value, and the set starts loading although
        nobody has said they read them. `load_gal_items` refuses on the
        signature, and the signature is copied from the curation file --- so
        this asserts the two halves are still wired together.
        """
        payload = yaml.safe_load(self.DRAFT.read_text(encoding="utf-8"))
        if payload["validated_by"] and payload["validated_on"]:
            pytest.skip("the curation has been signed; the gate is meant to be open")
        with pytest.raises(UnvalidatedEvalSetError):
            load_gal_items(self.DRAFT)


class TestASubQuestionListWrittenOutsideTheProblem:
    """One problem in a hundred puts its lettered list after `\\end{problem}`.

    Missing it was not cosmetic: the three items of that problem recorded
    `has_stated_question: False`, so the evaluation set stated the source was
    silent where the book asks three questions. The risk in fixing it is the
    opposite one --- a loose rule would invent sub-questions for the 98 problems
    that state their own --- so what is pinned here is mostly what the reader
    must NOT do.
    """

    def problem(self, text: str, end: int) -> ExtractedUnit:
        return unit(StructuralRole.PROBLEM_STATEMENT, 0, text).model_copy(update={"char_end": end})

    def test_it_reads_a_list_written_immediately_after(self) -> None:
        stream = r"\begin{problem}setup\end{problem}" + (
            r"\begin{description}\item[a)] first\item[b)] second\end{description}"
        )
        end = stream.index(r"\end{problem}") + len(r"\end{problem}")
        found = build.trailing_questions(stream, self.problem("setup", end))
        assert [letter for letter, _ in found] == ["a", "b"]

    def test_it_stops_at_the_rule_opening_the_recalled_theory(self) -> None:
        """The span must never reach into RICHIAMI TEORICI or the next problem."""
        stream = r"\begin{problem}setup\end{problem}" + (
            r"\hrulefill RICHIAMI \begin{description}\item[a)] not ours\end{description}"
        )
        end = stream.index(r"\end{problem}") + len(r"\end{problem}")
        assert build.trailing_questions(stream, self.problem("setup", end)) == []

    def test_it_ignores_anything_that_is_not_the_very_next_environment(self) -> None:
        stream = r"\begin{problem}setup\end{problem}" + (
            r"\begin{proposition}recalled\end{proposition}"
            r"\begin{description}\item[a)] later\end{description}"
        )
        end = stream.index(r"\end{problem}") + len(r"\end{problem}")
        assert build.trailing_questions(stream, self.problem("setup", end)) == []

    def test_a_description_with_no_letters_yields_nothing(self) -> None:
        stream = r"\begin{problem}setup\end{problem}\begin{description}prose\end{description}"
        end = stream.index(r"\end{problem}") + len(r"\end{problem}")
        assert build.trailing_questions(stream, self.problem("setup", end)) == []


class TestSubQuestionsLetteredInsideDisplayMath:
    """The third spelling of the letter, and the last one to be read.

    One problem in a hundred (problem 6) letters its two sub-questions with
    `\\text{a) }` inside an `eqnarray*` instead of in a `description` list ---
    typography, chosen to stack two linear systems, while the question itself is
    stated in prose above them. The builder read neither spelling of that
    problem, so both its items recorded `has_stated_question: False`: the
    evaluation set asserted the book asks nothing where it asks two questions.

    The same shape as the trailing-list defect and with the same risk on the
    other side, so the rule is narrow by construction and most of what is pinned
    here is what it must NOT do. Measured before it was written: of the book's
    100 problems, no problem that states an `\\item` list also carries a
    `\\text{x)}` marker, so this can never re-split a problem already split.
    """

    def test_it_reads_two_systems_lettered_in_one_display(self) -> None:
        text = (
            r"Dire se i seguenti sistemi hanno soluzioni:"
            r"\begin{eqnarray*}&&\text{a) }\left\{ first \right. \\ &&\text{b) }"
            r"\left\{ second \right.\end{eqnarray*}"
        )
        setup, questions = build.display_questions(text)
        assert [letter for letter, _ in questions] == ["a", "b"]
        assert "Dire se i seguenti sistemi" in setup
        assert "first" in questions[0][1] and "second" not in questions[0][1]

    def test_a_single_marker_is_not_a_list(self) -> None:
        """`\\text{a)}` alone inside a formula is a label, not a sub-question, and
        inventing one for it is the mirror of the defect this fixes."""
        assert build.display_questions(r"\begin{eqnarray*}\text{a) }x=1\end{eqnarray*}")[1] == []

    def test_letters_that_do_not_run_from_a_are_refused(self) -> None:
        text = r"\text{b) }first \text{d) }second"
        assert build.display_questions(text)[1] == []

    def test_a_problem_with_no_marker_yields_its_whole_text_as_setup(self) -> None:
        setup, questions = build.display_questions("plain prose")
        assert (setup, questions) == ("plain prose", [])

    def test_the_list_spelling_wins_and_display_never_re_splits_it(self) -> None:
        """`pair` consults this only when neither list spelling found anything.

        Pinned because the ordering is the whole safety argument: a problem that
        states a list is split by the list, and a stray `\\text{x)}` inside one of
        its formulas can never cut it a second way."""
        text = r"setup \begin{description}\item[a)] first\item[b)] second\end{description}"
        assert [letter for letter, _ in build.sub_questions(text)[1]] == ["a", "b"]


class TestTheSpellingTableIsTheOnlyOrder:
    """The dispatch order must live in one place, or a report drifts from a build.

    Before `QUESTION_SPELLINGS` the chain was written twice --- once in `pair` as
    a run of `if not questions`, once in the report as the same run with negated
    guards. A fourth spelling added to one and forgotten in the other yields a
    report that under-counts and says nothing about it, which is the same failure
    as the defect the spellings themselves keep exhibiting: an artefact implying
    the book is uniform where it is not.
    """

    def problems(self) -> list[ExtractedUnit]:
        return [
            unit(
                StructuralRole.PROBLEM_STATEMENT,
                0,
                r"setup \begin{description}\item[a)] one\item[b)] two\end{description}",
            ),
            unit(
                StructuralRole.PROBLEM_STATEMENT,
                500,
                r"prose \begin{eqnarray*}&&\text{a) }x=1\\&&\text{b) }y=2\end{eqnarray*}",
            ),
        ]

    def test_each_problem_is_counted_under_exactly_one_spelling(self) -> None:
        read = build.spellings_read(self.problems(), "")
        assert sum(read.values()) == 2
        assert read[r"an \item list inside the environment"] == 1
        assert read[r"\text{x)} markers inside display math"] == 1

    def test_the_count_matches_what_pair_actually_read(self) -> None:
        """The property that makes the two consumers one: every problem the
        report counts is a problem `pair` produced sub-questions for."""
        problems = self.problems()
        pairings, _ = build.pair(problems)
        counted = build.spellings_read(problems, "")
        with_questions = {p.problem_index for p in pairings if p.question is not None}
        assert sum(counted.values()) == len(with_questions)

    def test_a_problem_no_spelling_reads_is_counted_under_none(self) -> None:
        plain = [unit(StructuralRole.PROBLEM_STATEMENT, 0, "prose with no lettered list")]
        assert build.spellings_read(plain, "") == {}
        assert build.read_sub_questions(plain[0], "")[0] == ""


@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "data" / "raw" / build.EXERCISE_BOOK).is_file(),
    reason="the exercise book is not in this checkout",
)
class TestNoSpellingOfTheLetterIsUnread:
    """The property whose absence let the same false figure ship three times.

    Lettering by position (2026-08-17), the list written after `\\end{problem}`
    (2026-08-24), `\\text{a) }` inside a display (2026-09-03). Every time the
    evaluation set asserted the book was silent where the book speaks; every time
    nothing failed; every time it was found by a person reading a problem.

    These three assertions are the negation of the three defects, asked of the
    real book. A fourth spelling fails them on the day it is met.

    Swept before this was written, over all 100 problems: `\\item[x)]` occurs in
    98, `\\text{x)}` in 1, and `{\\Large x)}`, `\\textbf{x)}`, `\\item[(x)]`,
    `\\mathrm{x)}` and a bare `x)` at line start in none.
    """

    def corpus(self) -> tuple[list[ExtractedUnit], str]:
        from linalg_rag.ingestion.latex import EXERCISE_BOOK_ROLE_MAP, LatexExtractor
        from linalg_rag.types import SourceDocument

        source = Path(__file__).resolve().parent.parent / "data" / "raw" / build.EXERCISE_BOOK
        document = SourceDocument(
            document_id="gal_libro_esercizi_2011",
            relative_path=f"raw/{build.EXERCISE_BOOK}",
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )
        extracted = LatexExtractor(encoding="iso-8859-1", role_map=EXERCISE_BOOK_ROLE_MAP).extract(
            document, source
        )
        return list(extracted.units), extracted.text

    def test_every_problem_states_at_least_one_sub_question(self) -> None:
        units, stream = self.corpus()
        problems = [u for u in units if u.role is StructuralRole.PROBLEM_STATEMENT]
        silent = [
            index + 1
            for index, problem in enumerate(problems)
            if not build.read_sub_questions(problem, stream)[1][1]
        ]
        assert not silent, (
            f"problems {silent} yield no sub-question. Either the book really is "
            "silent there --- check it --- or a spelling of the author's letter is "
            "unread and QUESTION_SPELLINGS needs a fourth entry."
        )

    def test_no_solution_answers_a_letter_no_problem_states(self) -> None:
        """0 today. It was 6, then 2: each fall was a spelling learned, and the
        number rises first when one goes unread."""
        units, stream = self.corpus()
        _, unpaired = build.pair(units, stream)
        assert unpaired == []

    def test_every_worked_solution_carries_a_readable_letter(self) -> None:
        """The other side of the pairing. Two spellings occur (`{\\Large b)}` and,
        once, `\\textbf{a)}`) and reading only the common one dropped an item."""
        units, _ = self.corpus()
        unreadable = [
            u.unit_id
            for u in units
            if u.role is StructuralRole.WORKED_SOLUTION and build.letter_of(u) is None
        ]
        assert not unreadable


# D43: a curated artefact must still be what its builder produces, and no text
# file may belong to no item.
class TestTheShippedDraftIsCurrent:
    """The gap every other test on the draft leaves open.

    Those check what the shipped file *is*. None of them asks whether it is still
    what the builder produces from the book it was built from, so a source
    re-read, a pairing rule corrected, or an exclusion changed leaves a file that
    describes a build nobody can reproduce --- and every test still passes.

    This is the shape of the defect of 2026-08-17: nothing failed, the artefact
    was simply older than its source, and 181 orphaned text files sat on disk
    beside it. The same shape as a generated table quoting an earlier run, and
    the same answer as `TestTheCommittedTablesAreCurrent`: regenerate, compare.

    Skipped, never passed, when the book is not in the checkout. It is versioned
    (D47), so that is a sparse or damaged checkout, not a clean clone; calling it
    agreement would be the error this test exists to catch.

    The rebuild writes to `tmp_path`. That is outside the repository, so
    `safety.is_versioned_path` answers False for it and the corpus guard permits
    the problem and solution texts --- which is the guard behaving correctly, not
    a test working around it.
    """

    SOURCE = Path(__file__).resolve().parent.parent / "data" / "raw"
    DRAFT = Path(__file__).resolve().parent.parent / "eval_sets" / "gal" / "items.yaml"

    @pytest.mark.skipif(not DRAFT.is_file(), reason="the draft is built from the corpus")
    def test_rebuilding_it_changes_nothing(self, tmp_path: Path) -> None:
        if not (self.SOURCE / build.EXERCISE_BOOK).is_file():
            pytest.skip("the exercise book is not in this checkout (versioned since D47)")

        # The curation file is an INPUT and lives in the repository, so the
        # rebuild is pointed at it. Letting the temp directory supply no strata
        # would compare a stratified file against an unstratified rebuild and
        # fail for a reason that has nothing to do with the source.
        exit_code = build.main(
            [
                "--data-dir",
                str(self.SOURCE.parent),
                "--eval-dir",
                str(tmp_path),
                "--strata",
                str(self.DRAFT.parent / build.STRATA_FILENAME),
            ]
        )
        assert exit_code == 0

        rebuilt = (tmp_path / "items.yaml").read_text(encoding="utf-8")
        assert rebuilt == self.DRAFT.read_text(encoding="utf-8"), (
            "eval_sets/gal/items.yaml no longer matches what the builder produces "
            "from data/raw: re-run scripts/build_gal_evalset.py --report and read "
            "the report before committing the result"
        )

    @pytest.mark.skipif(not DRAFT.is_file(), reason="the draft is built from the corpus")
    def test_no_text_file_belongs_to_no_item(self, tmp_path: Path) -> None:
        """The 181 orphans, asked about directly.

        The builder prunes them now, but pruning is a behaviour of the builder
        and this is a property of the directory: a file left by a hand-run, an
        interrupted build or a rename would not be pruned by anything.
        """
        eval_dir = self.DRAFT.parent
        known = {item["item_id"] for item in yaml.safe_load(self.DRAFT.read_text())["items"]}
        orphans = sorted(
            f"{sub}/{path.name}"
            for sub in ("problems", "solutions")
            if (eval_dir / sub).is_dir()
            for path in (eval_dir / sub).glob("*.tex")
            if path.stem not in known
        )
        assert not orphans, (
            f"{len(orphans)} text file(s) belong to no item: {orphans[:5]}. "
            "They are invisible from the versioned metadata, which is why 181 of "
            "them survived a wrong build."
        )


class TestValidationDate:
    def test_an_iso_string_is_read(self) -> None:
        from linalg_rag.evaluation.gal_evalset import validation_date

        assert validation_date({"validated_on": "2026-03-01"}) == dt.date(2026, 3, 1)

    def test_absent_is_none(self) -> None:
        from linalg_rag.evaluation.gal_evalset import validation_date

        assert validation_date({}) is None


class TestTheResolvedCitationsSurviveLoading:
    """D31 resolves 287 items' citations into checklist ids. The loader dropped
    them, so the set built to give syllabus conformity its ground truth handed
    back items that appeared to cite nothing."""

    def write(self, path: Path, payload: object) -> Path:
        target = path / "items.yaml"
        target.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
        return target

    def test_syllabus_refs_reach_the_evaluation_item(self, tmp_path: Path) -> None:
        payload = {
            "version": 1,
            "validated_by": "course instructor",
            "validated_on": "2026-03-01",
            "items": [
                {
                    "item_id": "gal-p001-a",
                    "topic": "matrici",
                    "stratum": "fully_verifiable",
                    "n_solutions": 1,
                    "invoked_labels": ["teor 8"],
                    "syllabus_refs": ["theorem_invertibilita_di_una_matrice"],
                }
            ],
        }
        (item,) = load_gal_items(self.write(tmp_path, payload))
        assert item.syllabus_refs == ("theorem_invertibilita_di_una_matrice",)

    def test_an_item_citing_nothing_carries_an_empty_tuple(self, tmp_path: Path) -> None:
        """Distinguishable from "cited something unresolvable" only because the
        builder keeps `invoked_labels` beside the refs."""
        payload = {
            "version": 1,
            "validated_by": "x",
            "validated_on": "2026-03-01",
            "items": [
                {
                    "item_id": "gal-p002-a",
                    "topic": "t",
                    "stratum": "not_verifiable",
                    "n_solutions": 0,
                }
            ],
        }
        (item,) = load_gal_items(self.write(tmp_path, payload))
        assert item.syllabus_refs == ()
