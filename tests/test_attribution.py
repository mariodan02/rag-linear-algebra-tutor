"""Retrieval attribution: the declared cue inventory and what it detects.

This is the one alignment metric that is not human-coded, and the thing that
kept it unimplemented was the requirement that its inventory be a *declared
artefact* rather than a list in library code (D16's argument, applied to a cue
list). So the tests are in two halves: the gate that keeps the inventory
declared, and the detection itself.

The solutions here are synthetic. The two shipped rule files are loaded as they
ship, because a rule file that does not parse is a rule file that fails on
whichever item happens to reach it first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from linalg_rag.evaluation.alignment import retrieval_attribution
from linalg_rag.evaluation.attribution import (
    AttributionProvenance,
    AttributionRule,
    AttributionRuleError,
    CueKind,
    DraftRuleError,
    detect_attribution,
    fired_kinds,
    load_attribution_rule,
    solution_prose,
)
from linalg_rag.types import (
    ClaimKind,
    ComponentProvenance,
    FormalClaim,
    Instrument,
    Solution,
    SolutionStep,
)

PROVENANCE = ComponentProvenance(
    component="test", implementation="tests.test_attribution", config_hash="0" * 64
)

SHIPPED = Path("eval_sets/attribution")


def shipped(language: str) -> AttributionRule:
    """The rule as it ships. A function rather than a module constant: loading at
    import time would make a wrong working directory fail *collection* of this
    file rather than one test, and the path here is relative."""
    return load_attribution_rule(SHIPPED / f"cues_{language}.yaml", allow_draft=True)


MINIMAL: dict[str, object] = {
    "version": "test-1",
    "provenance": "own_operationalisation",
    "language": "en",
    "cues": [{"cue_id": "book", "kind": "source_pointer", "pattern": "textbook"}],
}


def rule(**overrides: object) -> AttributionRule:
    return AttributionRule.model_validate(MINIMAL | overrides)


def solution(*statements: str, claims: bool = False) -> Solution:
    return Solution(
        solution_id="sol-1",
        item_id="item-1",
        steps=tuple(
            SolutionStep(
                step_index=i,
                statement=text,
                claims=(
                    (
                        FormalClaim(
                            claim_id=f"c{i}", kind=ClaimKind.EQUALITY, expression="textbook = 1"
                        ),
                    )
                    if claims
                    else ()
                ),
                is_final=(i == len(statements) - 1),
            )
            for i, text in enumerate(statements)
        ),
        provenance=PROVENANCE,
    )


class TestTheInventoryStaysDeclared:
    def write(self, tmp_path: Path, payload: dict[str, object]) -> Path:
        path = tmp_path / "cues.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return path

    def test_a_draft_is_refused_unless_the_caller_accepts_one(self, tmp_path: Path) -> None:
        """The weaker gate of D26: what it prevents is not use but *undeclared*
        use. A number produced under a draft rule is a number about that rule."""
        path = self.write(tmp_path, MINIMAL | {"provenance": "draft"})
        with pytest.raises(DraftRuleError, match="allow_draft"):
            load_attribution_rule(path)
        assert load_attribution_rule(path, allow_draft=True).is_draft

    def test_a_mirrored_rule_needs_no_flag(self, tmp_path: Path) -> None:
        """The control: the gate must not close on the provenance it exists to
        make possible."""
        path = self.write(tmp_path, MINIMAL)
        assert load_attribution_rule(path).is_draft is False

    def test_a_pattern_that_does_not_compile_is_refused_at_load(self, tmp_path: Path) -> None:
        """Not on whichever item happens to reach it. A rule file is read once
        and applied hundreds of times."""
        broken = MINIMAL | {
            "cues": [{"cue_id": "x", "kind": "source_pointer", "pattern": "([unclosed"}]
        }
        with pytest.raises(AttributionRuleError, match="does not compile"):
            load_attribution_rule(self.write(tmp_path, broken))

    def test_duplicate_cue_ids_are_refused(self, tmp_path: Path) -> None:
        """Ids are what a score reports; two cues sharing one makes the report
        ambiguous about which behaviour was observed."""
        duplicated = MINIMAL | {
            "cues": [
                {"cue_id": "x", "kind": "source_pointer", "pattern": "a"},
                {"cue_id": "x", "kind": "named_result", "pattern": "b"},
            ]
        }
        with pytest.raises(AttributionRuleError, match="duplicate cue id"):
            load_attribution_rule(self.write(tmp_path, duplicated))

    def test_an_empty_inventory_is_refused(self, tmp_path: Path) -> None:
        """A rule with no cues scores every solution 0.0 and looks like a
        finding about the system."""
        with pytest.raises(AttributionRuleError):
            load_attribution_rule(self.write(tmp_path, MINIMAL | {"cues": []}))

    def test_a_missing_file_says_so(self, tmp_path: Path) -> None:
        with pytest.raises(AttributionRuleError, match="no attribution rule"):
            load_attribution_rule(tmp_path / "absent.yaml")


class TestTheShippedRules:
    """They ship as drafts, and that is the accurate label rather than a
    cautious one: the cues were written for this project and have not been
    reviewed and declared settled. They will never be transcribed --- the study
    this metric is read beside codes the same criterion by hand, so there is no
    inventory there to mirror (D37)."""

    @pytest.mark.parametrize("name", ["cues_it.yaml", "cues_en.yaml"])
    def test_it_parses_as_it_ships(self, name: str) -> None:
        loaded = load_attribution_rule(SHIPPED / name, allow_draft=True)
        assert loaded.cues
        assert loaded.provenance is AttributionProvenance.DRAFT

    @pytest.mark.parametrize("name", ["cues_it.yaml", "cues_en.yaml"])
    def test_it_is_refused_without_the_flag(self, name: str) -> None:
        with pytest.raises(DraftRuleError):
            load_attribution_rule(SHIPPED / name)

    def test_the_two_declare_different_languages(self) -> None:
        """Language is declared and never guessed from the text: a solution is
        scored against one rule, and which one is a property of the run."""
        italian = load_attribution_rule(SHIPPED / "cues_it.yaml", allow_draft=True)
        english = load_attribution_rule(SHIPPED / "cues_en.yaml", allow_draft=True)
        assert {italian.language, english.language} == {"it", "en"}

    def test_all_three_kinds_are_covered_in_each(self) -> None:
        """A rate reported per kind is uninterpretable if a kind has no cue at
        all --- it would read as a behaviour the system never showed."""
        for name in ("cues_it.yaml", "cues_en.yaml"):
            loaded = load_attribution_rule(SHIPPED / name, allow_draft=True)
            assert {cue.kind for cue in loaded.cues} == set(CueKind), name

    def test_the_english_rule_finds_an_ordinary_citation(self) -> None:
        loaded = load_attribution_rule(SHIPPED / "cues_en.yaml", allow_draft=True)
        fired = detect_attribution("By Theorem 4.2 in the lecture notes, the rank is 2.", loaded)
        assert "en_theorem_numbered" in fired
        assert "en_lecture_notes" in fired

    def test_the_italian_rule_finds_an_ordinary_citation(self) -> None:
        loaded = load_attribution_rule(SHIPPED / "cues_it.yaml", allow_draft=True)
        fired = detect_attribution("Per il Teorema 4.2 del libro di testo, il rango e 2.", loaded)
        assert "it_teorema_numerato" in fired
        assert "it_libro" in fired

    @pytest.mark.parametrize("name", ["cues_it.yaml", "cues_en.yaml"])
    def test_a_number_of_two_digits_still_fires(self, name: str) -> None:
        """Written `\\d`, every numbered cue matched one digit and then needed a
        word boundary, which never falls between two digits: "Proposizione 98"
        was no reference at all, and a solution on the RQ2 sample citing it twice
        went uncounted (0.1.1)."""
        loaded = load_attribution_rule(SHIPPED / name, allow_draft=True)
        numbered = [
            cue
            for cue in loaded.cues
            if cue.cue_id.endswith(("_numerato", "_numerata", "_numbered"))
        ]
        numbered += [cue for cue in loaded.cues if cue.kind is CueKind.LOCATION_POINTER]
        assert numbered
        words = {
            "it_teorema_numerato": "teorema",
            "it_proposizione_numerata": "proposizione",
            "it_definizione_numerata": "definizione",
            "it_capitolo": "capitolo",
            "it_paragrafo": "sezione",
            "it_esercizio_numerato": "esercizio",
            "en_theorem_numbered": "theorem",
            "en_proposition_numbered": "proposition",
            "en_definition_numbered": "definition",
            "en_chapter": "chapter",
            "en_section": "section",
            "en_exercise_numbered": "exercise",
        }
        for cue in numbered:
            word = words[cue.cue_id]
            for number in ("7", "98", "12.3"):
                fired = detect_attribution(f"per la {word} {number} vale", loaded)
                assert cue.cue_id in fired, (cue.cue_id, number)

    def test_the_named_theorem_cue_does_not_fire_on_a_bare_theorem(self) -> None:
        """`[A-Z]` under IGNORECASE matched lowercase, so this cue --- whose whole
        job is to spot a proper name --- fired on any sentence containing "the
        theorem"."""
        loaded = load_attribution_rule(SHIPPED / "cues_en.yaml", allow_draft=True)
        assert "en_theorem_named" not in detect_attribution("the theorem gives 2.", loaded)
        assert "en_theorem_named" in detect_attribution("the Rouche-Capelli theorem", loaded)

    def test_a_numbered_theorem_is_not_also_counted_as_a_named_one(self) -> None:
        """ "By Theorem 4.2" is the numbered cue's job. Counting it twice inflated
        the named-result kind, which is reported separately."""
        loaded = load_attribution_rule(SHIPPED / "cues_en.yaml", allow_draft=True)
        fired = detect_attribution("By Theorem 4.2 in the lecture notes, the rank is 2.", loaded)
        assert "en_theorem_numbered" in fired
        assert "en_theorem_named" not in fired

    def test_the_italian_rule_still_finds_a_plural(self) -> None:
        """The trailing boundary would have lost "libri" silently."""
        loaded = load_attribution_rule(SHIPPED / "cues_it.yaml", allow_draft=True)
        assert "it_libro" in detect_attribution("vedi i libri del corso", loaded)

    def test_the_text_of_the_problem_is_not_the_course_material(self) -> None:
        """Read over generated prose with no retrieval at all (2026-09-14), bare
        "testo" fired in four items --- every one of them the text of the
        problem, credited as a reference to material nobody had been given."""
        loaded = load_attribution_rule(SHIPPED / "cues_it.yaml", allow_draft=True)
        for sentence in (
            "La seconda legge non è stata fornita nel testo, quindi non possiamo verificarla.",
            "Probabilmente il testo intende che la retta r passi per il punto P.",
        ):
            assert "it_libro" not in detect_attribution(sentence, loaded), sentence
        assert "it_libro" in detect_attribution("come nel testo del corso", loaded)
        assert "it_libro" in detect_attribution("il libro di testo lo dimostra", loaded)

    def test_the_italian_rule_does_not_fire_inside_a_longer_word(self) -> None:
        loaded = load_attribution_rule(SHIPPED / "cues_it.yaml", allow_draft=True)
        assert detect_attribution("una testolina e un librone", loaded) == ()

    def test_a_bare_word_does_not_fire_a_numbered_cue(self) -> None:
        """ "we prove a theorem" is not a citation. A cue that fired on it would
        report attribution for every solution that does mathematics."""
        loaded = load_attribution_rule(SHIPPED / "cues_en.yaml", allow_draft=True)
        assert "en_theorem_numbered" not in detect_attribution("We now prove a theorem.", loaded)


class TestDetection:
    def test_matching_is_anchored_at_both_word_boundaries(self) -> None:
        """Applied by the rule rather than by each pattern: an inventory where
        some cues match inside words and some do not produces a rate nobody can
        interpret.

        The trailing boundary is the half that was missing. Without it a cue
        matched any word it prefixed, which is a **false positive** --- and a
        false positive here credits a solution with grounding it never made.
        """
        assert detect_attribution("see the textbook", rule()) == ("book",)
        assert detect_attribution("a footextbook", rule()) == ()
        assert detect_attribution("textbookish prose", rule()) == ()

    def test_a_cue_that_means_to_cover_a_plural_has_to_say_so(self) -> None:
        """The cost of the trailing boundary, and the right place to pay it: the
        inflection becomes a declared property of the inventory instead of a
        side effect of how library code compiles patterns (D37)."""
        assert detect_attribution("see the textbooks", rule()) == ()
        plural = rule(cues=[{"cue_id": "book", "kind": "source_pointer", "pattern": "textbooks?"}])
        assert detect_attribution("see the textbooks", plural) == ("book",)

    def test_rank_does_not_fire_on_ranking(self) -> None:
        """The exact example the module docstring claimed and the code did not
        deliver."""
        r = rule(cues=[{"cue_id": "rank", "kind": "source_pointer", "pattern": "rank"}])
        assert detect_attribution("the rank is 2", r) == ("rank",)
        assert detect_attribution("the ranking of chunks", r) == ()

    def test_a_pattern_can_re_enable_case_sensitivity_for_part_of_itself(self) -> None:
        """Matching is IGNORECASE overall, which silently makes `[A-Z]` match
        lowercase --- so a cue using `[A-Z]` to mean "a proper name" caught "the
        theorem". A scoped `(?-i:...)` is how a pattern says which part is
        genuinely case-sensitive."""
        named = rule(
            cues=[
                {
                    "cue_id": "named",
                    "kind": "named_result",
                    "pattern": r"(?-i:[A-Z])\w+(?:-\w+)?\s+theorem",
                }
            ]
        )
        assert detect_attribution("the Rouche-Capelli theorem", named) == ("named",)
        assert detect_attribution("the theorem says", named) == ()

    def test_a_capitalised_function_word_is_not_a_name(self) -> None:
        """A proper name is what makes a named result a reference. Sentence
        initial forms a solution writes constantly --- "This lemma", "The
        theorem" --- would otherwise fire it, each one a false positive."""
        for text in ("This lemma shows", "The theorem gives", "Our corollary follows"):
            assert detect_attribution(text, shipped("en")) == (), text
        assert "en_theorem_named" in detect_attribution("By the Steinitz lemma", shipped("en"))
        assert "en_theorem_named" in detect_attribution("the Rouche-Capelli theorem", shipped("en"))

    def test_matching_is_case_insensitive(self) -> None:
        assert detect_attribution("The Textbook says", rule()) == ("book",)

    def test_the_ids_come_back_not_a_count(self) -> None:
        """A rate over kinds is recoverable from ids; the reverse is not."""
        two = rule(
            cues=[
                {"cue_id": "book", "kind": "source_pointer", "pattern": "textbook"},
                {"cue_id": "thm", "kind": "named_result", "pattern": "theorem \\d"},
            ]
        )
        fired = detect_attribution("Theorem 3 of the textbook", two)
        assert fired == ("book", "thm")
        assert fired_kinds(fired, two) == (CueKind.SOURCE_POINTER, CueKind.NAMED_RESULT)

    def test_only_the_prose_is_searched_not_the_claims(self) -> None:
        """A claim is the mathematics, not the sentence around it. Matching
        inside one would count a symbol name as a citation."""
        with_claim = solution("A purely computational step.", claims=True)
        assert "textbook" in with_claim.steps[0].claims[0].expression
        assert "textbook" not in solution_prose(with_claim)
        assert detect_attribution(solution_prose(with_claim), rule()) == ()


class TestTheScore:
    def test_a_cue_may_not_span_two_steps(self) -> None:
        """`solution_prose` joins with a newline and every pattern uses `\\s+`,
        which matches one --- so detection over the joined text fired on a pair
        of steps that fire on neither alone. A false positive credits grounding
        the solution never made, which is the one direction of error this metric
        may not have. Detection therefore runs per step.
        """
        italian = shipped("it")
        split = solution("Calcoliamo il determinante come visto", "a lezione il rango vale 2.")
        assert detect_attribution(split.steps[0].statement, italian) == ()
        assert detect_attribution(split.steps[1].statement, italian) == ()
        assert "it_come_visto" in detect_attribution(solution_prose(split), italian)
        assert retrieval_attribution(split, italian).value == 0.0

    def test_a_citing_solution_scores_one(self) -> None:
        score = retrieval_attribution(solution("As the textbook shows, the rank is 2."), rule())
        assert score.value == 1.0

    def test_a_silent_solution_scores_zero(self) -> None:
        score = retrieval_attribution(solution("The rank is 2."), rule())
        assert score.value == 0.0

    def test_the_rule_version_travels_on_the_score(self) -> None:
        """Otherwise a number cannot be traced to the inventory that produced
        it, which is the whole reason the inventory is a file."""
        score = retrieval_attribution(solution("The textbook."), rule(version="v9"))
        assert score.rubric_version == "v9"
        assert "v9" in score.coder_id

    def test_the_instrument_is_not_a_judgement(self) -> None:
        """Pattern detection recorded as a judgement would land in the same
        column as a judged metric."""
        score = retrieval_attribution(solution("The textbook."), rule())
        assert score.instrument is Instrument.EXACT_MATCH

    def test_the_rationale_names_the_cues_and_the_retrieval(self) -> None:
        """An attribution made when nothing was retrieved is not grounding, and
        it has to be visible rather than counted as such."""
        score = retrieval_attribution(
            solution("The textbook."), rule(), retrieved_chunk_ids=("a", "b")
        )
        assert score.rationale is not None
        assert "book" in score.rationale
        assert "2 chunks retrieved" in score.rationale

    def test_a_draft_rule_says_so_in_the_score(self) -> None:
        score = retrieval_attribution(
            solution("The textbook."), rule(provenance="draft", version="0.1.0-draft")
        )
        assert score.rationale is not None
        assert "draft" in score.rationale


class TestTheReviewScript:
    """The review of generated prose is a script, so the finding that changed the
    Italian inventory can be reproduced by someone who was not there."""

    def load(self) -> Any:
        import importlib.util

        path = Path(__file__).resolve().parent.parent / "scripts" / "attribution_review.py"
        spec = importlib.util.spec_from_file_location("attribution_review", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_it_counts_steps_and_items_per_cue(self) -> None:
        module = self.load()
        loaded = load_attribution_rule(SHIPPED / "cues_it.yaml", allow_draft=True)
        rows = [
            {"item_id": "a", "statement": "Per il Teorema 4.2 del libro di testo, il rango e 2."},
            {"item_id": "a", "statement": "come nel libro di testo"},
            {"item_id": "b", "statement": "nessun riferimento qui"},
        ]
        report = module.review(rows, loaded)
        assert "3 steps over 2 items; 1 items fire any cue" in report
        assert "it_libro (source_pointer): 2 steps, 1 items" in report

    def test_a_run_without_step_text_is_refused(self, tmp_path: Path) -> None:
        assert self.load().main([str(tmp_path)]) == 2
