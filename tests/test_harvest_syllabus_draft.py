"""The syllabus harvest, on synthetic sources.

Every fixture here is written by hand, so each case the reading must handle is
isolated and its right answer known in advance.

What is worth testing is the reading, not the corpus: brace balancing, accent
decoding, and the refusal that keeps a statement from reaching a versioned file.
Each of those has a failure mode that would be silent --- a truncated name, a
mangled one, or quoted material committed --- which is why they are pinned here
rather than eyeballed once in the generated output.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from linalg_rag.evaluation.syllabus import SyllabusKind


def _load() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "scripts" / "harvest_syllabus_draft.py"
    spec = importlib.util.spec_from_file_location("harvest_syllabus_draft", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


harvest_syllabus_draft = _load()

SOURCE = r"""
\chapter{Matrici e sistemi lineari}
\index{Teorema!Rouch\'{e}-Capelli}
\index{Definizione!Molteplicit\`{a} algebrica}
\index{Algoritmo!Regola di Sarrus}
\index{Osservazione!Qualcosa che non e' classificata}
\index{Teorema!Rouch\'{e}-Capelli}
\chapter{Spazi vettoriali}
\index{Proposizione!Relazione di Grassmann}
\index{Definizione!Base di uno spazio vettoriale|textbf}
"""


class TestBraceBalancing:
    r"""The failure this replaces was silent: a `[^}]*` regex stops at the first
    inner brace, so `Molteplicit\`{a} algebrica` became `Molteplicit` --- a
    plausible-looking entry that no solution would ever match.

    The balancing itself now lives in `ingestion/latex_index.py` and is tested
    there; what this asserts is that the harvest still goes through it.
    """

    def test_an_accented_label_survives_whole(self) -> None:
        entries = harvest_syllabus_draft.harvest(SOURCE)
        names = [e.name for e in entries]
        assert "Molteplicità algebrica" in names


class TestDelatex:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (r"Rouch\'{e}-Capelli", "Rouché-Capelli"),
            (r"Molteplicit\`{a}", "Molteplicità"),
            (r"V=\TEXTsymbol{<}u\TEXTsymbol{>}", "V=<u>"),
            (r"Metodo\ 1", "Metodo 1"),
            ("spazi   multipli", "spazi multipli"),
        ],
    )
    def test_scientific_word_markup_becomes_typed_text(self, raw: str, expected: str) -> None:
        assert harvest_syllabus_draft.delatex(raw) == expected

    def test_accents_are_composed_so_two_spellings_do_not_survive(self) -> None:
        """Decoding to a base letter plus a combining accent would leave a name
        that looks right and compares unequal to the one a person types."""
        decoded = harvest_syllabus_draft.delatex(r"Rouch\'{e}")
        assert len(decoded) == len("Rouche")


class TestClassification:
    def test_the_authors_categories_decide_the_kind(self) -> None:
        entries = {e.name: e.kind for e in harvest_syllabus_draft.harvest(SOURCE)}
        assert entries["Rouché-Capelli"] is SyllabusKind.THEOREM
        assert entries["Regola di Sarrus"] is SyllabusKind.METHOD
        assert entries["Molteplicità algebrica"] is SyllabusKind.DEFINITION

    def test_a_proposition_is_a_theorem_here(self) -> None:
        """What matters downstream is whether a solution may invoke the result,
        not its rank in the exposition."""
        entries = {e.name: e.kind for e in harvest_syllabus_draft.harvest(SOURCE)}
        assert entries["Relazione di Grassmann"] is SyllabusKind.THEOREM

    def test_an_unrecognised_category_is_dropped_not_guessed(self) -> None:
        names = [e.name for e in harvest_syllabus_draft.harvest(SOURCE)]
        assert "Qualcosa che non e' classificata" not in names

    def test_a_formatting_hint_is_not_part_of_the_name(self) -> None:
        names = [e.name for e in harvest_syllabus_draft.harvest(SOURCE)]
        assert "Base di uno spazio vettoriale" in names

    def test_a_repeated_index_entry_yields_one_checklist_entry(self) -> None:
        """The index marks every page a result appears on; duplicate ids would
        make `syllabus_refs` ambiguous."""
        names = [e.name for e in harvest_syllabus_draft.harvest(SOURCE)]
        assert names.count("Rouché-Capelli") == 1

    def test_the_topic_is_the_chapter_the_entry_sits_in(self) -> None:
        topics = {e.name: e.topic for e in harvest_syllabus_draft.harvest(SOURCE)}
        assert topics["Regola di Sarrus"] == "matrici_e_sistemi_lineari"
        assert topics["Relazione di Grassmann"] == "spazi_vettoriali"


class TestNothingButLabelsIsWritten:
    """This script writes to a versioned path, so the corpus rule is enforced
    rather than intended. Names of results are terms of art; a statement is
    authored expression and must not be committed."""

    def test_an_entry_carrying_mathematics_is_refused(self) -> None:
        with pytest.raises(ValueError, match="carries mathematics"):
            harvest_syllabus_draft.harvest(r"\index{Teorema!Se $rk(A)=rk(A|b)$ allora}")

    def test_an_entry_carrying_an_environment_is_refused(self) -> None:
        with pytest.raises(ValueError, match="carries mathematics"):
            harvest_syllabus_draft.harvest(r"\index{Teorema!\begin{equation}x\end{equation}}")

    def test_an_entry_too_long_to_be_a_name_is_refused_not_truncated(self) -> None:
        long_label = "a" * (harvest_syllabus_draft.MAX_LABEL_CHARACTERS + 1)
        with pytest.raises(ValueError, match="over the"):
            harvest_syllabus_draft.harvest(rf"\index{{Teorema!{long_label}}}")


class TestTypographicAliases:
    """Tier 1: spellings that differ only in what a keyboard emits. Computed,
    because they need no knowledge of the course at all."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("Rouché-Capelli", "Rouché–Capelli"),
            ("Rouché-Capelli", "Rouche-Capelli"),
            ("Molteplicità algebrica", "Molteplicita' algebrica"),
            ("Molteplicità algebrica", "Molteplicita algebrica"),
            ("Unicità dell'inversa", "Unicità dell’inversa"),
        ],
    )
    def test_the_spelling_a_keyboard_produces_is_covered(self, name: str, expected: str) -> None:
        assert expected in harvest_syllabus_draft.typographic_variants(name)

    def test_the_apostrophe_form_is_word_final_only(self) -> None:
        """Italian writes "citta'" for "città". It does not put an apostrophe
        mid-word, so an accent that is not word-final only loses the accent ---
        applying the rule there would manufacture spellings nobody types."""
        variants = harvest_syllabus_draft.typographic_variants("àlgebra lineare")
        assert "a'lgebra lineare" not in variants
        assert "algebra lineare" in variants


class TestStructuralAliases:
    """Tier 2: derived from the name itself, by two stated rules."""

    def test_a_single_word_theorem_name_is_an_eponym(self) -> None:
        variants = harvest_syllabus_draft.structural_variants("Cramer", SyllabusKind.THEOREM)
        assert variants == {"Teorema di Cramer"}

    def test_a_descriptive_name_gets_no_theorem_prefix(self) -> None:
        """The unrestricted rule produces "Teorema di Somma diretta", which is
        why it is restricted to one word."""
        assert (
            harvest_syllabus_draft.structural_variants("Somma diretta", SyllabusKind.THEOREM)
            == set()
        )

    def test_a_single_word_definition_gets_no_theorem_prefix(self) -> None:
        assert (
            harvest_syllabus_draft.structural_variants("Determinante", SyllabusKind.DEFINITION)
            == set()
        )

    @pytest.mark.parametrize(
        ("name", "stripped"),
        [
            ("Distanza di due rette sghembe - Metodo 1", "Distanza di due rette sghembe"),
            (
                "Risoluzione di un sistema lineare - Metodo 2 - di Gauss",
                "Risoluzione di un sistema lineare",
            ),
            (
                "Classificazione delle coniche - parte II: caso non degenere",
                "Classificazione delle coniche",
            ),
            (
                "Matrici a scalini e lineare indipendenza - 1",
                "Matrici a scalini e lineare indipendenza",
            ),
        ],
    )
    def test_the_authors_disambiguator_is_stripped(self, name: str, stripped: str) -> None:
        """Nobody writes "distanza di due rette sghembe - Metodo 2"; the suffix
        tells two index entries apart, it is not part of the name."""
        assert stripped in harvest_syllabus_draft.structural_variants(name, SyllabusKind.METHOD)

    def test_a_dash_that_is_not_a_disambiguator_is_left_alone(self) -> None:
        variants = harvest_syllabus_draft.structural_variants(
            "Rotazione - significato algebrico e geometrico", SyllabusKind.THEOREM
        )
        assert variants == set()


class TestCrossBookAliases:
    """Tier 3: the name the theory book gives the same theorem. Read from the
    corpus, so not invention --- but matched strictly, because a false match
    attaches one theorem's name to another and the metric would then score an
    invocation of the second as an invocation of the first."""

    def entries(self, *names: str) -> list[object]:
        source = r"\chapter{X}" + "\n" + "\n".join(rf"\index{{Teorema!{n}}}" for n in names)
        return harvest_syllabus_draft.harvest(source)

    def test_a_whole_word_suffix_matches(self) -> None:
        found = harvest_syllabus_draft.cross_book_names(
            self.entries("Teorema spettrale"), ["Spettrale"]
        )
        assert found == {"theorem_teorema_spettrale": {"Spettrale"}}

    def test_a_different_theorem_is_not_merged(self) -> None:
        """`_covers` would match these loosely, which is right for printing a
        line a human reads and wrong for attaching a name."""
        found = harvest_syllabus_draft.cross_book_names(
            self.entries("Laplace"), ["II Teorema di Laplace"]
        )
        assert found == {}

    def test_a_short_name_is_not_matched_at_all(self) -> None:
        """Suffix matching on two or three characters would fire on unrelated
        entries."""
        assert harvest_syllabus_draft.cross_book_names(self.entries("Orlati"), ["ati"]) == {}


class TestHandWrittenAliases:
    """Tier 4: the only aliases nobody read off a source."""

    def write(self, path: Path, payload: object) -> Path:
        target = path / "aliases_manual.yaml"
        target.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
        return target

    def test_they_are_merged_and_get_the_typographic_closure(self) -> None:
        """Listing "teorema di compatibilita" once has to be enough: the
        accented and apostrophe spellings are the same alias to a person and a
        different string to the matcher."""
        aliases = harvest_syllabus_draft.aliases_for(
            "Rouché-Capelli", SyllabusKind.THEOREM, {"teorema di compatibilità"}
        )
        assert "teorema di compatibilità" in aliases
        assert "teorema di compatibilita" in aliases
        assert "teorema di compatibilita'" in aliases

    def test_an_id_that_names_no_entry_raises(self, tmp_path: Path) -> None:
        """Dropping the aliases silently is the bad failure: matching degrades,
        the violation count moves, and nothing says why."""
        path = self.write(tmp_path, {"version": 1, "aliases": {"theorem_gone": ["x"]}})
        with pytest.raises(ValueError, match="not in the harvest"):
            harvest_syllabus_draft.load_manual_aliases(path, {"theorem_cramer"})

    def test_a_missing_file_is_not_an_error(self, tmp_path: Path) -> None:
        assert harvest_syllabus_draft.load_manual_aliases(tmp_path / "absent.yaml", set()) == {}

    def test_the_repository_file_names_only_ids_that_exist(self) -> None:
        """Guards the rename case for real, on the committed pair of files: this
        is the test that fires if the index changes under them."""
        from linalg_rag.evaluation.syllabus import load_checklist

        root = Path(__file__).resolve().parent.parent
        checklist = load_checklist(
            root / "eval_sets" / "syllabus" / "checklist.yaml", allow_provisional=True
        )
        manual = harvest_syllabus_draft.load_manual_aliases(
            root / "eval_sets" / "syllabus" / "aliases_manual.yaml",
            {entry.id for entry in checklist.entries},
        )
        assert manual, "the hand-written alias file should not be empty"

    def test_no_hand_written_alias_is_another_entry_s_own_name(self) -> None:
        """The defect an audit of this file found, and the worst shape it has.

        Tier 4 gave `theorem_sarrus` the alias "regola di Sarrus" --- which is
        the *name* of `method_regola_di_sarrus` --- and gave that entry the
        alias "Sarrus", the name of the first. Both names then answered to both
        entries. Nothing in a result would show it: `find` still says
        "in-syllabus" either way, and only attribution to a particular entry
        silently doubles.

        It is also the one thing the file's own header says it does not do, so
        the rule is checkable rather than a matter of taste: an ambiguity read
        off the source is the index's, an ambiguity introduced here is ours.
        """
        from linalg_rag.evaluation.syllabus import _normalise, load_checklist

        root = Path(__file__).resolve().parent.parent
        checklist = load_checklist(
            root / "eval_sets" / "syllabus" / "checklist.yaml", allow_provisional=True
        )
        manual = harvest_syllabus_draft.load_manual_aliases(
            root / "eval_sets" / "syllabus" / "aliases_manual.yaml",
            {entry.id for entry in checklist.entries},
        )
        names = {_normalise(entry.name): entry.id for entry in checklist.entries}

        hijacked = [
            (entry_id, alias, names[_normalise(alias)])
            for entry_id, aliases in manual.items()
            for alias in aliases
            if names.get(_normalise(alias), entry_id) != entry_id
        ]
        assert not hijacked, (
            "a hand-written alias carries another entry's own name, so both "
            f"names now answer to both entries: {hijacked}"
        )

    def test_no_hand_written_alias_repeats_a_spelling_tiers_1_2_derive(self) -> None:
        """Seven of them did, and the cost is not matching --- it is review.

        This file exists to be read by the instructor as a short list of claims
        nobody sourced. A line that only repeats what typography or the
        structural rule already produces adds no match and one more line to
        check, while presenting a derived spelling as hand-written knowledge.
        The harvest dedupes them, so the checklist never showed the difference.
        """
        from linalg_rag.evaluation.syllabus import _normalise, load_checklist

        root = Path(__file__).resolve().parent.parent
        checklist = load_checklist(
            root / "eval_sets" / "syllabus" / "checklist.yaml", allow_provisional=True
        )
        manual = harvest_syllabus_draft.load_manual_aliases(
            root / "eval_sets" / "syllabus" / "aliases_manual.yaml",
            {entry.id for entry in checklist.entries},
        )
        by_id = {entry.id: entry for entry in checklist.entries}

        redundant = []
        for entry_id, aliases in manual.items():
            entry = by_id[entry_id]
            derived = {_normalise(entry.name)} | {
                _normalise(name)
                for name in harvest_syllabus_draft.aliases_for(entry.name, entry.kind, set())
            }
            redundant += [(entry_id, a) for a in aliases if _normalise(a) in derived]
        assert not redundant, f"hand-written aliases tiers 1--2 already derive: {redundant}"


class TestAliasesAreDeduplicatedTheWayTheMatcherSeesThem:
    def test_a_realiased_name_is_dropped(self) -> None:
        """An alias that differs from the name only by case can never fire
        separately --- `matches` casefolds --- so emitting it just pads the file
        the instructor has to read."""
        aliases = harvest_syllabus_draft.aliases_for("Cramer", SyllabusKind.THEOREM, {"cramer"})
        assert "cramer" not in aliases

    def test_two_tiers_proposing_the_same_name_yield_one(self) -> None:
        aliases = harvest_syllabus_draft.aliases_for(
            "Gram-Schmidt", SyllabusKind.THEOREM, {"teorema di Gram-Schmidt"}
        )
        keyed = [a for a in aliases if a.casefold() == "teorema di gram-schmidt"]
        assert len(keyed) == 1

    def test_a_collision_between_two_entries_is_reported(self) -> None:
        """Two "- Metodo n" entries answering to the same bare name is harmless
        for a metric that asks only whether the result is in the course. Two
        *unrelated* entries sharing an alias would be a mis-merge, and would
        otherwise be invisible."""
        entries = harvest_syllabus_draft.harvest(
            r"\chapter{X}"
            + "\n"
            + r"\index{Algoritmo!Distanza tra rette - Metodo 1}"
            + "\n"
            + r"\index{Algoritmo!Distanza tra rette - Metodo 2}"
        )
        shared = harvest_syllabus_draft.shared_aliases(entries, {})
        assert "distanza tra rette" in shared
        assert len(shared["distanza tra rette"]) == 2


class TestCoverageReport:
    def test_named_theorems_are_read_from_the_theory_book(self) -> None:
        text = r"""
\begin{theorem}
(Rouch\`{e}-Capelli) Un sistema lineare \`{e} compatibile se e soltanto se
\end{theorem}
\begin{theorem}
Ogni matrice pu\`{o} essere ridotta a scalini.
\end{theorem}
"""
        assert harvest_syllabus_draft.theory_book_theorems(text) == ["Rouchè-Capelli"]

    def test_the_two_books_spellings_are_matched_loosely_for_reporting_only(self) -> None:
        """A bare "Spettrale" names the same result as "Teorema spettrale". The
        looseness is safe because it decides only whether to print a line for a
        human, never what gets written."""
        entries = harvest_syllabus_draft.harvest(
            r"\chapter{X}" + "\n" + r"\index{Teorema!Teorema spettrale}"
        )
        assert harvest_syllabus_draft._covers(entries, "Spettrale")
        assert not harvest_syllabus_draft._covers(entries, "Jordan")


# D43, the same invariant on the other curated artefact.
class TestTheShippedChecklistIsCurrent:
    """Whether the committed checklist is still what the harvest produces.

    Everything above tests the harvest on LaTeX written for the purpose. Nothing
    asked whether `eval_sets/syllabus/checklist.yaml` --- the file that decides
    what counts as in-syllabus --- still corresponds to the book's index and to
    the hand-written tier-4 aliases beside it.

    It is the same class as a generated table quoting an earlier run, and the
    stakes here are higher than staleness: the manual alias file is the one input
    nobody read off a source, so a hand edit there that was never harvested back
    leaves the shipped list silently different from its declared derivation.

    Skipped, never passed, when the book is absent --- a sparse or damaged
    checkout, since `data/raw/` is versioned (D47).
    """

    ROOT = Path(__file__).resolve().parent.parent
    CHECKLIST = ROOT / "eval_sets" / "syllabus" / "checklist.yaml"

    @pytest.mark.skipif(not CHECKLIST.is_file(), reason="the draft is built from the corpus")
    def test_re_harvesting_it_changes_nothing(self, tmp_path: Path) -> None:
        source = self.ROOT / "data" / "raw" / harvest_syllabus_draft.EXERCISE_BOOK
        if not source.is_file():
            pytest.skip("the exercise book is not in this checkout (versioned since D47)")

        target = tmp_path / "checklist.yaml"
        exit_code = harvest_syllabus_draft.main(
            [
                "--data-dir",
                str(self.ROOT / "data"),
                "--out",
                str(target),
                "--manual-aliases",
                str(self.ROOT / "eval_sets" / "syllabus" / "aliases_manual.yaml"),
            ]
        )
        assert exit_code == 0
        assert target.read_text(encoding="utf-8") == self.CHECKLIST.read_text(encoding="utf-8"), (
            "eval_sets/syllabus/checklist.yaml no longer matches what the harvest "
            "produces from the book's index and aliases_manual.yaml: re-run "
            "scripts/harvest_syllabus_draft.py"
        )


_SIGNED: dict[str, object] = {
    "provenance": "instructor",
    "validated_by": "someone",
    "validated_on": "2026-09-07",
    "basis": "an argument",
}


class TestTheHeaderMatchesTheSignature:
    """The header was one constant written while the file was a draft, and it
    kept saying PROVISIONAL and telling the instructor what to do for a week
    after the file was signed (2026-09-07)."""

    def test_an_unsigned_checklist_says_it_is_provisional(self) -> None:
        text = harvest_syllabus_draft.header(None)
        assert "PROVISIONAL" in text
        assert "allow_provisional=True" in text
        assert "WHAT A PERSON NEEDS TO DO" in text

    def test_a_signed_checklist_says_who_signed_and_not_that_it_is_a_draft(self) -> None:
        text = harvest_syllabus_draft.header(_SIGNED)
        assert "SIGNED by someone on 2026-09-07" in text
        assert "PROVISIONAL" not in text
        assert "allow_provisional" not in text
        assert "NEEDS TO DO" not in text

    def test_both_still_say_it_is_not_the_syllabus(self) -> None:
        """Signing a list harvested from a textbook does not make it the course."""
        for validation in (None, _SIGNED):
            assert "not the syllabus" in harvest_syllabus_draft.header(validation).lower()

    def test_every_line_is_a_comment(self) -> None:
        """A header line without `#` would be parsed as YAML above `version`."""
        for validation in (None, _SIGNED):
            for line in harvest_syllabus_draft.header(validation).splitlines():
                assert line.startswith("#"), line
