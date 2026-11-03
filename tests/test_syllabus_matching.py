"""Name matching folds what is about typing, and the Unicode form was not folded.

`SyllabusEntry.matches` says the difference between "Rouche-Capelli" and
"rouche  capelli" is a fact about typing rather than about the curriculum, and
folds case and whitespace for that reason. It did not fold the Unicode
normalisation form, which is the same kind of fact and the one that actually
bites in Italian: 20 of the checklist's 259 entries carry an accented character.

The direction of the failure is what makes it worth a test. The GAL sources
decode from ISO-8859-1 to precomposed (NFC) characters, so the checklist is NFC;
text arriving from another pipeline may be decomposed, and "Ortogonalita`" with
a combining acute compared unequal to the same word on the page. A name that
fails to match is counted as an **out-of-syllabus invocation**, so the metric
would have inflated its violation count --- the failure D26 names for a missing
alias, arriving without one.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from linalg_rag.evaluation.syllabus import (
    SyllabusEntry,
    load_checklist,
)

ROOT = Path(__file__).resolve().parent.parent
CHECKLIST = ROOT / "eval_sets" / "syllabus" / "checklist.yaml"

ACCENTED = "Ortogonalità di rette nel piano"


def entry(name: str, *aliases: str) -> SyllabusEntry:
    return SyllabusEntry(id="x", name=name, kind="theorem", topic="t", aliases=tuple(aliases))


class TestTheFoldsThatAreAboutTyping:
    @pytest.mark.parametrize(
        "written",
        [
            ACCENTED,
            unicodedata.normalize("NFC", ACCENTED),
            unicodedata.normalize("NFD", ACCENTED),
            ACCENTED.upper(),
            ACCENTED.replace(" ", "  "),
            f"  {ACCENTED}\n",
        ],
    )
    def test_a_spelling_difference_is_not_a_curricular_difference(self, written: str) -> None:
        assert entry(ACCENTED).matches(written)

    def test_the_decomposed_form_is_the_one_that_was_failing(self) -> None:
        """Named separately from the parametrisation above, because it is the
        defect rather than one case among six: these two strings are the same
        word and were not equal."""
        composed = unicodedata.normalize("NFC", ACCENTED)
        decomposed = unicodedata.normalize("NFD", ACCENTED)
        assert composed != decomposed, "the fixture must actually differ in encoding"
        assert entry(composed).matches(decomposed)
        assert entry(decomposed).matches(composed)

    def test_an_alias_folds_the_same_way_as_a_name(self) -> None:
        """A missing alias inflates violations (D26); an alias that matched less
        readily than the name would do it quietly."""
        assert entry("Teorema di Rouché-Capelli", "Rouché-Capelli").matches(
            unicodedata.normalize("NFD", "rouché-capelli")
        )


class TestTheFoldsThatAreNot:
    def test_a_different_name_still_does_not_match(self) -> None:
        """The other half: folding that swallowed real differences would hide
        out-of-syllabus invocations instead of inflating them, which is worse."""
        assert not entry("Teorema di Rouché-Capelli").matches("Teorema di Cramer")

    def test_accents_are_not_stripped(self) -> None:
        """NFC composes; it does not remove. Stripping accents would fold
        distinct Italian words, and `latex_index` does that deliberately for
        slugs, where collisions are acceptable and here they are not."""
        assert not entry("Ortogonalità").matches("Ortogonalita")

    def test_compatibility_forms_are_not_folded(self) -> None:
        """NFC rather than NFKC: in a mathematical name a superscript is a
        distinction, not noise. `verification/symbols.py` makes the opposite
        choice for symbol names, where a homoglyph is an attack."""
        assert not entry("R2").matches("R²")


@pytest.mark.skipif(not CHECKLIST.is_file(), reason="the checklist is not in this checkout")
class TestOnTheShippedChecklist:
    def test_every_accented_entry_is_found_in_either_encoding(self) -> None:
        """The population the defect applied to, asserted over all of it."""
        checklist = load_checklist(CHECKLIST, allow_provisional=True)
        accented = [
            e.name
            for e in checklist.entries
            if unicodedata.normalize("NFD", e.name) != unicodedata.normalize("NFC", e.name)
        ]
        assert accented, "no accented entry: the fixture population is empty"
        for name in accented:
            assert checklist.find(unicodedata.normalize("NFC", name)) is not None, name
            assert checklist.find(unicodedata.normalize("NFD", name)) is not None, name

    def test_names_shared_by_two_entries_are_the_documented_kind(self) -> None:
        """`find` returns the first of several and says so, directing attribution
        to `find_all`. The check is that the collisions are that anticipated
        kind --- one result harvested under two `kind`s --- and not an accident."""
        checklist = load_checklist(CHECKLIST, allow_provisional=True)
        shared = [
            name
            for name in {e.name for e in checklist.entries}
            if len(checklist.find_all(name)) > 1
        ]
        for name in shared:
            entries = checklist.find_all(name)
            assert len({e.kind for e in entries}) == len(entries), (
                f"{name!r} answers to two entries of the same kind, which `find_all` "
                "cannot tell apart either"
            )
