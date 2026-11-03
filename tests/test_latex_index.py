"""The LaTeX naming apparatus: labels, index entries, and the bridge between them.

Synthetic sources only. The properties worth pinning are the ones whose failure
is quiet: a truncated name, a label paired with the wrong result, a guard that
inspects text after the thing it guards against has been stripped away.
"""

from __future__ import annotations

import pytest

from linalg_rag.evaluation.syllabus import SyllabusKind, checklist_id
from linalg_rag.ingestion.latex_index import (
    balanced_group,
    delatex,
    index_entries,
    labelled_results,
    slugify,
)


class TestBalancedGroup:
    def test_a_nested_group_survives_whole(self) -> None:
        r"""The failure this replaces was silent: `[^}]*` stops at the first
        inner brace, so `Molteplicit\`{a} algebrica` became `Molteplicit`."""
        text = r"\index{Definizione!Molteplicit\`{a} algebrica}"
        body, _ = balanced_group(text, text.index("{"))
        assert body == r"Definizione!Molteplicit\`{a} algebrica"

    def test_an_unbalanced_group_raises_rather_than_guessing(self) -> None:
        with pytest.raises(ValueError, match="unbalanced"):
            balanced_group(r"\index{never closed", 6)


class TestIndexEntries:
    def test_category_and_name_are_split(self) -> None:
        (entry,) = index_entries(r"\index{Teorema!Rouch\'{e}-Capelli}")
        assert entry.category == "Teorema"
        assert entry.name == "Rouché-Capelli"

    def test_a_formatting_hint_is_not_part_of_the_name(self) -> None:
        (entry,) = index_entries(r"\index{Definizione!Base|textbf}")
        assert entry.name == "Base"

    def test_an_unclassified_entry_is_skipped_not_guessed(self) -> None:
        """The category is what makes an entry classified; inventing one would
        be inference where the source is silent."""
        assert index_entries(r"\index{no category here}") == []

    def test_the_raw_label_is_carried(self) -> None:
        """Because a caller that must refuse quoted material has to inspect the
        text *before* `delatex` strips the commands it would recognise. Dropping
        it silently disabled that check once."""
        (entry,) = index_entries(r"\index{Teorema!Rouch\'{e}}")
        assert "\\'" in entry.raw
        assert entry.name == "Rouché"


class TestTheBridge:
    """A `\\label` and an `\\index` inside the same environment are the author
    saying "this handle denotes that named result". 261 of 264 result
    environments in the exercise book carry both."""

    def test_a_label_and_an_index_in_the_same_environment_resolve(self) -> None:
        text = (
            r"\begin{theorem}\label{teor 6}\index{Teorema!Rouch\'{e}-Capelli}"
            r"Un sistema e' compatibile...\end{theorem}"
        )
        resolved, unresolved = labelled_results(text)
        assert unresolved == []
        assert len(resolved) == 1
        assert resolved[0].label == "teor 6"
        assert resolved[0].name == "Rouché-Capelli"

    def test_an_index_outside_the_environment_does_not_resolve(self) -> None:
        """This is the case a proximity match gets wrong, and it gets it wrong
        *plausibly*: on the real source a 600-character window paired `teor 6`
        with a `Definizione` entry from the neighbouring block."""
        text = (
            r"\index{Definizione!Qualcosa d'altro}"
            r"\begin{theorem}\label{teor 6}Un sistema...\end{theorem}"
        )
        resolved, unresolved = labelled_results(text)
        assert resolved == []
        assert unresolved == ["teor 6"]

    def test_a_label_without_an_index_is_reported_not_dropped(self) -> None:
        """Each one is a citation that will not resolve, and a silent gap in a
        mapping looks exactly like a citation nobody made."""
        text = r"\begin{definition}\label{def 99}Senza indice\end{definition}"
        resolved, unresolved = labelled_results(text)
        assert resolved == []
        assert unresolved == ["def 99"]

    def test_an_environment_without_a_label_is_not_reported(self) -> None:
        """It states a result but offers no handle, so nothing can cite it and
        nothing is missing."""
        text = r"\begin{theorem}\index{Teorema!Senza etichetta}...\end{theorem}"
        resolved, unresolved = labelled_results(text)
        assert (resolved, unresolved) == ([], [])

    def test_examples_and_remarks_are_not_results(self) -> None:
        """An example is not something a solution cites as authority."""
        text = r"\begin{example}\label{es 1}\index{Esempio!Uno}...\end{example}"
        assert labelled_results(text) == ([], [])


class TestChecklistId:
    """One rule in one place: the harvest that *writes* the checklist and the
    builder that resolves a citation *into* it must derive the same string, or
    references resolve to nothing and look like results nobody cited."""

    def test_the_kind_comes_from_the_category(self) -> None:
        assert checklist_id("Teorema", "Cramer") == "theorem_cramer"
        assert checklist_id("Algoritmo", "Regola di Sarrus") == "method_regola_di_sarrus"

    def test_propositions_and_corollaries_are_theorems_here(self) -> None:
        """What matters downstream is whether a solution may invoke the result,
        not its rank in the exposition."""
        assert checklist_id("Proposizione", "Grassmann") == "theorem_grassmann"
        assert checklist_id("Corollario", "Grassmann") == "theorem_grassmann"

    def test_an_unknown_category_yields_no_id(self) -> None:
        assert checklist_id("Osservazione", "Qualcosa") is None

    def test_accents_are_folded_into_the_slug(self) -> None:
        assert checklist_id("Teorema", "Rouché-Capelli") == "theorem_rouche_capelli"

    def test_it_agrees_with_the_kinds_the_checklist_declares(self) -> None:
        from linalg_rag.evaluation.syllabus import KIND_OF_CATEGORY

        assert set(KIND_OF_CATEGORY.values()) <= set(SyllabusKind)


class TestSlugify:
    def test_it_is_an_identifier(self) -> None:
        assert slugify("Teorema di Rouché–Capelli") == "teorema_di_rouche_capelli"

    def test_delatex_composes_accents(self) -> None:
        """Decomposed output would compare unequal to the name a person types."""
        assert len(delatex(r"Rouch\'{e}")) == len("Rouche")
